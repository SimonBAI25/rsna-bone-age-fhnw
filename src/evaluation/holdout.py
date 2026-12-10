"""Evaluate the frozen median, CNN and ResNet18 on the fixed RSNA test split."""

import argparse
import csv
import hashlib
import json
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import torchvision

from src.data.archive import DATASET_VERSION, archive_session, resolve_archive
from src.data.audit import LABEL_FILE, open_bundle, read_labels
from src.data.comparison_data import current_split_hash, image_path
from src.data.dataset import MODEL_NAMES, PREPROCESSING_CONFIG, make_loader
from src.data.split import AUDIT_PATH, load_split_ids, read_audit
from src.evaluation.metrics import regression_metrics
from src.evaluation.selection import SELECTION_PATH, choose_models
from src.models.bone_age import RESNET18_WEIGHTS
from src.training.train import get_device, load_best_model


def restore_models(selection, checkpoint_paths, device):
    preprocessing = tomllib.loads(PREPROCESSING_CONFIG.read_text(encoding="utf-8"))
    models = {}
    for name in MODEL_NAMES:
        run = selection["validation_runs"][selection["selected"][name]]
        path = checkpoint_paths[name]
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != run["checkpoint_sha256"]:
            raise ValueError(f"The {name} checkpoint does not match the frozen run {run['run_id']}.")
        model, checkpoint = load_best_model(path, device=device)
        config = checkpoint["config"]
        validation = checkpoint["validation"]
        if (
            checkpoint["model"] != name
            or checkpoint["epoch"] != run["best_epoch"]
            or config["weights"] != (RESNET18_WEIGHTS.name if name == "resnet18" else None)
            or config["dataset"] != selection["dataset"]
            or config["split_sha256"] != selection["split_sha256"]
            or config["labels_sha256"] != selection["labels_sha256"]
            or config["preprocessing"] != preprocessing
            or config["smoke"] is not False
            or config["training"] != run["training"]
            or validation["n"] != run["validation_n"]
            or validation["mae_months"] != run["best_validation_mae_months"]
            or validation["rmse_months"] != run["best_validation_rmse_months"]
        ):
            raise ValueError(f"The {name} checkpoint metadata differs from its frozen validation run or preprocessing.")
        models[name] = model
    return models


def stage_test_data(selection, splits, data_dir, archive_path):
    records = {row["id"]: row for row in read_audit(AUDIT_PATH)}
    source = archive_path
    if source is None:
        with archive_session() as session:
            source = resolve_archive(session)
    with open_bundle(source, 16 * 1024**2) as archive:
        label_bytes = archive.read(LABEL_FILE)
        rows = [records[image_id] for image_id in splits["test"]]
        rows.sort(key=lambda row: archive.getinfo(row["path"]).header_offset)

    if hashlib.sha256(label_bytes).hexdigest() != selection["labels_sha256"]:
        raise ValueError("The archive label checksum differs from the frozen selection.")
    _, _, _, labels, duplicates, invalid = read_labels(label_bytes)
    if duplicates or invalid or set(labels) != set(records):
        raise ValueError("The labels differ from the audited image IDs.")
    train_median = float(median(labels[image_id]["boneage"] for image_id in splits["train"]))
    if train_median != selection["baseline"]["prediction_months"]:
        raise ValueError("The frozen baseline differs from the training median.")

    (data_dir / image_path(0).parent).mkdir(parents=True)
    (data_dir / LABEL_FILE).write_bytes(label_bytes)

    def stage_group(group):
        with open_bundle(source, 4 * 1024**2) as archive:
            for row in group:
                png = archive.read(row["path"])
                if hashlib.sha256(png).hexdigest() != row["sha256"]:
                    raise ValueError(f"Test PNG {row['id']} differs from the audit.")
                (data_dir / image_path(row["id"])).write_bytes(png)
        return len(group)

    # Keep archive reads local to each worker and preserve sequential access within each group.
    workers = 1 if isinstance(source, Path) else 12
    group_size = (len(rows) + workers - 1) // workers
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [
            executor.submit(stage_group, rows[start : start + group_size])
            for start in range(0, len(rows), group_size)
        ]
        verified = 0
        for job in as_completed(jobs):
            verified += job.result()
            print(f"Verified {verified}/{len(rows)} test PNGs", flush=True)
    return labels


def predict_test(model, loader, device, test_ids, targets):
    ids, ages, predictions = [], [], []
    with torch.inference_mode():
        for images, labels, image_ids in loader:
            estimates = model(images.to(device))
            if estimates.shape != labels.shape:
                raise ValueError("Expected one estimate per test label.")
            ids.extend(image_ids.tolist())
            ages.extend(labels.tolist())
            predictions.extend(estimates.cpu().tolist())
    if ids != test_ids or ages != targets:
        raise ValueError("The test loader differs from the frozen IDs or label order.")
    return predictions


def evaluate_holdout(selection_path, checkpoint_paths, output_dir, *, archive_path=None, device="cpu"):
    if not selection_path.is_file():
        raise FileNotFoundError("Freeze and version the model selection before the test evaluation.")
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    if selection["dataset"] != DATASET_VERSION or selection["split_sha256"] != current_split_hash():
        raise ValueError("The current dataset or split differs from the frozen selection.")
    if selection["selected"] != choose_models(selection["validation_runs"]):
        raise ValueError("The frozen candidates differ from the validation selection rule.")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    device = get_device(device)
    models = restore_models(selection, checkpoint_paths, device)

    splits = load_split_ids()
    test_ids = splits["test"]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        data_dir = Path(temporary) / "test"
        labels = stage_test_data(selection, splits, data_dir, archive_path)
        targets = [labels[image_id]["boneage"] for image_id in test_ids]
        train_median = selection["baseline"]["prediction_months"]
        predictions = {"median_baseline": [train_median] * len(test_ids)}
        for name, model in models.items():
            loader = make_loader("test", name, data_dir=data_dir, augment=False)
            predictions[name] = predict_test(model, loader, device, test_ids, targets)

        report = {
            "dataset": DATASET_VERSION,
            "split": "test",
            "split_sha256": selection["split_sha256"],
            "labels_sha256": selection["labels_sha256"],
            "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
            "device": str(device),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "models": {
                name: {"n": len(test_ids), **regression_metrics(targets, values)}
                for name, values in predictions.items()
            },
        }
        report["models"]["median_baseline"]["prediction_months"] = train_median
        for name, experiment in selection["selected"].items():
            run = selection["validation_runs"][experiment]
            report["models"][name].update({key: run[key] for key in ("run_id", "checkpoint_sha256", "best_epoch")})

        results = Path(temporary) / "results"
        results.mkdir()
        (results / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (results / "predictions.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            subgroups = [labels[image_id]["male"] for image_id in test_ids]
            writer.writerow(["id", "boneage_months", "male", *(f"{name}_months" for name in predictions)])
            writer.writerows(zip(test_ids, targets, subgroups, *predictions.values(), strict=True))
        results.rename(output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION_PATH)
    parser.add_argument("--cnn-checkpoint", type=Path, required=True)
    parser.add_argument("--resnet18-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Local Kaggle ZIP, if the remote archive is unavailable")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    checkpoints = {"cnn": args.cnn_checkpoint, "resnet18": args.resnet18_checkpoint}
    report = evaluate_holdout(args.selection, checkpoints, args.output_dir, archive_path=args.archive, device=args.device)
    for name, metrics in report["models"].items():
        print(f"{name} | n={metrics['n']} | MAE {metrics['mae_months']:.3f} | RMSE {metrics['rmse_months']:.3f} months")
    print(args.output_dir)


if __name__ == "__main__":
    main()
