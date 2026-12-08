"""Verify both model paths using fixed RSNA batches from Kaggle or a local ZIP."""

import argparse
import hashlib
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import torchvision
from PIL import Image

from src.data.archive import DATASET_VERSION, archive_session, resolve_archive
from src.data.audit import LABEL_FILE, TRAINING_FOLDER, open_bundle
from src.data.dataset import MODEL_NAMES, make_loader
from src.data.paths import PROJECT_ROOT
from src.evaluation.metrics import regression_metrics
from src.training.train import get_device, load_best_model, read_training_settings, smoke_settings, train_run


SMOKE_MANIFEST = PROJECT_ROOT / "configs/splits/rsna_v2_smoke.json"


def stage_images(destination, batch_size, sample_zip):
    manifest = json.loads(SMOKE_MANIFEST.read_text(encoding="utf-8"))
    if manifest["dataset"] != DATASET_VERSION:
        raise ValueError("The smoke manifest must match the configured dataset version.")
    selected = {
        split: [int(image_id) for image_id in list(manifest[split])[:batch_size]]
        for split in ("train", "validation")
    }
    expected_hashes = manifest["train"] | manifest["validation"]
    if any(len(ids) != batch_size for ids in selected.values()):
        raise ValueError("The smoke manifest does not cover the requested batch size.")
    folder = Path(TRAINING_FOLDER) / TRAINING_FOLDER
    image_dir = destination / folder
    image_dir.mkdir(parents=True)
    checksums = {}
    source = sample_zip
    if source is None:
        with archive_session() as session:
            source = resolve_archive(session)
    with open_bundle(source, 2 * 1024**2) as bundle:
        labels = bundle.read(LABEL_FILE)
        if hashlib.sha256(labels).hexdigest() != manifest["labels_sha256"]:
            raise ValueError("The label CSV does not match the audited Kaggle version.")
        (destination / LABEL_FILE).write_bytes(labels)
        paths = [folder / f"{image_id}.png" for ids in selected.values() for image_id in ids]
        entries = [bundle.getinfo(path.as_posix()) for path in paths]
        for entry in sorted(entries, key=lambda item: item.header_offset):
            contents = bundle.read(entry)
            path = destination / entry.filename
            checksum = hashlib.sha256(contents).hexdigest()
            if checksum != expected_hashes[path.stem]:
                raise ValueError(f"PNG {path.stem} does not match the audited image.")
            with Image.open(io.BytesIO(contents), formats=["PNG"]) as image:
                image.load()
            path.write_bytes(contents)
            checksums[path.stem] = checksum
    print(f"Verified and decoded {len(checksums)} PNGs from {DATASET_VERSION}", flush=True)
    return selected, checksums


def run_smoke(output_dir, requested_device, *, sample_zip=None):
    device = get_device(requested_device)
    settings = smoke_settings(replace(read_training_settings(), device=requested_device))
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"{device} | {gpu or 'CPU'} | PyTorch {torch.__version__} | batch {settings.batch_size}", flush=True)
    report = {
        "dataset": DATASET_VERSION, "device": str(device), "gpu": gpu,
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda_build": torch.version.cuda, "seed": settings.seed, "batch_size": settings.batch_size,
        "data_source": "sample_zip" if sample_zip is not None else "kaggle",
        "models": {},
    }
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        data_dir = Path(temporary_dir)
        report["image_ids"], report["png_sha256"] = stage_images(data_dir, settings.batch_size, sample_zip)
        for model_name in MODEL_NAMES:
            run_dir = output_dir / model_name
            train_run(
                model_name, settings, run_dir, smoke=True, data_dir=data_dir, smoke_image_ids=report["image_ids"]
            )
            model, checkpoint = load_best_model(run_dir / "best.pt", device=device)
            loader = make_loader(
                "validation", model_name, batch_size=settings.batch_size,
                data_dir=data_dir, image_ids=report["image_ids"]["validation"],
            )
            images, ages, image_ids = next(iter(loader))
            if image_ids.tolist() != report["image_ids"]["validation"]:
                raise RuntimeError("Reloaded model received a different validation batch.")
            with torch.inference_mode():
                predictions = model(images.to(device)).cpu()
            metrics = regression_metrics(ages, predictions)
            if not all(
                math.isclose(value, checkpoint["validation"][name], rel_tol=1e-5, abs_tol=1e-5)
                for name, value in metrics.items()
            ):
                raise RuntimeError(f"Checkpoint metrics differ after reloading {model_name}.")
            report["models"][model_name] = {
                "train_n": len(report["image_ids"]["train"]), "validation_n": len(ages),
                "checkpoint_reloaded": True, **metrics,
            }

    report_path = output_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    results = output_dir / "rsna-colab-smoke-results.zip"
    with ZipFile(results, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.write(report_path, report_path.name)
        for model_name in MODEL_NAMES:
            for filename in ("config.json", "epochs.csv", "summary.json", "best.pt"):
                path = output_dir / model_name / filename
                bundle.write(path, path.relative_to(output_dir).as_posix())
    print(f"SMOKE OK | {gpu or 'CPU'} | PyTorch {torch.__version__} | batch {settings.batch_size}", flush=True)
    print(f"Results: {results}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-zip", type=Path, help="Local ZIP with the eight audited images and label CSV.")
    args = parser.parse_args()
    run_smoke(args.output_dir, args.device, sample_zip=args.sample_zip)


if __name__ == "__main__":
    main()
