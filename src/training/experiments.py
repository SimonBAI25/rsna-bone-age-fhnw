"""Run and export a predefined RSNA comparison or parameter experiment."""

import argparse
import csv
import hashlib
import json
import tomllib
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

from src.data.archive import DATASET_VERSION
from src.data.audit import LABEL_FILE
from src.data.comparison_data import MANIFEST_FILE, current_geometry, current_split_hash
from src.data.paths import PROJECT_ROOT
from src.training.train import read_training_settings, train_run


EXPERIMENT_CONFIG = PROJECT_ROOT / "configs/experiments.toml"


def read_experiment(name, *, seed=None, patience=None):
    plan = tomllib.loads(EXPERIMENT_CONFIG.read_text(encoding="utf-8"))["runs"]
    run = plan[name].copy()
    model = run.pop("model")
    settings = replace(read_training_settings(), device="cuda", **run)
    if seed is not None:
        settings = replace(settings, seed=seed)
    if patience is not None:
        settings = replace(settings, early_stopping_patience=patience)
    return model, settings


def plot_curves(epochs, best_epoch, destination):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 3.5), layout="constrained")
    steps = [int(row["epoch"]) for row in epochs]
    for axis, (key, label) in zip(figure.subplots(1, 2), (("mae_months", "MAE (Monate)"), ("loss", "Loss"))):
        for split, title in (("train", "Training"), ("validation", "Validierung")):
            axis.plot(steps, [float(row[f"{split}_{key}"]) for row in epochs], label=title)
        axis.axvline(best_epoch, color="0.4", linestyle=":", label="Bester Checkpoint")
        axis.set(xlabel="Epoche", ylabel=label)
        axis.legend(frameon=False)
    figure.savefig(destination, dpi=150)


def run_experiment(name, data_dir, results_dir, source_revision=None, *, seed=None, patience=None):
    manifest_bytes = (data_dir / MANIFEST_FILE).read_bytes()
    manifest = json.loads(manifest_bytes)
    labels_sha256 = hashlib.sha256((data_dir / LABEL_FILE).read_bytes()).hexdigest()
    if (
        manifest["dataset"] != DATASET_VERSION
        or manifest["split_sha256"] != current_split_hash()
        or manifest["geometry"] != current_geometry()
        or manifest["labels_sha256"] != labels_sha256
    ):
        raise ValueError("The staged comparison data uses a different dataset, split, geometry or labels.")
    model, settings = read_experiment(name, seed=seed, patience=patience)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{name}-seed{settings.seed}-", dir=results_dir))
    run_files = run_dir / "training"
    archive_path = run_dir.with_suffix(".zip")
    record = {
        "run_id": run_dir.name,
        "experiment": name,
        "model": model,
        "training": asdict(settings),
        "source_revision": source_revision,
        "data_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "started_utc": datetime.now(UTC).isoformat(),
        "status": "running",
    }
    record_path = run_dir / "experiment.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    try:
        summary = train_run(model, settings, run_files, data_dir=data_dir)
        with (run_files / "epochs.csv").open(encoding="utf-8", newline="") as source:
            epochs = list(csv.DictReader(source))
        best = next(row for row in epochs if int(row["epoch"]) == summary["best_epoch"])
        config = json.loads((run_files / "config.json").read_text(encoding="utf-8"))
        with (run_files / "best.pt").open("rb") as checkpoint:
            record["checkpoint_sha256"] = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        record.update({
            "training": config["training"],
            "device": config["device"],
            "gpu": config["gpu"],
            "torch": config["torch"],
            "torchvision": config["torchvision"],
            "train_n": int(best["train_n"]),
            "validation_n": int(best["validation_n"]),
            "best_validation_rmse_months": float(best["validation_rmse_months"]),
            **summary,
        })
        plot_curves(epochs, summary["best_epoch"], run_dir / "learning_curves.png")
        record["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["finished_utc"] = datetime.now(UTC).isoformat()
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in sorted(run_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(run_dir).as_posix())
        print(f"Run-Protokoll: {archive_path}", flush=True)
        print(record_path.read_text(encoding="utf-8"), end="", flush=True)
    return archive_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    plan = tomllib.loads(EXPERIMENT_CONFIG.read_text(encoding="utf-8"))["runs"]
    parser.add_argument("--run", required=True, choices=tuple(plan))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--patience", type=int, help="0 trains all epochs without early stopping")
    args = parser.parse_args()
    run_experiment(args.run, args.data_dir, args.results_dir, args.source_revision, seed=args.seed, patience=args.patience)


if __name__ == "__main__":
    main()
