"""Freeze the final models using only the completed validation runs."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from src.data.archive import DATASET_VERSION
from src.data.comparison_data import MANIFEST_FILE, current_geometry, current_split_hash
from src.data.paths import PROJECT_ROOT
from src.data.split import load_split_ids
from src.evaluation.baseline import REPORT_PATH
from src.training.experiments import read_experiment


SELECTION_PATH = PROJECT_ROOT / "configs/final_selection.json"
CNN_RUNS = ("cnn-reference", "cnn-learning-rate", "cnn-batch-size")
RESNET_RUN = "resnet18-reference"
EXPECTED_RUNS = (CNN_RUNS[0], RESNET_RUN, *CNN_RUNS[1:])


def validation_errors(mae, rmse):
    valid = all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in (mae, rmse))
    return valid and (mae <= rmse or math.isclose(mae, rmse))


def choose_models(by_name):
    if set(by_name) != set(EXPECTED_RUNS):
        raise ValueError("Exactly one completed report for each of the four planned runs is required.")
    cnn = min(CNN_RUNS, key=lambda name: (
        by_name[name]["best_validation_mae_months"], by_name[name]["best_validation_rmse_months"]
    ))
    return {"cnn": cnn, "resnet18": RESNET_RUN}


def select_models(baseline, reports, manifest_bytes):
    ids = load_split_ids()
    train_n, validation_n = len(ids["train"]), len(ids["validation"])
    split_hash = current_split_hash()
    manifest = json.loads(manifest_bytes)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if (
        manifest["dataset"] != DATASET_VERSION
        or manifest["split_sha256"] != split_hash
        or manifest["geometry"] != current_geometry()
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["labels_sha256"])
    ):
        raise ValueError("The comparison manifest differs from the fixed dataset, split or geometry.")
    if (
        baseline["model"] != "median_baseline"
        or baseline["dataset"] != DATASET_VERSION
        or baseline["split"] != "validation"
        or baseline["split_sha256"] != split_hash
        or baseline["labels_sha256"] != manifest["labels_sha256"]
        or (baseline["n_train"], baseline["n_validation"]) != (train_n, validation_n)
        or not validation_errors(baseline["mae_months"], baseline["rmse_months"])
        or not math.isfinite(baseline["prediction_months"])
        or baseline["prediction_months"] < 0
    ):
        raise ValueError("The validation baseline differs from the fixed setup.")

    by_name = {report["experiment"]: report for report in reports}
    if len(reports) != len(EXPECTED_RUNS) or set(by_name) != set(EXPECTED_RUNS):
        raise ValueError("Exactly one completed report for each of the four planned runs is required.")
    revision = by_name[CNN_RUNS[0]]["source_revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The comparison runs must identify a full source revision.")
    for name in EXPECTED_RUNS:
        report = by_name[name]
        model, settings = read_experiment(name)
        if (
            report["status"] != "completed"
            or report["model"] != model
            or not re.fullmatch(re.escape(name) + r"-[A-Za-z0-9_-]+", report["run_id"])
            or report["source_revision"] != revision
            or report["data_manifest_sha256"] != manifest_hash
            or report["training"] != asdict(settings)
            or report["device"] != settings.device
            or (report["train_n"], report["validation_n"]) != (train_n, validation_n)
            or not 1 <= report["best_epoch"] <= report["epochs_completed"] <= settings.epochs
            or not re.fullmatch(r"[0-9a-f]{64}", report["checkpoint_sha256"])
            or not validation_errors(report["best_validation_mae_months"], report["best_validation_rmse_months"])
        ):
            raise ValueError(f"{name} does not match the completed validation experiment required by the plan.")

    return {
        "dataset": DATASET_VERSION,
        "split_sha256": split_hash,
        "labels_sha256": manifest["labels_sha256"],
        "comparison_manifest_sha256": manifest_hash,
        "source_revision": revision,
        "baseline": baseline,
        "cnn_selection_rule": "Lowest validation MAE, then lowest RMSE, then experiment plan order.",
        "selected": choose_models(by_name),
        "validation_runs": by_name,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=REPORT_PATH)
    parser.add_argument("--reports", type=Path, nargs=4, required=True)
    parser.add_argument("--comparison-zip", type=Path, required=True, help="ZIP containing the comparison manifest")
    parser.add_argument("--output", type=Path, default=SELECTION_PATH)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    with ZipFile(args.comparison_zip) as archive:
        selection = select_models(baseline, reports, archive.read(MANIFEST_FILE))
    contents = json.dumps(selection, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(contents)
    print(f"Selection saved to {args.output}")
    for name in selection["selected"].values():
        print(selection["validation_runs"][name]["run_id"])


if __name__ == "__main__":
    main()
