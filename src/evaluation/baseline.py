"""Evaluate the constant training median on the fixed validation split."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from src.data.archive import DATASET_VERSION
from src.data.audit import LABEL_FILE, read_labels
from src.data.paths import PROJECT_ROOT, get_data_dir
from src.data.split import SPLIT_PATH, load_split_ids
from src.evaluation.metrics import regression_metrics


REPORT_PATH = PROJECT_ROOT / "artifacts/median_baseline_validation.json"


def evaluate_validation(label_contents, split_ids):
    _, _, _, labels, duplicates, invalid = read_labels(label_contents)
    train_ids = split_ids["train"]
    validation_ids = split_ids["validation"]
    if duplicates or invalid or any(image_id not in labels for image_id in train_ids + validation_ids):
        raise ValueError("The label CSV has invalid, duplicate or missing labels for the baseline.")

    train_ages = [labels[image_id]["boneage"] for image_id in train_ids]
    validation_ages = [labels[image_id]["boneage"] for image_id in validation_ids]
    prediction = float(median(train_ages))
    return {
        "n_train": len(train_ages),
        "n_validation": len(validation_ages),
        "prediction_months": prediction,
        **regression_metrics(validation_ages, [prediction] * len(validation_ages)),
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    label_contents = (get_data_dir() / LABEL_FILE).read_bytes()
    report = {
        "model": "median_baseline",
        "dataset": DATASET_VERSION,
        "split": "validation",
        "labels_sha256": hashlib.sha256(label_contents).hexdigest(),
        "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        **evaluate_validation(label_contents, load_split_ids()),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=REPORT_PATH.parent) as directory:
        temporary_path = Path(directory) / REPORT_PATH.name
        summary = json.dumps(report, indent=2, allow_nan=False)
        temporary_path.write_text(summary + "\n", encoding="utf-8")
        temporary_path.replace(REPORT_PATH)
    print(summary)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
