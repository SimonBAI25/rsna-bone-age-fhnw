"""Reproduce and check the fixed train, validation and test IDs."""

import argparse
import csv
import hashlib
import io
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from src.data.archive import DATASET_VERSION
from src.data.audit import LABEL_COLUMNS
from src.data.paths import PROJECT_ROOT


AUDIT_PATH = PROJECT_ROOT / "artifacts/dataset_audit_full.json"
SPLIT_PATH = PROJECT_ROOT / "configs/splits/rsna_v2.csv"
AGE_EDGES = (0, 36, 72, 108, 144, 180, 216, 240)
SPLIT_NAMES = ("train", "validation", "test")
SEED = 42
HOLDOUT_FRACTION = 0.30


def read_audit(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python -m src.data.audit --full first.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["dataset"] != DATASET_VERSION or report["mode"] != "full":
        raise ValueError("A full audit of the pinned Kaggle dataset version is required.")
    if set(report["label_columns"]) != LABEL_COLUMNS:
        raise ValueError("The label columns changed. Check for group IDs before creating splits.")
    records = report["verified_pairs_manifest"]
    if not len(records) == report["label_rows"] == report["training_png_entries"] == report["verified_pairs"]:
        raise ValueError("The audit does not verify every training label and PNG.")
    if report["byte_identical_groups"] or len({row["sha256"] for row in records}) != len(records):
        raise ValueError("Identical PNGs found. Review their grouping before creating splits.")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Duplicate image IDs in the audit manifest.")
    return sorted(records, key=lambda row: row["id"])


def age_band(age):
    index = bisect_right(AGE_EDGES, age) - 1
    if not 0 <= index < len(AGE_EDGES) - 1:
        raise ValueError(f"Age {age} is outside the configured bands.")
    return AGE_EDGES[index]


def make_splits(records):
    from sklearn.model_selection import train_test_split

    ids = [row["id"] for row in records]
    strata = [age_band(row["boneage"]) * 2 + int(row["male"]) for row in records]
    train, holdout, _, holdout_strata = train_test_split(
        ids, strata, test_size=HOLDOUT_FRACTION, random_state=SEED, stratify=strata
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, random_state=SEED, stratify=holdout_strata
    )
    splits = dict(zip(SPLIT_NAMES, (train, validation, test)))
    assigned = [image_id for split_ids in splits.values() for image_id in split_ids]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
        raise ValueError("Split IDs must be disjoint and cover the verified manifest.")
    return splits


def load_split_ids(path=SPLIT_PATH):
    """Load the frozen IDs with a separate list for each split."""
    splits = {name: [] for name in SPLIT_NAMES}
    seen = set()
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != ["id", "split"]:
            raise ValueError(f"Unexpected split CSV columns in {path}.")
        for row in rows:
            image_id = int(row["id"])
            split = row["split"]
            if split not in splits or image_id in seen:
                raise ValueError(f"Invalid split or repeated image ID {image_id} in {path}.")
            splits[split].append(image_id)
            seen.add(image_id)
    if not all(splits.values()):
        raise ValueError(f"Every split must have at least one image ID in {path}.")
    return splits


def split_csv(splits):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("id", "split"))
    for split, ids in splits.items():
        writer.writerows((image_id, split) for image_id in sorted(ids))
    return output.getvalue().encode("utf-8")


def print_distribution(records, splits):
    split_by_id = {image_id: split for split, ids in splits.items() for image_id in ids}
    counts = Counter(
        (split_by_id[row["id"]], age_band(row["boneage"]), row["male"]) for row in records
    )
    print("| Knochenalter (Monate) | Train | Validation | Test |")
    print("| --- | ---: | ---: | ---: |")
    for start, end in zip(AGE_EDGES, AGE_EDGES[1:]):
        cells = [f"{counts[split, start, False]} / {counts[split, start, True]}" for split in SPLIT_NAMES]
        print(f"| [{start}, {end}) | " + " | ".join(cells) + " |")
    totals = [
        f"{sum(counts[split, start, False] for start in AGE_EDGES[:-1])} / "
        f"{sum(counts[split, start, True] for start in AGE_EDGES[:-1])}"
        for split in SPLIT_NAMES
    ]
    print("| Gesamt | " + " | ".join(totals) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the reproduced CSV to a new file.")
    args = parser.parse_args()

    records = read_audit(AUDIT_PATH)
    splits = make_splits(records)
    csv_bytes = split_csv(splits)
    if args.output is None:
        if SPLIT_PATH.read_bytes() != csv_bytes:
            raise ValueError("The reproduced assignments differ from the fixed split CSV.")
    else:
        with args.output.open("xb") as output:
            output.write(csv_bytes)
    print(" | ".join(f"{split}: {len(ids)}" for split, ids in splits.items()))
    print(f"Split CSV SHA-256: {hashlib.sha256(csv_bytes).hexdigest()}")
    print_distribution(records, splits)


if __name__ == "__main__":
    main()
