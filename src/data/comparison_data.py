"""Package audited, resized train and validation PNGs for transfer to Colab."""

import argparse
import hashlib
import io
import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from src.data.archive import DATASET_VERSION, archive_session, resolve_archive
from src.data.audit import LABEL_FILE, TRAINING_FOLDER, open_bundle
from src.data.dataset import PREPROCESSING_CONFIG, get_preprocessing
from src.data.split import AUDIT_PATH, SPLIT_PATH, load_split_ids, read_audit


COMPARISON_SPLITS = ("train", "validation")
MANIFEST_FILE = "rsna_comparison_manifest.json"
PART_PREFIX = "RSNA_Vergleich"


def image_path(image_id):
    return Path(TRAINING_FOLDER) / TRAINING_FOLDER / f"{image_id}.png"


def current_geometry():
    return tomllib.loads(PREPROCESSING_CONFIG.read_text(encoding="utf-8"))["geometry"]


def current_split_hash():
    return hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()


def prepare_data(output_dir, archive_path=None):
    records = {row["id"]: row for row in read_audit(AUDIT_PATH)}
    splits = load_split_ids()
    selected = [records[image_id] for split in COMPARISON_SPLITS for image_id in splits[split]]
    preprocess = get_preprocessing("cnn")
    source = archive_path
    if source is None:
        with archive_session() as session:
            source = resolve_archive(session)
    block_size = 16 * 1024**2
    with open_bundle(source, block_size) as archive:
        labels = archive.read(LABEL_FILE)
        ordered = sorted(selected, key=lambda row: archive.getinfo(row["path"]).header_offset)

    output_dir.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        group_size = (len(ordered) + 7) // 8
        groups = [ordered[start : start + group_size] for start in range(0, len(ordered), group_size)]

        def write_part(number_and_group):
            number, group = number_and_group
            path = staging / f"{PART_PREFIX}_{number:02d}.zip"
            checksums = {}
            with open_bundle(source, block_size) as archive, ZipFile(path, "w") as part:
                for index, row in enumerate(group, 1):
                    contents = archive.read(row["path"])
                    if hashlib.sha256(contents).hexdigest() != row["sha256"]:
                        raise ValueError(f"Source PNG {row['id']} differs from the audit.")
                    resized = io.BytesIO()
                    with Image.open(io.BytesIO(contents), formats=["PNG"]) as image:
                        preprocess.resize_grayscale(image).save(resized, format="PNG", compress_level=3)
                    png = resized.getvalue()
                    part.writestr(image_path(row["id"]).as_posix(), png)
                    checksums[str(row["id"])] = hashlib.sha256(png).hexdigest()
                    if index % 256 == 0 or index == len(group):
                        print(f"Part {number}: {index}/{len(group)}", flush=True)
            return path, checksums

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(write_part, enumerate(groups, 1)))
        manifest = {
            "dataset": DATASET_VERSION,
            "split_sha256": current_split_hash(),
            "geometry": current_geometry(),
            "labels_sha256": hashlib.sha256(labels).hexdigest(),
            "images": {image_id: checksum for _, hashes in results for image_id, checksum in hashes.items()},
        }
        with ZipFile(results[0][0], "a") as archive:
            archive.writestr(LABEL_FILE, labels)
            archive.writestr(MANIFEST_FILE, json.dumps(manifest, indent=2) + "\n")
        for path, _ in results:
            path.replace(output_dir / path.name)
    print(f"Packaged {len(manifest['images'])} audited images in {len(results)} ZIPs.", flush=True)


def stage_data(parts, destination):
    """Read only the files named by the comparison manifest and verify their contents."""
    with ZipFile(parts[0]) as archive:
        manifest = json.loads(archive.read(MANIFEST_FILE))
        labels = archive.read(LABEL_FILE)
    if (
        manifest["dataset"] != DATASET_VERSION
        or manifest["split_sha256"] != current_split_hash()
        or manifest["geometry"] != current_geometry()
        or hashlib.sha256(labels).hexdigest() != manifest["labels_sha256"]
    ):
        raise ValueError("The ZIPs do not match the dataset, labels, split or image geometry.")

    splits = load_split_ids()
    ids = {str(image_id) for split in COMPARISON_SPLITS for image_id in splits[split]}
    if set(manifest["images"]) != ids:
        raise ValueError("The image manifest must contain exactly the full train and validation splits.")
    filenames = {image_path(image_id).as_posix(): image_id for image_id in ids}
    seen = set()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary_dir:
        staging = Path(temporary_dir) / "data"
        (staging / image_path(0).parent).mkdir(parents=True)
        for path in parts:
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    name = entry.filename
                    if name in (MANIFEST_FILE, LABEL_FILE) and path == parts[0]:
                        continue
                    if name not in filenames or name in seen:
                        raise ValueError(f"Unexpected or duplicate comparison file: {name}")
                    png = archive.read(entry)
                    if hashlib.sha256(png).hexdigest() != manifest["images"][filenames[name]]:
                        raise ValueError(f"Invalid comparison file checksum: {name}")
                    (staging / name).write_bytes(png)
                    seen.add(name)
        if seen != set(filenames):
            raise ValueError(f"Comparison data is incomplete. Missing {len(filenames) - len(seen)} images.")
        (staging / LABEL_FILE).write_bytes(labels)
        (staging / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        staging.replace(destination)
    return {split: len(splits[split]) for split in COMPARISON_SPLITS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--archive", type=Path, help="Optional local Kaggle version 2 ZIP.")
    inputs.add_argument("--parts", nargs="+", type=Path, help="Verify and stage the prepared comparison ZIPs.")
    args = parser.parse_args()
    if args.parts:
        counts = stage_data(sorted(args.parts), args.output_dir)
        print(f"Verified {counts['train']} training images and {counts['validation']} validation images.")
    else:
        prepare_data(args.output_dir, args.archive)


if __name__ == "__main__":
    main()
