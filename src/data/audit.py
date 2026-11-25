"""Validate labels and PNGs in RSNA Bone Age version 2."""

import argparse
import csv
import hashlib
import io
import json
import random
import tempfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image

from src.data.archive import (
    DATASET_VERSION,
    KaggleRangeError,
    RemoteArchive,
    archive_session,
    resolve_archive,
)
from src.data.paths import PROJECT_ROOT


LABEL_FILE = "boneage-training-dataset.csv"
TRAINING_FOLDER = "boneage-training-dataset"
LABEL_COLUMNS = {"id", "boneage", "male"}
SAMPLE_COUNT = 64
SAMPLE_SEED = 42
WORKERS = 8


def read_labels(contents):
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    columns = reader.fieldnames or []
    if len(columns) != len(set(columns)) or not LABEL_COLUMNS <= set(columns):
        raise ValueError(f"Unexpected training CSV columns: {columns}")

    seen_ids = Counter()
    valid_labels = {}
    invalid_rows = []
    row_count = 0
    for row_count, row in enumerate(reader, start=1):
        identifier = (row["id"] or "").strip()
        image_id = None
        if identifier.isascii() and identifier.isdecimal():
            image_id = int(identifier)
            seen_ids[image_id] += 1
        age = (row["boneage"] or "").strip()
        male = (row["male"] or "").strip().casefold()
        problems = []
        if image_id is None:
            problems.append("invalid_id")
        if not age.isascii() or not age.isdecimal():
            problems.append("invalid_boneage")
        if male not in {"true", "false"}:
            problems.append("invalid_male")
        if None in row or any(value is None for value in row.values()):
            problems.append("invalid_column_count")
        if problems:
            invalid_rows.append({"csv_line": reader.line_num, "id": image_id, "problems": problems})
        else:
            valid_labels[image_id] = {"boneage": int(age), "male": male == "true"}

    duplicate_ids = sorted(image_id for image_id, count in seen_ids.items() if count > 1)
    for image_id in duplicate_ids:
        valid_labels.pop(image_id, None)
    return columns, row_count, seen_ids, valid_labels, duplicate_ids, invalid_rows


def index_training_images(members):
    images = defaultdict(list)
    unexpected = []
    for member in members:
        path = PurePosixPath(member.filename)
        if member.is_dir() or not path.parts or path.parts[0] != TRAINING_FOLDER:
            continue
        if path.suffix.casefold() == ".png" and path.stem.isascii() and path.stem.isdecimal():
            images[int(path.stem)].append(member)
        else:
            unexpected.append(member.filename)
    return images, sorted(unexpected)


def inspect_member(bundle, member):
    """Verify ZIP integrity and fully decode one PNG with Pillow."""
    try:
        contents = bundle.read(member)
        with Image.open(io.BytesIO(contents)) as image:
            if image.format != "PNG":
                raise ValueError("File contents are not PNG")
            image.load()
            return {
                "path": member.filename,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "sha256": hashlib.sha256(contents).hexdigest(),
            }
    except KaggleRangeError:
        raise
    except (BadZipFile, OSError, ValueError, SyntaxError, zlib.error, Image.DecompressionBombError) as error:
        return {"path": member.filename, "error": str(error)}


@contextmanager
def open_bundle(source, block_size):
    if isinstance(source, Path):
        with ZipFile(source) as bundle:
            yield bundle
        return
    with archive_session() as session, RemoteArchive(session, source, block_size) as archive:
        with ZipFile(archive) as bundle:
            yield bundle


def decode_members(source, members, full):
    if not members:
        return {}
    ordered = sorted(members, key=lambda member: member.header_offset)
    group_size = (len(ordered) + WORKERS - 1) // WORKERS
    groups = [ordered[start : start + group_size] for start in range(0, len(ordered), group_size)]
    block_size = (16 if full else 2) * 1024**2

    def inspect_group(number_and_group):
        group_number, group = number_and_group
        results = {}
        with open_bundle(source, block_size) as bundle:
            for member in group:
                results[member.header_offset] = inspect_member(bundle, member)
                if full and len(results) % 256 == 0:
                    print(f"Group {group_number}: {len(results)} of {len(group)} PNGs", flush=True)
        return results

    decoded = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        for group_result in executor.map(inspect_group, enumerate(groups, start=1)):
            decoded.update(group_result)
            print(f"Checked {len(decoded)} of {len(members)} selected PNGs", flush=True)
    return decoded


def audit(full, archive_path=None):
    if archive_path is None:
        with archive_session() as session:
            source = resolve_archive(session)
        archive_bytes = source.size
    else:
        source = Path(archive_path)
        archive_bytes = source.stat().st_size

    with open_bundle(source, 2 * 1024**2) as bundle:
        label_files = [member for member in bundle.infolist() if member.filename == LABEL_FILE]
        if len(label_files) != 1:
            raise ValueError(f"Expected exactly one {LABEL_FILE} in the ZIP")
        columns, rows, seen_ids, labels, duplicate_labels, invalid_rows = read_labels(bundle.read(label_files[0]))
        images, unexpected = index_training_images(bundle.infolist())

    duplicate_image_ids = sorted(image_id for image_id, entries in images.items() if len(entries) > 1)
    matched = {image_id for image_id in labels if image_id in images and len(images[image_id]) == 1}
    archive_members = [member for entries in images.values() for member in entries]
    members_by_crc = defaultdict(list)
    for member in archive_members:
        members_by_crc[(member.file_size, member.CRC)].append(member)
    duplicate_candidates = [group for group in members_by_crc.values() if len(group) > 1]

    if full:
        selected = archive_members
    else:
        sample = random.Random(SAMPLE_SEED).sample(sorted(matched), min(SAMPLE_COUNT, len(matched)))
        selected_by_offset = {images[image_id][0].header_offset: images[image_id][0] for image_id in sample}
        for group in duplicate_candidates:
            for member in group:
                selected_by_offset[member.header_offset] = member
        selected = list(selected_by_offset.values())

    print(
        f"Matched {len(matched)} label/image IDs. Decoding {len(selected)} of {len(archive_members)} PNGs.",
        flush=True,
    )
    decoded = decode_members(source, selected, full)
    bad_images = sorted((record for record in decoded.values() if "error" in record), key=lambda row: row["path"])
    exact_groups = defaultdict(list)
    for record in decoded.values():
        if "sha256" in record:
            exact_groups[record["sha256"]].append(record["path"])
    duplicates = [sorted(group) for group in exact_groups.values() if len(group) > 1]

    usable_decoded = []
    for image_id in sorted(matched):
        member = images[image_id][0]
        result = decoded.get(member.header_offset)
        if result and "error" not in result:
            usable_decoded.append({"id": image_id, **labels[image_id], **result})

    return {
        "dataset": DATASET_VERSION,
        "archive_source": "kaggle" if archive_path is None else "local_zip",
        "archive_bytes": archive_bytes,
        "mode": "full" if full else "sample",
        "sample_seed": None if full else SAMPLE_SEED,
        "label_columns": columns,
        "label_rows": rows,
        "training_png_entries": len(archive_members),
        "matched_valid_pairs": len(matched),
        "decoded_pngs": len(decoded),
        "verified_pairs": len(usable_decoded),
        "invalid_label_rows": invalid_rows,
        "duplicate_label_ids": duplicate_labels,
        "duplicate_image_ids": duplicate_image_ids,
        "missing_image_ids": sorted(seen_ids.keys() - images.keys()),
        "orphan_image_ids": sorted(images.keys() - seen_ids.keys()),
        "unexpected_training_files": unexpected,
        "crc_size_candidate_groups": len(duplicate_candidates),
        "unreadable_pngs": bad_images,
        "byte_identical_groups": sorted(duplicates),
        "verified_pairs_manifest": usable_decoded,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Audit a local copy of the Kaggle version 2 ZIP.")
    parser.add_argument("--full", action="store_true", help="Fully decode every training PNG.")
    args = parser.parse_args()
    report = audit(args.full, args.archive)
    destination = PROJECT_ROOT / "artifacts" / f"dataset_audit_{report['mode']}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        temporary_path = output.name
    Path(temporary_path).replace(destination)
    print(f"Verified pairs: {report['verified_pairs']} of {report['matched_valid_pairs']}")
    print(destination)


if __name__ == "__main__":
    main()
