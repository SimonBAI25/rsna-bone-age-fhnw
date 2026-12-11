import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image, ImageDraw

from src.data.audit import LABEL_FILE
from src.data.comparison_data import MANIFEST_FILE, image_path, prepare_data, stage_data
from src.data.dataset import get_preprocessing


class ComparisonDataTest(unittest.TestCase):
    def test_staged_resize_preserves_model_input_and_excludes_test(self):
        image = Image.new("L", (443, 799))
        ImageDraw.Draw(image).polygon([(16, 600), (300, 640), (178, 35)], fill=178)
        raw = io.BytesIO()
        image.save(raw, format="PNG")
        png = raw.getvalue()
        splits = {"train": [11, 14], "validation": [16], "test": [19]}
        labels = b"id,boneage,male\n11,84,false\n14,96,true\n16,108,false\n19,120,true\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.zip"
            records = []
            with ZipFile(source, "w") as archive:
                archive.writestr(LABEL_FILE, labels)
                for image_id in (11, 14, 16, 19):
                    name = image_path(image_id).as_posix()
                    archive.writestr(name, png)
                    records.append({"id": image_id, "path": name, "sha256": hashlib.sha256(png).hexdigest()})
            with (
                patch("src.data.comparison_data.read_audit", return_value=records),
                patch("src.data.comparison_data.load_split_ids", return_value=splits),
            ):
                parts_dir = root / "parts"
                prepare_data(parts_dir, source)
                parts = sorted(parts_dir.glob("*.zip"))
                with self.assertRaisesRegex(ValueError, "Missing 1 images"):
                    stage_data(parts[:-1], root / "incomplete")
                self.assertFalse((root / "incomplete").exists())
                data_root = root / "prepared"
                self.assertEqual(stage_data(parts, data_root), {"train": 2, "validation": 1})
            self.assertEqual((data_root / LABEL_FILE).read_bytes(), labels)
            self.assertNotIn(b"\r", (data_root / MANIFEST_FILE).read_bytes())
            self.assertFalse((data_root / image_path(19)).exists())
            with Image.open(data_root / image_path(11)) as staged:
                for name in ("cnn", "resnet18"):
                    preprocess = get_preprocessing(name)
                    self.assertTrue(torch.equal(preprocess(image), preprocess(staged)))
                    self.assertTrue(torch.equal(
                        preprocess.transform(image, angle=4.0, brightness=0.98),
                        preprocess.transform(staged, angle=4.0, brightness=0.98),
                    ))
