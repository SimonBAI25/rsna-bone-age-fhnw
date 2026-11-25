import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

from src.data.audit import LABEL_FILE, TRAINING_FOLDER
from src.data.dataset import PREPROCESSING_CONFIG, make_loader


class TrainingAugmentationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        image_dir = self.data_dir / TRAINING_FOLDER / TRAINING_FOLDER
        image_dir.mkdir(parents=True)
        (self.data_dir / LABEL_FILE).write_text(
            "id,boneage,male\n1,84,false\n2,96,true\n3,108,false\n", encoding="utf-8"
        )
        image = Image.new("L", (72, 120))
        ImageDraw.Draw(image).polygon([(16, 97), (53, 106), (45, 15)], fill=178)
        for image_id in (1, 2, 3):
            image.save(image_dir / f"{image_id}.png")
        split_ids = patch(
            "src.data.dataset.load_split_ids", return_value={"train": [1], "validation": [2], "test": [3]}
        )
        split_ids.start()
        self.addCleanup(split_ids.stop)

    def test_training_augmentation_is_seeded_and_keeps_labels(self):
        config_path = self.data_dir / "image_preprocessing.toml"
        config = PREPROCESSING_CONFIG.read_text(encoding="utf-8")
        config_path.write_text(config.replace("enabled = false", "enabled = true"), encoding="utf-8")
        with patch("src.data.dataset.PREPROCESSING_CONFIG", config_path):
            original = next(iter(make_loader("train", "cnn", data_dir=self.data_dir, augment=False)))
            loader = make_loader("train", "cnn", data_dir=self.data_dir, seed=42)
            first = next(iter(loader))
            second = next(iter(loader))
            repeat = next(iter(make_loader("train", "cnn", data_dir=self.data_dir, seed=42)))

        self.assertFalse(torch.equal(original[0], first[0]))
        self.assertFalse(torch.equal(first[0], second[0]))
        torch.testing.assert_close(first[0], repeat[0], rtol=0, atol=0)
        for batch in (original, first, second, repeat):
            self.assertEqual(batch[0].shape, (1, 1, 224, 224))
            self.assertEqual(batch[1].tolist(), [84.0])
            self.assertEqual(batch[2].tolist(), [1])

    def test_validation_and_test_stay_exactly_deterministic(self):
        for split in ("validation", "test"):
            for model in ("cnn", "resnet18"):
                with self.subTest(split=split, model=model):
                    plain = make_loader(split, model, data_dir=self.data_dir, augment=False)
                    requested = make_loader(split, model, data_dir=self.data_dir, augment=True)
                    expected = next(iter(plain))
                    for _ in range(2):
                        for reference, actual in zip(expected, next(iter(requested))):
                            torch.testing.assert_close(reference, actual, rtol=0, atol=0)
