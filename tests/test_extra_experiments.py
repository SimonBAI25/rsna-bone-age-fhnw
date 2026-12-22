import unittest
from dataclasses import asdict

import torch
from PIL import Image

from src.data.dataset import get_preprocessing
from src.models.bone_age import build_model
from src.training.experiments import read_experiment


class ExtraExperimentsTest(unittest.TestCase):
    def test_each_run_changes_only_its_factor(self):
        _, reference = read_experiment("cnn-reference")
        expected = {
            "cnn-rotation": {"augment": True, "augmentation_kinds": "rotation"},
            "cnn-brightness": {"augment": True, "augmentation_kinds": "brightness"},
            "cnn-flip": {"augment": True, "augmentation_kinds": "flip"},
            "cnn-contrast": {"augment": True, "augmentation_kinds": "contrast"},
            "cnn-dropout": {"dropout": 0.3},
        }
        for run, change in expected.items():
            _, settings = read_experiment(run)
            self.assertEqual(
                {k: v for k, v in asdict(settings).items() if v != getattr(reference, k)}, change)

    def test_seed_and_patience_can_be_overridden(self):
        _, reference = read_experiment("cnn-reference")
        _, settings = read_experiment("cnn-flip", seed=43, patience=0)
        changed = {k: v for k, v in asdict(settings).items() if v != getattr(reference, k)}
        self.assertEqual(changed, {"seed": 43, "early_stopping_patience": 0, "augment": True, "augmentation_kinds": "flip"})

    def test_kinds_are_isolated_and_default_sequence_is_unchanged(self):
        neutral = {"angle": 0.0, "brightness": 1.0, "contrast": 1.0, "flip": False}
        for kind, key in (("rotation", "angle"), ("brightness", "brightness"), ("contrast", "contrast"), ("flip", "flip")):
            sampler = get_preprocessing("cnn", training=True, augment=True, augmentation_kinds=kind).augmentation
            generator = torch.Generator().manual_seed(42)
            samples = [sampler.sample(generator) for _ in range(200)]
            for other in neutral.keys() - {key}:
                self.assertTrue(all(s[other] == neutral[other] for s in samples))
            self.assertGreater(len({s[key] for s in samples}), 1)
        sampler = get_preprocessing("cnn", training=True, augment=True).augmentation
        new, old = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
        for _ in range(50):
            sample = sampler.sample(new)
            rotation, brightness = torch.rand(2, generator=old).mul(2).sub(1).tolist()
            self.assertEqual((sample["angle"], sample["brightness"]), (rotation * 5.0, 1 + brightness * 0.05))

    def test_flip_mirrors_image(self):
        image = Image.effect_noise((224, 224), 60)
        prep = get_preprocessing("cnn")
        self.assertTrue(torch.equal(prep.transform(image, flip=True), prep.transform(image).flip(-1)))

    def test_dropout_keeps_initial_weights_and_is_off_in_eval(self):
        torch.manual_seed(42); plain = build_model("cnn")
        torch.manual_seed(42); dropped = build_model("cnn", dropout=0.3)
        for a, b in zip(plain.state_dict().values(), dropped.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(a, b))
        x = torch.rand(2, 1, 224, 224)
        self.assertTrue(torch.equal(plain.eval()(x), dropped.eval()(x)))
        with torch.no_grad():
            for block in dropped.features: block.eval()
            dropped.dropout.train()
            self.assertFalse(torch.equal(dropped(x), dropped(x)))


if __name__ == "__main__":
    unittest.main()
