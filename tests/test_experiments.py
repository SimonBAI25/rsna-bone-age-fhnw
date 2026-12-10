import unittest
from dataclasses import asdict

from src.training.experiments import read_experiment


class ExperimentPlanTest(unittest.TestCase):
    def test_each_cnn_variant_changes_only_its_planned_factor(self):
        reference_model, reference = read_experiment("cnn-reference")
        pretrained_model, settings = read_experiment("resnet18-reference")
        self.assertEqual((reference_model, pretrained_model), ("cnn", "resnet18"))
        self.assertEqual(settings, reference)
        self.assertEqual(reference.device, "cuda")
        for run, factor, value in (
            ("cnn-learning-rate", "learning_rate", 0.0003),
            ("cnn-batch-size", "batch_size", 16),
            ("cnn-augmentation", "augment", True),
        ):
            with self.subTest(run=run):
                model, candidate = read_experiment(run)
                self.assertEqual(model, reference_model)
                changed = {key: item for key, item in asdict(candidate).items() if item != getattr(reference, key)}
                self.assertEqual(changed, {factor: value})
