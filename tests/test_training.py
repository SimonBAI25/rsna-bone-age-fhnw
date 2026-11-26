import csv
import math
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.audit import LABEL_FILE
from src.training.train import TRAINING_CONFIG, TrainingSettings, load_best_model, run_epoch, train_run


class ConstantModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.prediction = nn.Parameter(torch.zeros(()))

    def forward(self, inputs):
        return self.prediction.expand(inputs.shape[0])


class TrainingLoopTest(unittest.TestCase):
    def test_epoch_weights_each_observation_equally(self):
        labels = torch.tensor([0.0, 0.0, 0.0, 0.0, 20.0])
        loader = DataLoader(TensorDataset(torch.zeros(5, 1), labels, torch.arange(5)), batch_size=4)
        metrics = run_epoch(ConstantModel(), loader, nn.MSELoss(), torch.device("cpu"))
        self.assertEqual(metrics["n"], 5)
        self.assertEqual(metrics["loss"], 80.0)
        self.assertEqual(metrics["mae_months"], 4.0)
        self.assertAlmostEqual(metrics["rmse_months"], math.sqrt(80))

    def test_training_metrics_use_predictions_before_updates(self):
        loader = DataLoader(
            TensorDataset(torch.zeros(2, 1), torch.ones(2), torch.arange(2)), batch_size=1
        )
        model = ConstantModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
        metrics = run_epoch(model, loader, nn.MSELoss(), torch.device("cpu"), optimizer=optimizer)
        self.assertEqual(metrics["mae_months"], 0.75)
        self.assertEqual(model.prediction.item(), 0.75)

    def test_early_stopping_retains_first_best_checkpoint(self):
        settings = TrainingSettings(**tomllib.loads(TRAINING_CONFIG.read_text(encoding="utf-8"))["training"])
        settings = replace(settings, device="cpu", epochs=4, early_stopping_patience=1, optimizer="sgd", loss="mae")
        inputs, ids = torch.zeros(2, 1), torch.arange(2)
        train = DataLoader(TensorDataset(inputs, torch.zeros(2), ids), batch_size=2)
        validation = DataLoader(TensorDataset(inputs, torch.full((2,), 12.0), ids), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / LABEL_FILE).write_text("test fixture", encoding="utf-8")
            run_dir = root / "run"
            with (
                patch("src.training.train.get_data_dir", return_value=root),
                patch("src.training.train.make_loader", side_effect=[train, validation]),
                patch("src.training.train.build_model", side_effect=lambda *args, **kwargs: ConstantModel()),
            ):
                summary = train_run("cnn", settings, run_dir)
                recovered, checkpoint = load_best_model(run_dir / "best.pt")
            with (run_dir / "epochs.csv").open(newline="", encoding="utf-8") as source:
                epochs = list(csv.DictReader(source))
        self.assertEqual([int(row["epoch"]) for row in epochs], [1, 2])
        self.assertTrue(summary["stopped_early"])
        self.assertEqual(summary["best_epoch"], 1)
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(checkpoint["validation"]["mae_months"], 12.0)
        self.assertFalse(recovered.training)
        self.assertTrue(torch.equal(recovered(inputs), torch.zeros(2)))
