import csv
import hashlib
import io
import json
import math
import tempfile
import tomllib
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image

from src.data.archive import DATASET_VERSION
from src.data.audit import LABEL_FILE
from src.data.comparison_data import MANIFEST_FILE, current_geometry, image_path
from src.data.dataset import PREPROCESSING_CONFIG
from src.evaluation.baseline import evaluate_validation
from src.evaluation.holdout import evaluate_holdout, main as holdout_main
from src.evaluation.selection import EXPECTED_RUNS, main as selection_main, select_models
from src.models.bone_age import RESNET18_WEIGHTS, build_model
from src.training.experiments import read_experiment


class HoldoutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.splits = {"train": [11, 14], "validation": [16], "test": [19, 21]}
        for module in ("src.evaluation.selection", "src.evaluation.holdout", "src.data.dataset"):
            self.enterContext(patch(f"{module}.load_split_ids", return_value=self.splits))
        self.labels = b"id,boneage,male\n11,80,false\n14,100,true\n16,90,false\n19,60,true\n21,100,false\n"
        self.split_hash = "a" * 64
        for module in ("src.evaluation.selection", "src.evaluation.holdout"):
            self.enterContext(patch(f"{module}.current_split_hash", return_value=self.split_hash))
        labels_hash = hashlib.sha256(self.labels).hexdigest()
        self.baseline = {
            "model": "median_baseline",
            "dataset": DATASET_VERSION,
            "split": "validation",
            "split_sha256": self.split_hash,
            "labels_sha256": labels_hash,
            **evaluate_validation(self.labels, self.splits),
        }
        self.manifest = json.dumps({
            "dataset": DATASET_VERSION,
            "split_sha256": self.split_hash,
            "labels_sha256": labels_hash,
            "geometry": current_geometry(),
        }).encode()

        self.reports = {}
        for name, (mae, rmse) in zip(EXPECTED_RUNS, [(10, 14), (20, 25), (10, 12), (10, 12)]):
            model, training = read_experiment(name)
            self.reports[name] = {
                "experiment": name, "model": model, "training": asdict(training), "device": "cuda",
                "run_id": f"{name}-fixture", "status": "completed", "source_revision": "b" * 40,
                "data_manifest_sha256": hashlib.sha256(self.manifest).hexdigest(),
                "train_n": 2, "validation_n": 1, "best_epoch": 5, "epochs_completed": 10,
                "best_validation_mae_months": mae, "best_validation_rmse_months": rmse,
                "checkpoint_sha256": "c" * 64,
            }

    def freeze(self):
        return select_models(self.baseline, list(self.reports.values()), self.manifest)

    def test_selection_requires_all_runs_and_applies_both_tiebreaks(self):
        self.assertEqual(self.freeze()["selected"], {"cnn": "cnn-learning-rate", "resnet18": "resnet18-reference"})
        removed = self.reports.pop("cnn-batch-size")
        with self.assertRaisesRegex(ValueError, "four planned runs"):
            self.freeze()
        self.reports["cnn-batch-size"] = {**removed, "data_manifest_sha256": "d" * 64}
        with self.assertRaisesRegex(ValueError, "cnn-batch-size"):
            self.freeze()

    def test_evaluation_verifies_and_scores_both_checkpoints_on_the_same_ids(self):
        archive_path = self.root / "fixture.zip"
        records = [{"id": image_id} for image_id in self.splits["train"] + self.splits["validation"]]
        with ZipFile(archive_path, "w") as archive:
            archive.writestr(LABEL_FILE, self.labels)
            for image_id in reversed(self.splits["test"]):
                png = io.BytesIO()
                Image.new("L", (16, 24), image_id).save(png, "PNG")
                path = image_path(image_id).as_posix()
                archive.writestr(path, png.getvalue())
                records.append({"id": image_id, "path": path, "sha256": hashlib.sha256(png.getvalue()).hexdigest()})

        selection_path = self.root / "selection.json"
        output_dir = self.root / "results"
        paths = {name: self.root / f"{name}.pt" for name in ("cnn", "resnet18")}
        preprocessing = tomllib.loads(PREPROCESSING_CONFIG.read_text(encoding="utf-8"))
        for model_name, experiment, age in (("cnn", "cnn-learning-rate", 65), ("resnet18", "resnet18-reference", 110)):
            model = build_model(model_name, pretrained=False)
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.fill_(age)
            run = self.reports[experiment]
            torch.save({
                "model": model_name, "epoch": run["best_epoch"], "model_state_dict": model.state_dict(),
                "validation": {
                    "n": run["validation_n"], "mae_months": run["best_validation_mae_months"],
                    "rmse_months": run["best_validation_rmse_months"],
                },
                "config": {
                    "dataset": DATASET_VERSION, "split_sha256": self.split_hash,
                    "labels_sha256": self.baseline["labels_sha256"], "preprocessing": preprocessing,
                    "smoke": False, "training": run["training"],
                    "weights": RESNET18_WEIGHTS.name if model_name == "resnet18" else None,
                },
            }, paths[model_name])
            with paths[model_name].open("rb") as source:
                run["checkpoint_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()

        with patch("src.evaluation.holdout.read_audit", return_value=records) as audit:
            with self.assertRaisesRegex(FileNotFoundError, "Freeze and version"):
                evaluate_holdout(selection_path, paths, output_dir, archive_path=archive_path)
            baseline_path = self.root / "baseline.json"
            baseline_path.write_text(json.dumps(self.baseline), encoding="utf-8")
            report_paths = []
            for name, run in self.reports.items():
                path = self.root / f"{name}.json"
                path.write_text(json.dumps(run), encoding="utf-8")
                report_paths.append(str(path))
            comparison_zip = self.root / "comparison.zip"
            with ZipFile(comparison_zip, "w") as archive:
                archive.writestr(MANIFEST_FILE, self.manifest)
            with patch("sys.argv", [
                "selection", "--baseline", str(baseline_path), "--reports", *report_paths,
                "--comparison-zip", str(comparison_zip), "--output", str(selection_path),
            ]):
                selection_main()
            self.assertNotIn(b"\r", selection_path.read_bytes())
            with self.assertRaisesRegex(ValueError, "cnn checkpoint"):
                evaluate_holdout(selection_path, {"cnn": paths["resnet18"]}, output_dir, archive_path=archive_path)
            audit.assert_not_called()
            original_row = records[-1]
            records[-1] = {**original_row, "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "differs from the audit"):
                evaluate_holdout(selection_path, paths, output_dir, archive_path=archive_path)
            self.assertFalse(output_dir.exists())
            records[-1] = original_row
            with patch("sys.argv", [
                "holdout", "--selection", str(selection_path), "--cnn-checkpoint", str(paths["cnn"]),
                "--resnet18-checkpoint", str(paths["resnet18"]), "--output-dir", str(output_dir),
                "--archive", str(archive_path),
            ]):
                holdout_main()
        report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual({name: row["n"] for name, row in report["models"].items()}, {
            "median_baseline": 2, "cnn": 2, "resnet18": 2,
        })
        self.assertAlmostEqual(report["models"]["median_baseline"]["rmse_months"], math.sqrt(500))
        self.assertEqual(report["models"]["cnn"]["mae_months"], 20)
        self.assertEqual(report["models"]["resnet18"]["mae_months"], 30)
        with (output_dir / "predictions.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([int(row["id"]) for row in rows], [19, 21])
        self.assertEqual([float(row["cnn_months"]) for row in rows], [65, 65])


if __name__ == "__main__":
    unittest.main()
