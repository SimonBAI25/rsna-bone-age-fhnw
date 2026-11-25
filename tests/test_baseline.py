import math
import unittest

from src.evaluation.baseline import evaluate_validation
from src.evaluation.metrics import regression_metrics


class RegressionMetricsTest(unittest.TestCase):
    def test_mae_and_rmse_match_hand_calculation(self):
        metrics = regression_metrics([96, 108, 120, 132], [96, 108, 120, 112])
        self.assertEqual(metrics, {"mae_months": 5.0, "rmse_months": 10.0})
        self.assertEqual(
            regression_metrics([96, 108], [96, 108]),
            {"mae_months": 0.0, "rmse_months": 0.0},
        )

    def test_metrics_reject_unaligned_or_invalid_vectors(self):
        for targets, predictions in (
            ([], []),
            ([96, 108], [96]),
            ([96, 108], [[96], [108]]),
            ([96], [math.nan]),
            ([math.inf], [96]),
        ):
            with self.subTest(targets=targets, predictions=predictions):
                with self.assertRaises(ValueError):
                    regression_metrics(targets, predictions)


class MedianBaselineTest(unittest.TestCase):
    def test_training_median_and_validation_scores(self):
        contents = (
            b"id,boneage,male\n"
            b"1,150,true\n2,100,false\n3,80,false\n4,130,true\n"
            b"5,115,false\n6,135,true\n7,145,false\n8,216,true\n"
        )
        splits = {"train": [1, 2, 3, 4], "validation": [5, 6, 7], "test": [8]}
        report = evaluate_validation(contents, splits)
        self.assertEqual(report["prediction_months"], 115.0)
        self.assertEqual(report["n_train"], 4)
        self.assertEqual(report["n_validation"], 3)
        self.assertAlmostEqual(report["mae_months"], 50 / 3)
        self.assertAlmostEqual(report["rmse_months"], math.sqrt(1300 / 3))
        self.assertEqual(evaluate_validation(contents.replace(b"8,216", b"8,1"), splits), report)
