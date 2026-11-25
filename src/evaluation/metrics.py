"""Errors in months for scalar bone-age predictions."""

import numpy as np


def regression_metrics(targets, predictions):
    """Calculate MAE and RMSE for one prediction per target."""
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if targets.ndim != 1 or not targets.size or targets.shape != predictions.shape:
        raise ValueError("Targets and predictions must be non-empty vectors of the same length.")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Targets and predictions must be finite.")

    errors = predictions - targets
    return {
        "mae_months": float(np.abs(errors).mean()),
        "rmse_months": float(np.sqrt(np.square(errors).mean())),
    }
