"""ROC operating-point metric helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Compute True Positive Rate at a fixed False Positive Rate.

    Uses ``sklearn.metrics.roc_curve`` and piecewise-linear interpolation
    (``numpy.interp``) along the resulting ``(fpr, tpr)`` curve.
    """
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.interp(target_fpr, fpr, tpr))
