"""Unit tests for ROC operating-point metric helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metrics_utils import tpr_at_fpr


def test_tpr_at_fpr_perfect_separation() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    assert tpr_at_fpr(y_true, y_score, 0.01) == pytest.approx(1.0)
    assert tpr_at_fpr(y_true, y_score, 0.05) == pytest.approx(1.0)


def test_tpr_at_fpr_random_and_monotonicity() -> None:
    rng = np.random.default_rng(123)
    y_true = np.array([0] * 500 + [1] * 500)
    y_score = rng.uniform(0.0, 1.0, size=1000)

    t01 = tpr_at_fpr(y_true, y_score, 0.01)
    t05 = tpr_at_fpr(y_true, y_score, 0.05)
    t10 = tpr_at_fpr(y_true, y_score, 0.10)

    assert 0.0 <= t01 <= t05 <= t10 <= 1.0
    assert abs(t10 - 0.10) < 0.05


def test_tpr_at_fpr_invalid_target_raises() -> None:
    y_true = np.array([0, 1])
    y_score = np.array([0.2, 0.8])
    with pytest.raises(ValueError):
        tpr_at_fpr(y_true, y_score, -0.1)
    with pytest.raises(ValueError):
        tpr_at_fpr(y_true, y_score, 1.5)
