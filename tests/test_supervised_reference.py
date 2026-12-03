"""Unit tests for C2 supervised-reference classifier on synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from supervised_reference import train_supervised_reference


def test_supervised_reference_synthetic() -> None:
    rng = np.random.default_rng(7)
    x_bg = rng.normal(0.0, 1.0, size=(100, 28)).astype(np.float32)
    x_sig = rng.normal(3.0, 1.0, size=(100, 28)).astype(np.float32)
    x = np.vstack([x_bg, x_sig])
    y = np.array([0] * 100 + [1] * 100, dtype=np.int64)

    clf = train_supervised_reference(x, y, random_state=42)
    probs = clf.predict_proba(x)[:, 1]
    assert probs.shape == (200,)
    assert np.mean(probs[100:]) > np.mean(probs[:100])
