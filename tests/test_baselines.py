"""Unit tests for classical unsupervised baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from baselines import (
    IsolationForestBaseline,
    MahalanobisBaseline,
    PCAReconstructionBaseline,
)


def test_baselines_outliers_shapes_and_determinism() -> None:
    rng = np.random.default_rng(7)
    x_bg = rng.normal(0.0, 1.0, size=(300, 28)).astype(np.float32)
    x_in = rng.normal(0.0, 1.0, size=(50, 28)).astype(np.float32)
    x_out = rng.normal(6.0, 1.0, size=(50, 28)).astype(np.float32)

    models = [
        PCAReconstructionBaseline(n_components=4, feature_slice=slice(21, 28)),
        PCAReconstructionBaseline(n_components=8),
        IsolationForestBaseline(n_estimators=200, random_state=42),
        MahalanobisBaseline(feature_slice=slice(21, 28)),
        MahalanobisBaseline(),
    ]

    for model in models:
        model.fit(x_bg)
        s_in = model.score(x_in)
        s_out = model.score(x_out)
        assert s_in.shape == (50,)
        assert s_out.shape == (50,)
        assert np.mean(s_out) > np.mean(s_in)

    # Determinism check for IsolationForest
    m1 = IsolationForestBaseline(n_estimators=200, random_state=42).fit(x_bg)
    m2 = IsolationForestBaseline(n_estimators=200, random_state=42).fit(x_bg)
    np.testing.assert_allclose(m1.score(x_in), m2.score(x_in))
