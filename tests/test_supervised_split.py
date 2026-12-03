"""Unit tests for disjoint supervised-reference split generator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from prepare_supervised_split import build_supervised_split


def _make_synthetic_pool(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    n_total = 200
    x = rng.normal(size=(n_total, 28)).astype(np.float32)
    y = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    cols = ["label"] + [f"f{i}" for i in range(28)]
    df = pd.DataFrame(np.column_stack([y, x]), columns=cols)
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    proc = tmp_path / "processed"
    proc.mkdir()
    np.savez_compressed(proc / "train.npz", X=x[:20], y=y[:20])
    np.savez_compressed(proc / "val.npz", X=x[20:40], y=y[20:40])
    np.savez_compressed(proc / "test.npz", X=x[100:120], y=y[100:120])
    np.savez_compressed(proc / "select.npz", X=x[120:140], y=y[120:140])
    return csv_path, proc


def test_supervised_split_disjointness_counts_and_determinism(tmp_path: Path) -> None:
    csv_path, proc = _make_synthetic_pool(tmp_path)
    out1 = tmp_path / "sup1.npz"
    out2 = tmp_path / "sup2.npz"

    x1, y1 = build_supervised_split(csv_path, proc, out1, n_per_class=30, seed=99)
    x2, y2 = build_supervised_split(csv_path, proc, out2, n_per_class=30, seed=99)

    assert x1.shape == (60, 28)
    assert (y1 == 0).sum() == 30
    assert (y1 == 1).sum() == 30
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)

    used = set()
    for fname in ("train.npz", "val.npz", "test.npz", "select.npz"):
        for row in np.load(proc / fname)["X"]:
            used.add(row.tobytes())
    for row in x1:
        assert row.tobytes() not in used
