"""Synthetic unit tests for guarded one-shot comparison script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from compare_references import run_guarded_comparison


def test_guarded_comparison_guard_log_and_table(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    y_test = np.array([0] * 50 + [1] * 50)
    scores = {
        "ModelA": np.concatenate([rng.normal(0, 1, 50), rng.normal(2, 1, 50)]),
        "ModelB": rng.uniform(0, 1, 100),
    }

    out_json = tmp_path / "comp.json"
    out_md = tmp_path / "comp.md"
    out_fig = tmp_path / "roc.png"
    log_path = tmp_path / "usage.md"

    res = run_guarded_comparison(
        scores, y_test, out_json, out_md, out_fig, log_path, force=False, n_resamples=100
    )
    assert "ModelA" in res and "ModelB" in res
    assert out_json.is_file()
    assert out_md.is_file()
    assert out_fig.is_file()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["ModelA"]["auc"] > 0.7

    # Second run without force must fail
    with pytest.raises(RuntimeError):
        run_guarded_comparison(
            scores, y_test, out_json, out_md, out_fig, log_path, force=False, n_resamples=100
        )

    # Second run with force=True succeeds and appends to log
    run_guarded_comparison(
        scores, y_test, out_json, out_md, out_fig, log_path, force=True, n_resamples=100
    )
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 2
