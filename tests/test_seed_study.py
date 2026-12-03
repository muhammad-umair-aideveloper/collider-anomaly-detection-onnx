"""Helper tests for the C3 autoencoder seed-study runner."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from seed_study import DEFAULT_OUT_DIR, DEFAULT_SEEDS, build_train_command, seed_output_dir


def test_seed_study_paths_do_not_touch_main_models() -> None:
    assert DEFAULT_SEEDS == (0, 1, 2, 3, 4)
    assert DEFAULT_OUT_DIR.name == "seed_study"
    for seed in DEFAULT_SEEDS:
        out = seed_output_dir(DEFAULT_OUT_DIR, seed)
        assert out != ROOT / "models"
        assert f"seed_{seed}" in str(out)
        cmd = build_train_command(seed, DEFAULT_OUT_DIR)
        assert "--seed" in cmd
        assert str(seed) in cmd
