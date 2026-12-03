"""Data reproducibility tests for processed HIGGS splits."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HASHES_PATH = ROOT / "config" / "split_hashes.json"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_SAMPLE = ROOT / "data" / "higgs_sample.csv"

SPLIT_FILES = {
    "train": "train.npz",
    "validation": "val.npz",
    "test": "test.npz",
    "selection": "select.npz",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def test_local_processed_splits_match_committed_hashes() -> None:
    expected = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    missing = [name for name in SPLIT_FILES.values() if not (PROCESSED_DIR / name).is_file()]
    if missing:
        pytest.skip(f"Processed split files absent locally: {missing}")

    for key, filename in SPLIT_FILES.items():
        actual = _sha256(PROCESSED_DIR / filename)
        assert actual == expected[key], f"{filename} hash mismatch: {actual} != {expected[key]}"


def test_regenerate_splits_from_sample_matches_hashes(tmp_path: Path) -> None:
    if not RAW_SAMPLE.is_file():
        pytest.skip(f"Source sample absent locally: {RAW_SAMPLE}")

    expected = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    out_dir = tmp_path / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [sys.executable, str(ROOT / "python" / "prepare_data.py"), "--input", str(RAW_SAMPLE), "--output-dir", str(out_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"prepare_data.py failed: {res.stderr}"

    for key, filename in SPLIT_FILES.items():
        actual = _sha256(out_dir / filename)
        assert actual == expected[key], f"Regenerated {filename} hash mismatch: {actual} != {expected[key]}"
