"""Generate disjoint 5,000 + 5,000 supervised-reference split from HIGGS pool."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "higgs_sample.csv"
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_HASHES = ROOT / "config" / "split_hashes.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_existing_splits(processed_dir: Path, hashes_path: Path) -> None:
    expected = json.loads(hashes_path.read_text(encoding="utf-8"))
    mapping = {
        "train": "train.npz",
        "validation": "val.npz",
        "test": "test.npz",
        "selection": "select.npz",
    }
    for key, fname in mapping.items():
        fpath = processed_dir / fname
        actual = _sha256(fpath)
        print(f"{fname}: {actual} (expected {expected[key]})")
        if actual != expected[key]:
            raise RuntimeError(f"Split hash mismatch for {fname}: {actual} != {expected[key]}")


def build_supervised_split(
    raw_csv: Path,
    processed_dir: Path,
    output_path: Path,
    n_per_class: int = 5000,
    seed: int = 2025,
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(raw_csv)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    x_all = df.iloc[:, 1:].values.astype(np.float32)
    y_all = df.iloc[:, 0].values.astype(np.int64)

    used_rows: set[bytes] = set()
    for fname in ("train.npz", "val.npz", "test.npz", "select.npz"):
        data = np.load(processed_dir / fname)
        x_split = data["X"].astype(np.float32)
        for row in x_split:
            used_rows.add(row.tobytes())

    keep_mask = np.array([row.tobytes() not in used_rows for row in x_all], dtype=bool)
    x_pool = x_all[keep_mask]
    y_pool = y_all[keep_mask]

    rng = np.random.default_rng(seed)
    bg_idx = np.where(y_pool == 0)[0]
    sig_idx = np.where(y_pool == 1)[0]
    if len(bg_idx) < n_per_class or len(sig_idx) < n_per_class:
        raise ValueError(
            f"Insufficient pool rows: bg={len(bg_idx)}, sig={len(sig_idx)}, need {n_per_class}"
        )

    chosen_bg = rng.choice(bg_idx, size=n_per_class, replace=False)
    chosen_sig = rng.choice(sig_idx, size=n_per_class, replace=False)
    chosen = np.concatenate([chosen_bg, chosen_sig])
    rng.shuffle(chosen)

    x_out = x_pool[chosen]
    y_out = y_pool[chosen]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, X=x_out, y=y_out)
    return x_out, y_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--output", type=Path, default=DEFAULT_PROCESSED / "supervised_ref.npz")
    parser.add_argument("--hashes", type=Path, default=DEFAULT_HASHES)
    parser.add_argument("--n-per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    verify_existing_splits(args.processed_dir, args.hashes)
    x_out, y_out = build_supervised_split(
        args.input, args.processed_dir, args.output, args.n_per_class, args.seed
    )
    print(f"Saved {args.output}: X={x_out.shape}, bg={(y_out == 0).sum()}, sig={(y_out == 1).sum()}")
    verify_existing_splits(args.processed_dir, args.hashes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
