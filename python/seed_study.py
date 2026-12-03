"""Seed-study runner (C3) for the selected autoencoder configuration."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "models" / "seed_study"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def seed_output_dir(base_dir: Path, seed: int) -> Path:
    return base_dir / f"seed_{seed}"


def build_train_command(seed: int, out_dir: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "python" / "train.py"),
        "--seed",
        str(seed),
        "--output-dir",
        str(seed_output_dir(out_dir, seed)),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    for seed in args.seeds:
        out = seed_output_dir(args.output_dir, seed)
        out.mkdir(parents=True, exist_ok=True)
        cmd = build_train_command(seed, args.output_dir)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
