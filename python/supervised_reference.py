"""Supervised-reference classifier (C2) using HistGradientBoostingClassifier."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = ROOT / "data" / "processed" / "supervised_ref.npz"
DEFAULT_MODEL_OUT = ROOT / "models" / "supervised_ref.pkl"


def train_supervised_reference(
    x_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(random_state=random_state)
    clf.fit(x_train, y_train)
    return clf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data = np.load(args.split)
    clf = train_supervised_reference(data["X"], data["y"], random_state=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(clf, f)
    print(f"Saved supervised reference model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
