"""Guarded one-shot comparison script for C1, C2, and C3 models on the test split."""

from __future__ import annotations

import argparse
import datetime
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from baselines import (
    IsolationForestBaseline,
    MahalanobisBaseline,
    PCAReconstructionBaseline,
)
from metrics_utils import tpr_at_fpr


def bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray, n_resamples: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, y_score[idx])))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auc, float(lo), float(hi)


def evaluate_scores(
    y_true: np.ndarray, y_score: np.ndarray, n_resamples: int = 10000, seed: int = 42
) -> dict[str, float]:
    auc, lo, hi = bootstrap_auc_ci(y_true, y_score, n_resamples=n_resamples, seed=seed)
    return {
        "auc": auc,
        "ci_low": lo,
        "ci_high": hi,
        "tpr_at_fpr_01": tpr_at_fpr(y_true, y_score, 0.01),
        "tpr_at_fpr_05": tpr_at_fpr(y_true, y_score, 0.05),
        "tpr_at_fpr_10": tpr_at_fpr(y_true, y_score, 0.10),
    }


def run_guarded_comparison(
    scores_by_model: dict[str, np.ndarray],
    y_test: np.ndarray,
    out_json: Path,
    out_md: Path,
    out_fig: Path,
    usage_log: Path,
    force: bool = False,
    n_resamples: int = 10000,
) -> dict[str, dict[str, float]]:
    if out_json.exists() and not force:
        raise RuntimeError(f"Refusing to overwrite existing test comparison {out_json}; use --force.")

    results: dict[str, dict[str, float]] = {}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in scores_by_model.items():
        results[name] = evaluate_scores(y_test, scores, n_resamples=n_resamples)
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC={results[name]['auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Overlay: Reference Comparison")
    ax.legend(loc="lower right", fontsize=8)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Reference Comparison on Test Split",
        "",
        "| Model | ROC AUC | 95% CI | TPR@1%FPR | TPR@5%FPR | TPR@10%FPR |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['auc']:.4f} | [{m['ci_low']:.4f}, {m['ci_high']:.4f}] | "
            f"{m['tpr_at_fpr_01']:.4f} | {m['tpr_at_fpr_05']:.4f} | {m['tpr_at_fpr_10']:.4f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    usage_log.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(usage_log, "a", encoding="utf-8") as f:
        f.write(f"- {ts}: compare_references.py (force={force}, models={len(results)})\n")

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    proc = ROOT / "data" / "processed"
    train = np.load(proc / "train.npz")
    x_train_bg = train["X"][train["y"] == 0]
    test = np.load(proc / "test.npz")
    x_test, y_test = test["X"], test["y"]

    scores: dict[str, np.ndarray] = {}
    scores["PCA-7 (4 comp)"] = PCAReconstructionBaseline(4, slice(21, 28)).fit(x_train_bg).score(x_test)
    scores["PCA-28 (8 comp)"] = PCAReconstructionBaseline(8).fit(x_train_bg).score(x_test)
    scores["IsolationForest-200"] = IsolationForestBaseline(200, 42).fit(x_train_bg).score(x_test)
    scores["Mahalanobis-7"] = MahalanobisBaseline(slice(21, 28)).fit(x_train_bg).score(x_test)
    scores["Mahalanobis-28"] = MahalanobisBaseline().fit(x_train_bg).score(x_test)

    sup_path = ROOT / "models" / "supervised_ref.pkl"
    if sup_path.exists():
        with open(sup_path, "rb") as f:
            clf = pickle.load(f)
        scores["Supervised-HGB"] = clf.predict_proba(x_test)[:, 1]

    run_guarded_comparison(
        scores,
        y_test,
        ROOT / "results" / "reference_comparison.json",
        ROOT / "results" / "reference_comparison.md",
        ROOT / "results" / "reference_roc_overlay.png",
        ROOT / "results" / "test_usage_log.md",
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
