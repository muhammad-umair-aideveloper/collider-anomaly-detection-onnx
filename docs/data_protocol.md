# Data Protocol and Test-Split Audit Trail

## Split Integrity and Hashes

The processed splits (`train.npz`, `val.npz`, `test.npz`, `select.npz`) are generated deterministically by `python/prepare_data.py` from `data/higgs_sample.csv`. Their expected SHA-256 digests are recorded in [`config/split_hashes.json`](../config/split_hashes.json) and verified by `tests/test_data_reproducibility.py`.

## Test-Split Usage Audit Trail

1. **Baseline V0**: evaluated once on `test.npz` to establish baseline ROC AUC and operating-point metrics.
2. **Selected V2**: evaluated once on `test.npz` to establish final autoencoder ROC AUC and operating-point metrics.
3. **Crashed Run**: one aborted run that loaded `test.npz` without computing or recording any metric.

## Rules for Future Test-Split Use

- Every model in the post-hoc reference study (C1, C2, C3) may be evaluated on `test.npz` **at most once**.
- Evaluation must be performed exclusively via `python/compare_references.py`, which refuses a second run unless `--force` is explicitly passed and appends every run to `results/test_usage_log.md`.
- See [`EXPERIMENTS.md`](../EXPERIMENTS.md) for the pre-declared C1–C3 protocol, hypotheses, and limitations.
