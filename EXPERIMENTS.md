# Experimental Protocol and Plans

## Post-hoc reference study (written before any code or run)

- **Status**: Post hoc plan fixed before any code or run for C1–C3.
- **Question**: How does the autoencoder's modest ROC AUC compare with simple unsupervised baselines, a supervised ceiling, and its own seed-to-seed variation?
- **C1 (Classical unsupervised references, fitted on training background only)**:
  - PCA reconstruction error: 4 components on the 7 high-level features; 8 components on all 28 standardized features.
  - Isolation Forest: 200 trees, defaults otherwise.
  - Mahalanobis distance: training mean and covariance; on the 7 high-level features and on all 28 standardized features.
  - Sanity scores on the selection set; one final evaluation on the test set.
- **C2 (Supervised reference — upper reference, not an anomaly detector)**:
  - Histogram gradient boosting classifier with default settings trained on a new disjoint split of 5,000 background and 5,000 signal events drawn from pool rows that are in none of the training, validation, test, and selection splits; no tuning; one test evaluation.
- **C3 (Autoencoder seed-to-seed variation)**:
  - The selected autoencoder variant retrained with the same configuration for seeds 0 to 4, thresholds per seed from validation only, one test evaluation per seed; no selection among seeds.
- **Metrics**:
  - ROC AUC with 95% bootstrap interval (10,000 resamples, fixed seed).
  - True positive rate (TPR) at false positive rates (FPR) of 1%, 5%, and 10%.
- **Hypotheses (tested, not claimed)**:
  - H1: at least one classical unsupervised reference has an AUC point estimate at or above that of the selected autoencoder (the autoencoder is not better than simple baselines).
  - H2: the supervised reference exceeds the best unsupervised AUC by more than 0.10.
  - H3: the standard deviation of the autoencoder AUC over the 5 seeds is below 0.01.
  - Report each as supported, not supported, or unclear by these thresholds only.
- **Test-split protection**:
  - Every model is evaluated on the test split exactly once, by a script that refuses to run a second time unless forced and appends every run to a usage log.
- **Limitations**:
  - One dataset sample, one split, simulated data, default settings for the baselines, and the supervised reference uses signal labels.
