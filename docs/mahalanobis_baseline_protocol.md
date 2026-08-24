# Shrinkage Mahalanobis baseline protocol

- Model ID: `argus-shrinkage-mahalanobis-v1`
- Experiment ID: `day16-mahalanobis-development-v1`
- Method ID: `all_features_ledoit_wolf_mahalanobis_sq`
- Status: frozen before Day 16 result inspection
- Evidence scope: source-domain development roles only

## Question

Does a training-normal full-covariance distance capture useful development
anomaly structure beyond the frozen energy, diagonal-statistical and OCSVM
baselines?

This is a no-search classical baseline. It tests whether relationships among
all frozen features carry useful information. It is not PCA component tuning,
feature selection, robust outlier trimming or a deep-learning experiment.

## Frozen input and permissions

Day 16 reuses the exact Day 12 feature cache with SHA-256
`3cbb4a406e1776e3cbb855b1ffe16ffe6797b849327e36cbca298929ef27e8c2`.
It contains 14,700 two-second windows from 2,940 source recordings. Exactly
2,700 normal recordings fit the model, 120 support ranking diagnostics and 120
support threshold-calibration diagnostics. Each recording has five windows.

The cache hash, metadata hash, schema, 166-name feature hash, role set, source
domain, labels, complete window indices and parent identities are checked by
the frozen Day 15 cache guard before fitting. Normal-validation,
target-adaptation, final source and final target roles remain prohibited. The
run does not load raw audio.

## Training-only transformation

For each section separately, each of the 166 frozen features receives a mean
and population standard deviation fitted from `model_train_source_normal`
windows only. Zero standard deviations would become one and be reported; none
may be silently removed. Model-selection, calibration and protected data never
fit these values.

The standardized training vectors then fit one Ledoit-Wolf shrinkage covariance
estimator per section. The estimator analytically determines its shrinkage
coefficient, stores the precision matrix and assumes the training vectors have
already been centered. The fixed block size of 1,000 is a memory setting and
does not define a model candidate. The implementation is pinned to
scikit-learn 1.9.0. See the official
[`LedoitWolf` documentation](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html).

No manual shrinkage coefficient, feature subset, PCA component count,
contamination fraction or model-selection grid exists.

## Score and recording aggregation

For a standardized window vector `z` and training precision matrix `P`, the
anomaly score is the squared Mahalanobis distance `z^T P z`. Larger values mean
farther from the section's normal training distribution. Five window scores are
averaged into one recording score, keeping the original recording as the
evaluation unit.

This score measures statistical distance. It does not identify a fault type,
prove physical machine identity or imply Gaussian data are a perfect model of
pump sound.

## Threshold and evaluation

One global threshold is fitted from only the 60 normal recordings in
`threshold_calibration_source`, using the frozen conservative maximum normal
FPR of 0.10. Calibration anomalies are scored only after the threshold is
fixed. Metrics follow the Day 11 evaluator and are reported overall and for
sections 00, 01 and 02:

- ROC-AUC;
- raw and standardized pAUC at maximum FPR 0.10;
- precision, recall, F1 and false-positive rate;
- confusion counts at the fixed threshold.

The comparison table uses hash-pinned Day 13 OCSVM and Day 15 statistical
metric files. All comparison roles are reused development evidence, not an
untouched final test. No significance, target-domain or final-performance claim
is allowed.

## Reproduction

```powershell
python scripts/run_mahalanobis_baseline.py
```

The command writes recording scores, section metrics, a four-method comparison
and a provenance report under
`results/baselines/day16_mahalanobis_development_v1/`. Final acceptance requires
a rerun from committed builders, the full tests and repository-policy PASS.
