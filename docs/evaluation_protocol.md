# Evaluation protocol

## Status

Frozen at the recording-role level on Day 6 and executable at the binary-metric
level on Day 11. The authoritative assignment is
`data/splits/mimii_due_pump_primary_v1.csv`; its generation contract is
`configs/splits/mimii_due_pump_primary_v1.toml`. The reference metric
implementation is `src/argus/evaluation/metrics.py`, initially governed by
`configs/evaluation/synthetic_metrics_v1.toml`. Model-specific aggregation,
threshold method, and final-test access must be declared prospectively in an
experiment configuration without changing recording membership.

Day 7 makes these permissions executable through
`configs/leakage/mimii_due_pump_primary_v1.toml` and
`scripts/check_leakage.py`. A later experiment is invalid if its operation,
derivatives, or provenance record does not pass that guard.

## Non-negotiable rules

1. Model fitting uses only recordings permitted by the named protocol.
2. Training inputs must be normal for normal-only experiments.
3. All windows inherit the split of their parent recording.
4. Normalization parameters are fitted on training data only.
5. Augmentation sources are recorded and limited to approved training or declared external resources.
6. Hyperparameters are selected using validation data only.
7. Thresholds are fitted without final-test scores or labels.
8. Source and target performance are reported separately.
9. Final-test results do not trigger model, feature, or threshold changes.

## Protocol families

### `source_only_domain_generalisation`

Target-domain audio is unavailable to fitting, normalization, augmentation, feature selection, threshold fitting, and hyperparameter selection. This is the strict domain-generalisation track.

### `source_plus_target_fewshot`

Only explicitly provided normal target-domain training recordings may be used. This is target-assisted or few-shot adaptation and must not be described as strict domain generalisation.

## Required metrics

Threshold-free:

- ROC-AUC overall where aggregation is defined;
- source-domain ROC-AUC;
- target-domain ROC-AUC;
- pAUC with the declared maximum FPR, initially 0.1 to match the DCASE 2021 task convention.

Thresholded:

- precision;
- recall;
- F1;
- false-positive rate;
- confusion matrix;
- threshold value, fitting method, and fitting split.

Accuracy may be included for completeness but cannot be the headline metric.

## Frozen Day 11 metric conventions

- Binary label `0` is normal; label `1` is anomalous.
- A larger score means more anomalous.
- Equal scores enter the ROC curve as one threshold group, never in arbitrary
  row order.
- ROC-AUC is trapezoidal area under FPR versus TPR.
- At maximum FPR `m = 0.1`, raw pAUC is the interpolated area over `[0, m]`.
  The standardized value uses the McClish/scikit-learn-compatible mapping:
  `0.5 * (1 + (raw - 0.5*m^2) / (m - 0.5*m^2))`.
- A fixed threshold predicts anomaly when `score >= threshold`.
- Precision, recall, F1 and FPR with zero denominators are `null`, accompanied
  by an explicit undefined-metric reason; they are not silently set to zero.
- Score distributions retain domain, section and condition identity and use
  fixed histogram edges declared in configuration.
- Overall pooled metrics are descriptive only. Source, target, and declared
  section-domain cells remain separately available.

The Day 11 fixture is synthetic known-answer evidence only. Its metric values
are not model or dataset results.

Day 12 applies these metric conventions to real development scores. Because
strict target recordings are all protected final test, the first OCSVM run
reports source model-selection and source calibration diagnostics only. It
records target performance as `not_calculated`. Model-selection metrics cannot
serve as an unbiased estimate because they selected the hyperparameters;
calibration metrics cannot serve as final performance because that role fits
the threshold.

Day 13 freezes the clean Day 12 run at commit `b70546b`, pins its report,
score-table and feature-cache hashes, and independently recomputes the frozen
threshold and all development metrics from the 240 recording scores. The Day
13 reporter is analysis-only: it cannot load audio/features, fit a model,
change the threshold, expand the candidate grid, or access any protected role.
Its section distributions and representative errors are descriptive evidence,
not new tuning inputs.

## Frozen Day 6 data roles

| Role | Count | Permitted purpose |
|---|---:|---|
| `model_train_source_normal` | 2,700 | Model, learned feature transform, normalization, and training-augmentation input |
| `normal_validation_source` | 300 | Normal-only early stopping and training diagnostics |
| `model_selection_source` | 120 | Hyperparameter/feature selection and model comparison |
| `threshold_calibration_source` | 120 | Threshold fitting and threshold diagnostics |
| `final_source_test` | 360 | Frozen source-domain reporting only |
| `reserved_target_adaptation_normal` | 9 | Separately declared target-assisted experiment only |
| `final_target_test` | 600 | Frozen target-domain reporting only |

Each source-test section-condition stratum contributes 20 recordings to model
selection, 20 to threshold calibration, and 60 to final source reporting. Each
section contributes 900 provided source-training recordings to model fitting
and 100 to normal validation. Every provided target-test recording is final
test. These counts are a project protocol decision, not an inferred property
of unseen dataset metadata.

## Threshold policy

A normal-only threshold method may use only the normal-condition rows in
`threshold_calibration_source`. The initial executable policy chooses a
conservative empirical threshold whose inclusive `score >= threshold` rule
does not exceed the configured normal false-positive count and does not split
equal-score ties. A supervised operating-point method may use both conditions
in that role, but must be named as supervised calibration. Choosing the method
or its parameters from either final role is prohibited.
`normal_validation_source` is not a substitute threshold set.

## Section, identity, and aggregation policy

Sections are assignment strata and future reporting strata; they are not
promoted to verified physical-machine identities. Filename attributes do not
establish recording lineage or shared pump identity. Because parent-recording
lineage is unavailable, record-level exclusivity is the strongest currently
supported grouping claim.

Primary results must report each section separately for source and target
domains. A macro average over declared section-domain cells may be a summary;
an all-recording pooled result is descriptive and cannot replace the separate
results. Any different aggregation must be justified before final-test access.

## Final-test access rule

Final-test waveforms, labels, features, scores, and distributions remain
development-inaccessible. They may be scored only after the feature pipeline,
model, hyperparameters, seed policy, threshold method, aggregation, and result
table schema are frozen. The first access must be logged. A disappointing
final result does not authorize returning to model selection.
