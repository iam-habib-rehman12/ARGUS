# Evaluation protocol

## Status

Frozen at the recording-role level on Day 6. The authoritative assignment is
`data/splits/mimii_due_pump_primary_v1.csv`; its generation contract is
`configs/splits/mimii_due_pump_primary_v1.toml`. Model-specific aggregation,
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
`threshold_calibration_source`. A supervised operating-point method may use
both conditions in that role, but must be named as supervised calibration.
Choosing the method or its parameters from either final role is prohibited.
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
