# Evaluation protocol

## Status

Draft policy only. The data-dependent split must be finalized and frozen on Day 6 after the manifest and audit exist.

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

### `source_only_dg`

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

## Finalization questions for Day 6

- Which sections are development, validation, and sealed holdout units?
- Do filename attributes reveal shared pump identities across sections?
- Is parent-recording grouping possible?
- Is threshold calibration based only on normal validation recordings?
- When, if ever, may the sealed holdout be opened?
- What aggregation is valid across sections and domains?
