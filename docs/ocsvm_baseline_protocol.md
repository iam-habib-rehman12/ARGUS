# Handcrafted-feature One-Class SVM baseline protocol

## Status

Implemented on Day 12 as a development-only baseline. The current result was
produced from an uncommitted working tree and is therefore evidence for
implementation/debugging, not a frozen thesis result. A clean-commit rerun is
required before comparison tables are frozen.

## Question

Can a classical one-class model, fitted only on normal source-domain machine
sound, assign larger anomaly scores to held-out anomalous source recordings
than to held-out normal source recordings?

This is a baseline question. It does not test noise robustness, target-domain
generalisation, edge deployment, or the proposed main model.

## Data permissions

| Purpose | Frozen role | Recordings | Conditions used |
|---|---|---:|---|
| Feature-scaler and OCSVM fitting | `model_train_source_normal` | 2,700 | Normal only |
| Hyperparameter selection | `model_selection_source` | 120 | 60 normal, 60 anomaly |
| Threshold fitting | `threshold_calibration_source` | 60 of 120 | Normal only |
| Threshold diagnostics | `threshold_calibration_source` | 120 | 60 normal, 60 anomaly |

`normal_validation_source`, target-adaptation recordings, and both final-test
roles are prohibited. Target-domain performance is deliberately unknown
because every strict target evaluation recording is protected final test.

## Representation

Each verified ten-second recording produces five non-overlapping two-second
windows. Every window uses the frozen 166-value Day 9 summary representation:
log-mel mean/std, MFCC mean/std, and transparent time/spectral statistics.
Window features retain their exact parent recording and split role.

## Model

- one section-specific RBF One-Class SVM for each of sections `00`, `01`, and
  `02`;
- one section-specific standard-score transform fitted on that section's
  normal training windows only;
- anomaly score `= -decision_function`, so larger is more anomalous;
- recording score is the arithmetic mean of its five window scores;
- one global `(nu, gamma)` setting is selected for all sections.

The reviewed grid is `nu ∈ {0.01, 0.05, 0.1}` and
`gamma_multiplier ∈ {0.5, 1, 2}`, where
`gamma = gamma_multiplier / 166`. Selection maximizes macro section ROC-AUC on
`model_selection_source`; ties use standardized pAUC, smaller `nu`, then a
gamma multiplier nearer one.

## Threshold

After hyperparameter selection, a single conservative recording-level
threshold is fitted from only the 60 normal calibration scores. With the
inclusive `score >= threshold` decision and maximum normal FPR `0.1`, no
anomalous calibration label is used to choose the threshold.

## Artifact policy

The 19 MB feature cache and serialized models remain under ignored `outputs/`.
The deliberately curated 240-row recording-score table and machine-readable
development report are tracked under `results/baselines/`. The report records
hashes for its code, configurations, cache, score table, and local model files.

## Interpretation rule

Model-selection metrics are optimistic because that role selected the
hyperparameters. Calibration metrics are threshold diagnostics, not final
performance. Neither may be described as target-domain or final-test evidence.

## Day 13 freeze

The accepted development run is pinned to commit `b70546b` and clean report
SHA-256 `e2044cc300e756567b1a1cee6e18a803dac2c38580ea7ebb7421e2bfa1f23f71`.
The Day 13 analysis independently reconciles the threshold and metrics from
the identical 240-row score table. It records the weak result without changing
the representation, candidate grid, score aggregation, or threshold policy.
