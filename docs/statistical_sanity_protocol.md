# Statistical sanity baseline protocol

- Protocol ID: `argus-statistical-sanity-v1`
- Experiment ID: `day15-statistical-sanity-v1`
- Status: frozen before Day 15 result inspection
- Evidence scope: source-domain development roles only

## Question

Do transparent statistics fitted only to normal training audio provide a useful
reference point for the frozen handcrafted-feature One-Class SVM?

This is a sanity question, not a search for a new best model. If a complicated
model cannot improve on a simple and auditable score, its complexity is not yet
justified. A simple score failing is still evidence about what the anomalies do
not reliably change.

## Fixed input and role boundary

Day 15 reuses the exact Day 12 feature cache. Its configured SHA-256 is
`3cbb4a406e1776e3cbb855b1ffe16ffe6797b849327e36cbca298929ef27e8c2`.
The cache contains 14,700 windows from 2,940 source-domain recordings:

- 2,700 source-normal recordings for fitting reference statistics;
- 120 source recordings for ranking diagnostics;
- 120 source recordings for threshold-calibration diagnostics.

Each recording contributes five non-overlapping two-second windows. The cache
loader verifies the complete file hash, metadata hash, schema, feature-name
hash, role set, domain, label/condition agreement, complete window indices and
parent identity consistency before fitting anything.

The following remain prohibited: normal-validation, target-adaptation, final
source test and final target test. Day 15 does not load raw audio, change the
split, normalize using evaluation data, augment audio, tune a feature set or
select between the two sanity methods.

## Primary method: robust energy deviation

For window RMS value `r`, its level is `20 log10(max(r, 1e-12))` dB.
For each section separately, normal training windows define a median `m` and
robust scale `s = 1.4826 MAD`. The window anomaly score is `abs(e - m) / s`.
A zero MAD falls back to training population standard deviation and then to
one only if both scales are zero.

The absolute difference detects unusually quiet or unusually loud behaviour.
It does not diagnose a fault. This was declared the primary sanity baseline
before metrics were calculated.

## Secondary method: transparent diagonal distance

Six pre-declared window summaries are used without covariance terms:

- RMS mean;
- zero-crossing-rate mean;
- spectral-centroid mean;
- spectral-bandwidth mean;
- 85% spectral-roll-off mean;
- spectral-flatness mean.

For each section and feature, mean and population standard deviation are fitted
from normal training windows only. A zero standard deviation becomes one. The
window score is the root mean square of the six standardized deviations. This
is a secondary diagnostic, not a candidate that may replace the primary
baseline after seeing results.

## Aggregation, threshold and metrics

Both methods average their five window scores into one recording score. This
keeps the independent unit aligned with the original recording and avoids
inflating the sample count with correlated windows.

Each method receives one global operating threshold fitted only from the 60
normal recordings in `threshold_calibration_source`. The conservative empirical
rule allows at most a 0.10 normal false-positive rate and does not split tied
scores. Anomalies in that role are used only for a labelled diagnostic after
the threshold is fixed.

ROC-AUC, raw and standardized pAUC at maximum FPR 0.10, precision, recall, F1,
false-positive rate and confusion counts follow the frozen Day 11 evaluator.
Overall and per-section values are retained. Comparisons use the unchanged Day
13 OCSVM overall rows, verified by exact file hash.

## Interpretation limits

The model-selection role has already supported OCSVM hyperparameter selection,
and the calibration role fits operating thresholds. Neither is an untouched
final test. Differences are descriptive development evidence, not confidence
intervals, significance tests, proof of domain generalisation or final
performance estimates. A changed method requires a new prospective experiment
ID and data-role plan.

## Reproduction

```powershell
python scripts/run_statistical_sanity.py
```

The command must reproduce the three curated CSV files and JSON report in
`results/baselines/day15_statistical_sanity_v1/`, after which the full tests and
repository policy checker must pass.
