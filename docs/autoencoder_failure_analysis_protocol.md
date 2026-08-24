# Day 20 frozen B3 failure-analysis protocol

## Question

Where does the accepted B3 dense feature autoencoder fail on its two already
used source-development roles, and do paired recording-level intervals support
a performance difference from frozen B1 or B2?

Day 20 explains a frozen result. It does not improve, select or replace B3.

## Inputs and permissions

The analysis hash-pins the accepted Day 19 report, B1/B2/B3 recording scores
and metrics, the Day 12 feature cache and metadata, and the unchanged B3 model
and experiment configurations. Only `model_selection_source` and
`threshold_calibration_source` scores are compared.

The exact section models may be regenerated from the frozen training-normal
cache solely to calculate squared residuals for the 166 features. Every seed,
loss curve and learned-array fingerprint must reproduce Day 19 before a
residual is accepted. This replay is not a new training choice.

Normal-validation, target-adaptation, final source/target and raw audio are
prohibited. The Day 19 threshold remains unchanged. Fault type and severity
are unknown and must not be inferred from residuals.

## Diagnostics

1. Align B1, B2 and B3 to identical parent recording IDs, roles, sections and
   labels.
2. Retain every B3 true/false positive/negative at the frozen threshold.
3. Summarise normal and anomalous score distributions by method, role and
   section without changing a threshold.
4. Compare training-normal, diagnostic-normal and diagnostic-anomaly B3
   squared residuals for every feature and section.
5. Run 5,000 paired recording bootstraps, stratified by role, section and
   label, for ROC-AUC, standardised pAUC@0.1 and macro-section ROC-AUC.
6. Report B3-minus-B1 and B3-minus-B2 intervals. An interval containing zero
   is inconclusive; no method is selected from this audit.

## Interpretation boundary

The two roles are reused development samples. Resampling measures conditional
recording uncertainty, not training-seed, target-domain, new-machine or
dataset uncertainty. A low residual for an anomaly does not prove that B3 is
"too powerful"; a high residual does not identify a physical fault. Findings
may motivate the prospectively designed 2D log-mel model, but cannot rewrite
the B3 baseline.
