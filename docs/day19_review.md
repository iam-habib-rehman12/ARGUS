# Day 19 review — frozen B3 source-development baseline

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-025`
- Experiment: `day19-autoencoder-development-v1`

## Question → experiment → evidence → conclusion

**Question.** Does the frozen B3 normal-only dense feature autoencoder provide
useful source-development anomaly ranking and low-false-positive behaviour
relative to the frozen B1 OCSVM and B2 Mahalanobis baselines?

**Experiment.** Day 19 reused the exact Day 18 architecture and training
contract without result-driven modification. One `166 → 64 → 16 → 64 → 166`
model was fitted per section. Each model and population standardiser used only
4,500 windows from `model_train_source_normal`, with fixed seeds `18082026`,
`18082027` and `18082028`. Every model ran all 50 epochs and contained 23,606
parameters. Reconstruction MSE was averaged over exactly five windows per
recording. A single operating threshold was fitted from 60 source calibration
normal recordings only.

Only `model_selection_source` and `threshold_calibration_source` were scored.
The run reused the hash-pinned Day 12 feature cache and never accessed raw
audio, normal-validation, target-adaptation or final-test data.

**Evidence.** The run retained 240 recording scores, eight overall/section
metric rows, three section model fingerprints and a descriptive frozen B1/B2/B3
comparison. A same-code replay reproduced the score, metric and comparison CSV
files byte for byte.

| Method | Model-selection ROC-AUC | Model-selection pAUC@0.1 | Calibration ROC-AUC | Calibration pAUC@0.1 |
|---|---:|---:|---:|---:|
| B1 handcrafted OCSVM | 0.5947 | 0.5819 | 0.5506 | 0.5249 |
| B2 shrinkage Mahalanobis | 0.6306 | 0.5482 | 0.5936 | 0.5073 |
| B3 dense feature autoencoder | 0.6186 | 0.5102 | 0.5544 | 0.4927 |

At the calibration-normal threshold `0.5415476475698451`, B3 produced TN 54,
FP 6, FN 56 and TP 4 on the calibration role: FPR 0.10, recall 0.0667 and F1
0.1143. Section-level calibration ROC-AUC was 0.5250, 0.7400 and 0.4250 for
sections 00, 01 and 02 respectively. Training loss decreased from
0.4976/0.5000/0.5016 to 0.1040/0.1335/0.1021 for sections 00/01/02.

**Conclusion.** B3 learned a reproducible normal reconstruction model, but its
current source-development evidence is mixed. It lies between B1 and B2 on
model-selection ROC-AUC, is close to B1 and below B2 on calibration ROC-AUC,
and has the weakest overall pAUC point estimates of the three. Low-FPR recall
is poor and section 02 is a clear error-analysis target. This is a valid
negative/mixed baseline result; B3 will not be redesigned from these scores.

## Acceptance checks

- [x] the accepted Day 18 architecture, optimizer, epochs, features and seeds stayed unchanged;
- [x] every frozen input passed its configured SHA-256 check;
- [x] each section fitted exactly 4,500 source-normal training windows;
- [x] all three models completed 50 epochs with finite losses and 23,606 parameters;
- [x] learned weights, biases, scalers and loss curves have deterministic fingerprints;
- [x] every recording score inherits role, section, label, parent hash and lineage;
- [x] every score aggregates exactly five windows;
- [x] the threshold uses 60 calibration-normal recording scores and no anomalies;
- [x] all overall and section metrics and all outcomes are retained;
- [x] frozen B1/B2 point estimates are compared descriptively without selecting a winner;
- [x] raw, normal-validation, target-adaptation and final data remained inaccessible;
- [x] committed-builder rerun, final report identity, full tests and repository policy pass.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `development_scores.csv` | `8fd4033b2992ac63a1f9a1da116de475c290722524ddb5ecc9111d33c44519c8` |
| `section_metrics.csv` | `3f2ea3410225ec6ac3ec0f32ae3dacc4bdc86cb3b8ca4691e8431ebf6bd51f64` |
| `frozen_baseline_comparison.csv` | `533e582e73da9982c951116d59bb06ac5dff406b93e60e5d8956285af2178e8d` |
| `report.json` | `e66aec3726ff911670e88669a8f6c1740310f07991d8b68eba373bca05bc3eec` |

The section 00/01/02 model fingerprints are respectively
`9d2831fdcd1874fb4078d3b7505673a851af7da438704eb620e23a73f65025b6`,
`6082edd50d00155b6a395a395ed0aeca8469c8f82282715691b188eba6fc4385`
and `26701fd8fe414fa3fcc7c3bb5f944fd527ab26d98a7fe41b1e53ab2054eb5dae`.
No model object is committed.

## Interpretation limits and next gate

Both scored roles are reused source-development data, and only one fixed seed
was run per section. Day 19 estimates neither target-domain generalisation nor
noise robustness, final performance, statistical superiority, physical fault
type or edge readiness. The low recall must not be hidden by reporting only
ROC-AUC.

The accepted report records builder commit
`f203a5c71337c5ef1b9695905e553124a09b1daa`, verifies that all five Day 19
builder files match that commit, and records no unexpected dirty path. The
unrelated user `LICENSE` modification remained preserved and excluded. Any
next error analysis must keep B3 frozen and cannot authorize protected data.
