# Day 20 review — frozen B3 failure and uncertainty analysis

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-026`
- Analysis: `day20-b3-failure-analysis-v1`

## Question → experiment → evidence → conclusion

**Question.** Where does the accepted B3 dense feature autoencoder fail on its
already used source-development recordings, and do paired recording intervals
support a difference from frozen B1 or B2?

**Experiment.** Day 20 hash-checked and exactly aligned B1, B2 and B3 scores
for the same 240 recordings. It retained B3 decisions at the unchanged Day 19
threshold, regenerated the three exact B3 models from the frozen training-only
cache, and rejected the replay unless every seed, epoch, loss and learned-array
fingerprint matched the accepted report. It then summarised all 166 squared
feature residuals and ran 5,000 role/section/class-stratified paired recording
bootstraps with seed `20082026`.

No architecture, epoch, seed, feature, threshold or method was selected. Raw
audio, normal-validation, target-adaptation and final-test roles remained
inaccessible.

**Evidence.** All three B3 model fingerprints reproduced exactly. The frozen
threshold errors were:

| Role | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Model selection | 55 | 5 | 51 | 9 |
| Threshold calibration | 54 | 6 | 56 | 4 |

The primary paired ROC-AUC differences were:

| Comparison | Role | Difference | Paired 95% interval | Classification |
|---|---|---:|---:|---|
| B3 − B1 | Model selection | +0.0239 | [-0.0364, +0.0847] | Inconclusive |
| B3 − B1 | Calibration | +0.0039 | [-0.0536, +0.0636] | Inconclusive |
| B3 − B2 | Model selection | -0.0119 | [-0.0406, +0.0189] | Inconclusive |
| B3 − B2 | Calibration | -0.0392 | [-0.0731, -0.0064] | Lower |

B3 model-selection pAUC@0.1 was also lower than B1 by `-0.0716`, with paired
interval `[-0.1316, -0.0015]`. Its calibration macro-section ROC-AUC was lower
than B2 by `-0.0475`, interval `[-0.0925, -0.0050]`. Nine of twelve declared
paired intervals were inconclusive; three classified B3 as lower. None
classified B3 as higher.

Section 02 is the clearest residual failure. On the calibration role it missed
19 of 20 anomalies and produced four false positives. For 95 of 166 features,
mean anomaly residual was below mean normal residual. Mean anomaly-minus-normal
residual was negative for section-02 log-mel means, log-mel standard deviations,
MFCC means and MFCC standard deviations. These are descriptive associations,
not physical fault explanations.

**Conclusion.** B3 does not show a stable ROC-AUC difference from B1. Its
ranking-role difference from B2 is also inconclusive, but B3 is conditionally
lower than B2 on calibration ROC-AUC and macro-section ROC-AUC and lower than
B1 on ranking-role pAUC. The fixed threshold detects very few anomalies. The
residual sign reversal in section 02 shows that aggregate reconstruction MSE
is not a dependable anomaly ordering for this development sample. This
supports prospectively testing a time-frequency embedding model; it does not
authorize changing B3 or claiming B2 final superiority.

## Acceptance checks

- [x] all cache, model, report, score and metric hashes passed;
- [x] B1/B2/B3 aligned to identical recording identities and metadata;
- [x] all three B3 model and loss identities reproduced before residual use;
- [x] the Day 19 threshold remained unchanged and was not refitted;
- [x] all 240 TP/TN/FP/FN records remain traceable;
- [x] 48 score-distribution summaries and a deterministic SVG exist;
- [x] 996 residual rows cover 166 features × three sections × two roles;
- [x] 18 method intervals and 12 paired differences are retained;
- [x] negative and inconclusive outcomes remain visible;
- [x] no model, feature, threshold, fault, target or final selection occurred;
- [x] committed-builder rerun, final report identity, full tests and repository policy pass.

## Accepted artifact identities

| Artifact | SHA-256 |
|---|---|
| `failure_records.csv` | `c48f58140e56d146c7ddb1a56209c3bfb138b8dcffe36192ff6d3108bf35bd1b` |
| `score_distributions.csv` | `6fef9380c18332bf0fc7f40e32b1bd545c2a9383eaa7cde6dfa1ad5e39dc5a14` |
| `feature_residuals.csv` | `3d8ebad4912b0b5323dee4d1de2534ccc0ddd60c58a219ed4bcbfd2d02c659e1` |
| `method_intervals.csv` | `559e572763769fa4ced196e415e57d71c5e4423199921adf9004a21a45032ed0` |
| `paired_differences.csv` | `74b14e72fa8be7c9c100efb5d49ecf8dcdb627513b3f54beb452164c9e0c7557` |
| `score_distributions.svg` | `d3967fcc024c89e7e6bb17dd9be070875074f4d97959e11a4018e67d6771b683` |
| `report.json` | `6a2152e2ee62506d40eec0a930705957644325bdf6220c48094e9c78cee00daf` |

The accepted report was generated from builder commit
`31a3179b6f786159e3acc2ffd8d58cadc98c0f52`. All Day 20 builders matched that
commit, no unexpected dirty path entered the run, and the unrelated user
`LICENSE` modification remained excluded.

## Limits and next gate

These are reused source-development results. The bootstrap does not measure
training-seed, target, new-machine, session or dataset variability. Physical
session lineage and fault type remain unknown. Residual differences do not
prove why a mechanical anomaly occurred or why a network made a decision.

After the committed rerun, the next prospective gate is the full 2D log-mel
cache and its storage/parity audit. No CNN training begins until that
representation artifact is deterministic and leakage-safe.
