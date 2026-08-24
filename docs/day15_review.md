# Day 15 review — statistical sanity baselines

- Date: 2026-08-24 (Asia/Karachi)
- Gate: complete; committed-builder rerun accepted
- Issue: `ARGUS-021`
- Protocol: `docs/statistical_sanity_protocol.md`
- Experiment: `day15-statistical-sanity-v1`

## Question → experiment → evidence → conclusion

**Question.** Do simple, transparent normal-only statistics establish a useful
reference for judging the frozen OCSVM?

**Experiment.** Two methods were declared before reading their results. The
primary method measures absolute robust deviation of window RMS level from a
section-specific training-normal reference. The secondary method measures a
diagonal standardized distance over six fixed transparent audio summaries.
Both reuse the frozen Day 12 cache, average five windows per recording and fit
their thresholds from calibration-normal recordings only.

**Evidence.** The exact cache and metadata hashes passed. It contained only
2,700 fitting, 120 model-selection and 120 threshold-calibration source
recordings. The run wrote 480 recording-score rows (240 per method), 16 metric
rows and a six-row comparison with the frozen Day 13 OCSVM. No raw audio,
normal-validation, target-adaptation or final-test item was accessed.

| Method | Role | ROC-AUC | standardized pAUC@0.1 | FPR | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Frozen OCSVM | model selection | 0.5947 | 0.5819 | 0.0333 | 0.2333 | 0.3684 |
| Primary energy deviation | model selection | 0.5181 | 0.5439 | 0.0667 | 0.1500 | 0.2466 |
| Secondary six-feature distance | model selection | 0.6378 | 0.5702 | 0.1000 | 0.2667 | 0.3902 |
| Frozen OCSVM | threshold calibration | 0.5506 | 0.5249 | 0.1000 | 0.2000 | 0.3077 |
| Primary energy deviation | threshold calibration | 0.4858 | 0.5146 | 0.1000 | 0.0833 | 0.1408 |
| Secondary six-feature distance | threshold calibration | 0.4847 | 0.5351 | 0.1000 | 0.1333 | 0.2162 |

The primary energy threshold was `3.0853404206442394`; it produced TN 54, FP
6, FN 55 and TP 5 on the full calibration diagnostic. The secondary threshold
was `1.191491488097063`; it produced TN 54, FP 6, FN 52 and TP 8. The OCSVM at
its frozen threshold produced TN 54, FP 6, FN 48 and TP 12.

**Conclusion.** Energy deviation is not competitive on these development
roles. The secondary score's higher model-selection AUC does not repeat on
calibration, so promoting it as the best method would be cherry-picking. The
OCSVM remains weak, but on this evidence it is the more stable of the three
references. This negative result suggests that supplied anomalies are not
consistently separable by global energy or these six independent summaries.

## Acceptance checks

- [x] method definitions and primary/secondary status were configured before results;
- [x] normal reference fitting used only `model_train_source_normal`;
- [x] threshold fitting used 60 calibration-normal recordings per method;
- [x] recording aggregation retained parent identity and five-window counts;
- [x] exact cache, metadata and frozen-OCSVM hashes passed;
- [x] overall and section metrics were produced with the frozen evaluator;
- [x] failure tests reject scope/method drift and invalid numeric inputs;
- [x] no target, final, augmentation, deep-model, dashboard or hardware work occurred;
- [x] weak and inconsistent results were retained without post-hoc feature changes.

## Artifact identities

| Artifact | SHA-256 |
|---|---|
| `development_scores.csv` | `7e3074fd8074c04e355b29ba45cc7a6cf1420033d1f231ea9986c3396fe7ae9d` |
| `section_metrics.csv` | `ad5ae9cbc687649fcdc67d779cbb2cef5a5ec3197552d9f241a7026538b5ae17` |
| `ocsvm_comparison.csv` | `0cc2b43cf86ece45c5b650ef1108dcb4fde5da4c1bdcb1f820df56bb22b8d7f2` |
| `report.json` | `6cdac94b5f0534decd7ab67b9cc0ed669e8f8f8f22b6aba223123260df11ec50` |

## Claim boundary and next gate

Day 15 is development evidence only. The final receipt records committed
builder commit `251c32103b3992cc24a2e50e9e4899b1fc794648`, verifies that every
Day 15 builder matches that commit, and records no unexpected dirty path. The
pre-existing user `LICENSE` change was preserved and explicitly excluded. This
result does not measure target-domain shift,
unseen-noise robustness or edge suitability and does not justify any final
performance claim. A later method must be prospective and must not rewrite or
hide this result. Day 16 may implement the planned PCA/covariance or
Mahalanobis-style normality baseline, but it may not use Day 15 calibration
anomalies to tune a new feature subset.
