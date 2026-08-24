# Day 16 review — shrinkage Mahalanobis baseline

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-022`
- Experiment: `day16-mahalanobis-development-v1`

## Question → experiment → evidence → conclusion

**Question.** Can a training-normal covariance distance use relationships among
all 166 frozen features more consistently than the existing simple and OCSVM
baselines?

**Experiment.** Before inspecting scores, Day 16 fixed one section-specific
Ledoit-Wolf covariance estimator over all 166 training-standardized features.
There was no hyperparameter or feature search. Squared Mahalanobis window
distances were averaged over each recording. The threshold used calibration
normal scores only.

**Evidence.** All three section models used 4,500 source-normal training
windows. No feature had zero training variance. Analytic shrinkage coefficients
were approximately 0.0101, 0.0088 and 0.0143 for sections 00, 01 and 02. All
covariance minimum eigenvalues were positive and all precision matrices were
finite. The run produced 240 recording scores and eight metric rows without
raw, normal-validation, target-adaptation or final-test access.

| Method | Role | ROC-AUC | standardized pAUC@0.1 | FPR | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Frozen OCSVM | model selection | 0.5947 | 0.5819 | 0.0333 | 0.2333 | 0.3684 |
| Frozen six-feature distance | model selection | 0.6378 | 0.5702 | 0.1000 | 0.2667 | 0.3902 |
| Day 16 Mahalanobis | model selection | 0.6306 | 0.5482 | 0.0833 | 0.1833 | 0.2895 |
| Frozen OCSVM | threshold calibration | 0.5506 | 0.5249 | 0.1000 | 0.2000 | 0.3077 |
| Frozen six-feature distance | threshold calibration | 0.4847 | 0.5351 | 0.1000 | 0.1333 | 0.2162 |
| Day 16 Mahalanobis | threshold calibration | 0.5936 | 0.5073 | 0.1000 | 0.1167 | 0.1918 |

The fixed threshold was `267.52447599322545`. On calibration diagnostics it
produced TN 54, FP 6, FN 53 and TP 7.

Section ROC-AUC exposes substantial heterogeneity:

| Role | Section 00 | Section 01 | Section 02 |
|---|---:|---:|---:|
| Model selection | 0.5475 | 0.7150 | 0.6550 |
| Threshold calibration | 0.5125 | 0.8225 | 0.4975 |

**Conclusion.** Mahalanobis distance gives the most consistent overall ROC-AUC
increase over the OCSVM across both reused development roles. That is useful
baseline evidence that covariance relationships carry signal. It is not an
effective operating detector: low-FPR pAUC and fixed-threshold recall remain
weak, and the calibration gain is concentrated in section 01 while sections
00 and 02 are near chance. We therefore retain it as Baseline B2 without
feature retuning or a superiority claim.

## Acceptance checks

- [x] all 166 features and the no-search estimator were declared before results;
- [x] standardizers and covariance matrices used training-normal windows only;
- [x] threshold fitting used 60 calibration-normal recordings only;
- [x] all 240 score rows retain role, parent and five-window provenance;
- [x] covariance/precision/scaler identities are hashed per section;
- [x] overall and section metrics use the frozen evaluator;
- [x] comparisons use exact Day 13 and Day 15 metric hashes;
- [x] no protected role, raw audio, augmentation or deep model was accessed;
- [x] section and low-FPR weaknesses are retained without post-hoc changes.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `development_scores.csv` | `210c70a649bb744e167c588d3a98f299b1ffa302c473de65f2e7033e530c987d` |
| `section_metrics.csv` | `35b9aa70643f932dfd34b723439c62b1bdbd253bec6c39b8793ec0b9fb0cf815` |
| `frozen_baseline_comparison.csv` | `c29966ba5fde20f8683609cbb52335a94a4602636a24c2d7ac096cda7feed15d` |
| `report.json` | `2259e560bd8f75c6ec2b1dba4cd1f9b6f1f0ebca4589ac32c9f477165da8a115` |

## Claim boundary

This is source-domain development evidence using reused ranking and threshold
roles. It does not measure target-domain generalisation, unseen-noise
robustness, edge suitability or final performance. The accepted report records
builder commit `d7f150fb47236ecd5b7852b7d34d769cd6d2d00d`, verifies that all four Day 16
builder files match that commit, and records no unexpected dirty paths. The
unrelated user `LICENSE` modification remained preserved and excluded.
