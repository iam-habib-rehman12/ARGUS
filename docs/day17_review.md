# Day 17 review — paired baseline uncertainty audit

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-023`
- Comparison: `day17-baseline-uncertainty-v1`

## Question → experiment → evidence → conclusion

**Question.** Do any frozen B0 or B2 anomaly scores show a stable paired
ROC-AUC advantage over the handcrafted B1 One-Class SVM on both permitted
development roles?

**Experiment.** Before calculating intervals, Day 17 fixed 5,000
recording-level bootstrap replicates with seed `17082026`. Sampling occurred
with replacement inside every role × section × class stratum, and the same
recording indices were applied to all four methods. The primary estimand was
pooled ROC-AUC; standardised pAUC@0.1 and macro-section ROC-AUC were secondary.
The reference method was fixed as the OCSVM.

**Evidence.** Exact hashes passed for three score files and three published
metric tables. Each method aligned to the same 240 recording identities: 120
per role and 20 per role × section × class stratum. Recalculated point estimates
matched the frozen reports within `1e-12`. No model, feature, threshold, audio
or feature cache was fit or loaded.

| Method | Model-selection ROC-AUC (95% interval) | Calibration ROC-AUC (95% interval) |
|---|---:|---:|
| Handcrafted OCSVM (B1) | 0.5947 [0.4919, 0.6947] | 0.5506 [0.4492, 0.6494] |
| Energy deviation (B0) | 0.5181 [0.4131, 0.6222] | 0.4858 [0.3822, 0.5872] |
| Six-feature distance (B0) | 0.6378 [0.5380, 0.7331] | 0.4847 [0.3836, 0.5864] |
| Shrinkage Mahalanobis (B2) | 0.6306 [0.5328, 0.7239] | 0.5936 [0.4975, 0.6917] |

Primary candidate-minus-OCSVM paired differences were:

| Candidate | Model-selection difference (95% interval) | Calibration difference (95% interval) |
|---|---:|---:|
| Energy deviation | -0.0767 [-0.1731, 0.0197] | -0.0647 [-0.1719, 0.0414] |
| Six-feature distance | 0.0431 [-0.0531, 0.1361] | -0.0658 [-0.1722, 0.0414] |
| Shrinkage Mahalanobis | 0.0358 [-0.0225, 0.0936] | 0.0431 [-0.0214, 0.1103] |

All six ROC-AUC, six pAUC and six macro-section paired intervals included zero.
Consequently, all 18 comparisons were classified `inconclusive` by the frozen
rule, and no candidate met the stable-advantage requirement.

**Conclusion.** Mahalanobis remains a useful B2 reference because its positive
ROC-AUC point difference appeared on both roles, but the current recording
sample does not distinguish it reliably from the OCSVM. The six-feature score
remains inconsistent across roles. We retain B1 and B2 as separate baselines
and do not declare a winner. A deeper B3 model must be evaluated against both;
Day 17 does not justify retuning any existing method.

## Acceptance checks

- [x] source score and metric hashes are exact;
- [x] all four methods share identical recording identities and metadata;
- [x] the resampling unit is the parent recording, never an audio window;
- [x] every replicate preserves role, section and class stratum sizes;
- [x] resampled indices are paired across methods;
- [x] point estimates reconcile with frozen Day 13, 15 and 16 metrics;
- [x] all prospectively declared estimands and paired intervals are retained;
- [x] the inconclusive result is recorded without model selection or retuning;
- [x] normal-validation, target-adaptation and final-test roles remain unused.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `point_estimates.csv` | `d3a66c97dffa9c43defd3c59ecf9d33549942b977e3c131dc197f5501d06e549` |
| `method_intervals.csv` | `f0e21259ea305fee745a99037cc987d79fc4c892475b691a17c8c60c61043c17` |
| `paired_differences.csv` | `0b3ee2933f9acc449435f42cf0a3188bd4e1cd33c18405449996bf908f742b43` |
| `report.json` | `f0a4bbb22b607fe00fa15e71a87b5f7f82518f1d7a294850f052347ebce983eb` |

## Interpretation limits and next gate

A 95% bootstrap interval is not a 95% probability that the true metric lies
inside this one realised interval. It measures resampling variability
conditional on the available development recordings and assumptions. These
roles are reused, source-only development evidence; there is no multiplicity
adjustment and no independent-test, target-domain or publication-quality
superiority claim. Physical machine/session parent lineage is unknown, so
recording independence cannot be proven and hidden dependence could make the
intervals too narrow.

The accepted report records builder commit
`f49d5455c0d22d917487a3fd88140f366bc090cc`, verifies that the module, runner,
configuration and protocol match that commit, and records no unexpected dirty
paths. The unrelated user `LICENSE` modification remained preserved and
excluded. Day 18 may prospectively specify the normal-only B3 autoencoder, but
cannot choose its architecture or loss from Day 17 resamples or protected data.
