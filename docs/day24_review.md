# Day 24 review — B5 paired uncertainty and frozen-threshold failures

- Date: 2026-08-25 (Asia/Karachi)
- Gate: accepted after unchanged committed-builder replay
- Issue: `ARGUS-030`
- Analysis: `day24-b5-uncertainty-failure-v1`

## Question → experiment → evidence → conclusion

**Question.** Are the frozen B5-minus-B1/B2/B3 differences stable under
paired recording resampling, and which fixed-threshold errors limit B5?

**Experiment.** Day 24 hash-pinned the accepted score, metric and report
identities for B1, B2, B3 and B5. All four methods reconciled to the same 240
source-development recordings, including 20 recordings in every role ×
section × label stratum and five parent windows per score. No model was loaded,
trained, retrained or selected.

The analysis ran 5,000 fixed-seed bootstrap replicates. Each replicate sampled
recordings with replacement inside role/section/label strata and applied the
same indices to every method. It retained pooled ROC-AUC, standardized pAUC at
FPR 0.1, macro-section ROC-AUC and individual-section ROC-AUC differences. It
also applied the unchanged Day 23 threshold `120.02521644045348` to every B5
score and retained each false positive and false negative.

**Evidence.** All 18 pooled B5-minus-reference intervals were inconclusive.
The primary ROC-AUC differences were:

| Reference | Role | B5 minus reference | Paired 95% interval | Classification |
|---|---|---:|---:|---|
| B1 OCSVM | ranking | +0.0344 | [-0.0397, 0.1117] | inconclusive |
| B1 OCSVM | calibration | +0.0106 | [-0.0747, 0.0969] | inconclusive |
| B2 Mahalanobis | ranking | -0.0014 | [-0.0739, 0.0714] | inconclusive |
| B2 Mahalanobis | calibration | -0.0325 | [-0.1150, 0.0481] | inconclusive |
| B3 autoencoder | ranking | +0.0106 | [-0.0667, 0.0889] | inconclusive |
| B3 autoencoder | calibration | +0.0067 | [-0.0836, 0.0928] | inconclusive |

B5's own ranking ROC-AUC interval was [0.5303, 0.7267]; its calibration
ROC-AUC interval was [0.4567, 0.6622]. Of 18 exploratory section comparisons,
16 were inconclusive. Against B2 on the ranking role, section 00 was higher
(difference +0.1150, interval [0.0050, 0.2401]) while section 01 was lower
(difference -0.1650, interval [-0.3201, -0.0125]). Because these section tests
are exploratory and unadjusted, they identify heterogeneity rather than two
confirmatory discoveries.

At the unchanged threshold, the combined two-role outcomes were TN 110, FP 10,
FN 97 and TP 23. Calibration sections 01 and 02 each detected 0/20 anomalies.
Every section-01 anomaly scored below 118.914 and every section-02 anomaly
below 108.847, both below the global threshold. Section 02 simultaneously had
three calibration normals above threshold. This is a calibration failure, not
evidence about physical fault types.

**Conclusion.** B5 has learned a different and sometimes useful ranking, but
the available development recordings do not show a stable advantage over any
of B1-B3. Its global threshold has severe section-dependent recall failure.
The valid conclusion is inconclusive comparative evidence plus a clear future
research question: a separately prospective experiment must improve
robustness/calibration without tuning on these errors. B5, its score and its
threshold remain unchanged after Day 24.

## Acceptance checks

- [x] all 12 accepted score/metric/report inputs passed exact SHA-256 checks;
- [x] all four methods aligned to 240 identical recording identities;
- [x] every role/section/label stratum contained 20 recordings;
- [x] every score represented exactly five parent windows;
- [x] recalculated point estimates matched all frozen metric tables;
- [x] 5,000 paired recording-level replicates completed with seed 24082026;
- [x] all 18 pooled and 18 section differences were retained;
- [x] all 10 false positives and 97 false negatives remained traceable;
- [x] threshold outcomes matched every frozen Day 23 confusion row;
- [x] no training, threshold fitting, selection, audio/cache or protected role was accessed;
- [x] no independent-test, publication-superiority or fault-type claim was made;
- [x] unchanged committed-builder replay reproduces every artifact identity;
- [x] complete tests and repository policy pass after the committed replay.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `point_estimates.csv` | `2032dbac6bd69fb78a4015ee2997ff5697a86393a99fbccf776ce3f2cd6bc126` |
| `method_intervals.csv` | `e405d41d0980cdc3d77a84638816ccb3668ec07b6948c874fccfb239024d565c` |
| `paired_differences.csv` | `f280d736571b7489af68be5223d4c0b98aad8e570b2c10db9f7bc071d6d9dc43` |
| `section_differences.csv` | `6542c7200e4b50bda8e3214eeaf8033d60229bd8ea8a277cd3bf353a36982f8a` |
| `failure_records.csv` | `2f570456839b1d8508ad515f13ade35d270045506114a71340a7b68fc6af55b2` |
| `score_distributions.csv` | `f144762575a70126c4094f59da1e3cfafd1efd55189cf20b3470cb8ccc83baa8` |
| `report.json` | `9f6a1ca2dc3047b44cf645bcd9cc11f4cbdef10c36d12cb5a38a9710f8e0b3f7` |

The accepted report records builder commit
`29a760655e78ed80fba46d24007a4ad9955ca4c0`. All Day 24 builders match that
commit, no unexpected dirty path entered the replay, and the unrelated user
`LICENSE` modification remained excluded.

## Interpretation limits and next gate

These intervals condition on reused source-development recordings. They do
not include training-seed, target-domain, new-machine, dataset or unknown
parent-session variability. Recording independence cannot be proven, and no
multiplicity adjustment was applied. Day 24 therefore cannot select the main
model or authorize target/final evaluation.

The next gate is a separately prospective robustness contribution designed
around the frozen B5 control. The Day 24 errors cannot be used for silent
post-hoc tuning.
