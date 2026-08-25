# Day 24 B5 uncertainty and failure-audit protocol

## Question and purpose

Day 23 produced small, inconsistent point-estimate differences between B5 and
the frozen B1-B3 baselines. Day 24 asks:

> Are B5-minus-B1/B2/B3 differences stable under paired recording-level
> resampling, and which fixed-threshold errors make B5 unreliable?

This is retrospective analysis of frozen scores. It trains or selects nothing.
A higher interval may justify further study, but it cannot change B5 or prove
final, target-domain, noise-robustness or publication-quality superiority.

## Frozen inputs and alignment

The configuration pins accepted score, metric and report identities for B1
handcrafted OCSVM, B2 shrinkage Mahalanobis, B3 dense feature autoencoder and
B5 compact CNN. Every method must contain the same 240 source-development
recordings, with 20 recordings in each role × section × label stratum and
exactly five parent windows per score. Any identity, role, domain, label,
section, class-balance, metric or hash drift fails before analysis.

The two roles remain `model_selection_source` and
`threshold_calibration_source`. They are reused development evidence, not an
independent test. Normal-validation, target-adaptation and final-test scores
remain inaccessible.

## Paired uncertainty

Day 24 uses 5,000 bootstrap replicates with seed 24082026. Each replicate
samples recordings with replacement inside role × section × label strata and
applies the identical sampled indices to every method. The estimands are
pooled ROC-AUC, McClish-standardised pAUC at maximum FPR 0.1 and macro-section
ROC-AUC. Separate section ROC-AUC differences are also retained.

Intervals are the linear 2.5th and 97.5th percentiles. Every reported
difference is B5 minus one frozen reference. An interval wholly above zero is
`higher`, wholly below zero is `lower`, and otherwise is `inconclusive`. A
stable descriptive advantage against one reference requires the B5-minus-
reference ROC-AUC interval to be higher in both roles. Comparisons are
exploratory and have no multiplicity adjustment.

The bootstrap conditions on the available recordings. It does not measure
training-seed, machine, target-domain, dataset or unknown parent-session
variability. Because physical recording independence cannot be proven, its
intervals may be too narrow.

## Frozen-threshold failure audit

The accepted Day 23 B5 threshold `120.02521644045348` and `score >= threshold`
rule are reused without fitting. Every false positive and false negative is
retained with recording ID, role, section, condition, score, threshold and
signed score margin. B5 score distributions are summarized for every role ×
overall/section × condition cell using counts, mean, population standard
deviation and fixed quantiles.

These labels mean only normal versus anomalous in the benchmark. Day 24 does
not infer physical fault type or causal failure mechanism.

## Exit rule

Day 24 is complete when all input hashes and published metrics reconcile; all
paired and section intervals, 107 expected B5 errors and distribution rows are
retained; the conclusion remains unchanged if negative or inconclusive; and an
unchanged committed-builder replay, complete tests and repository policy pass.
