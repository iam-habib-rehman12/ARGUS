# Baseline uncertainty protocol

## Purpose

Point estimates alone cannot show whether a small observed difference between
two anomaly scorers is stable under plausible changes in the evaluated
recordings. Day 17 therefore audits uncertainty across the already frozen B0,
B1 and B2 development scores. It does not train, tune or select a new model.

The question is:

> Do any frozen baseline anomaly scores show a stable paired ROC-AUC advantage
> over the handcrafted One-Class SVM on both permitted development roles?

## Frozen inputs and estimands

The configuration hash-pins the Day 12 OCSVM, Day 15 energy and six-feature,
and Day 16 Mahalanobis score files plus their published metric tables. Only
`model_selection_source` and `threshold_calibration_source` are allowed.

The prospectively declared estimands are:

1. pooled recording-level ROC-AUC (primary);
2. McClish-standardised partial AUC at maximum FPR 0.1;
3. macro section ROC-AUC, the unweighted mean of sections 00, 01 and 02.

All methods must contain exactly the same 240 recording identities and labels,
with 20 recordings in every role × section × class stratum. Scores remain at
recording level; five windows from one recording are never treated as five
independent observations.

## Paired stratified bootstrap

For each of 5,000 replicates, a fixed NumPy random generator samples recording
indices with replacement inside each role × section × label stratum. The same
sampled indices are applied to every method. This pairing estimates differences
without adding avoidable variation from different resamples. The random seed is
`17082026`.

For each method and role, the run stores the point estimate and the 2.5th and
97.5th percentiles of the bootstrap distribution. Quantiles use NumPy's linear
method. Paired candidate-minus-OCSVM differences use the same replicates and
interval convention.

An interval wholly above zero is described as `higher`; one wholly below zero
as `lower`; otherwise it is `inconclusive`. A stable primary advantage requires
a positive ROC-AUC difference interval in both roles. This rule is descriptive,
not a new hyperparameter-selection permission.

## Claim boundary

These are reused source-domain development recordings, not an independent
test. The intervals describe resampling uncertainty conditional on this
development sample; they do not capture dataset, machine, domain or training
seed variability. Comparisons are exploratory and receive no multiplicity
adjustment, so they cannot support a publication-quality superiority claim.
Physical machine/session parent lineage is unknown, so independence between
recordings cannot be proven; unobserved dependence could make these intervals
too narrow.

Normal-validation, target-adaptation, final-test, raw audio and feature caches
remain inaccessible. Results may justify retaining several baselines, but may
not be used to alter their features, covariance, contamination, preprocessing
or thresholds after inspection.
