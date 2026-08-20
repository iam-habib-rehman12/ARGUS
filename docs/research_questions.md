# Argus research questions and claim boundaries

This file indexes the research commitments frozen in charter v1.0. The charter
PDF remains authoritative.

## Central research question

Can noise augmentation, normal-only domain-generalised representation learning,
and model compression produce an acoustic anomaly detector that retains useful
source-to-target performance while running reliably on a low-cost edge device?

The question is answered only through separate source/target evaluation,
clean-versus-augmented comparisons, several baselines, local false-alarm
measurement, FP32-versus-INT8 comparison, and measured edge resource use. A
dashboard demonstration alone cannot answer it.

## Frozen hypotheses

### H1 — Noise augmentation

Paired comparison of the same compact architecture, splits, and seeds with and
without realistic randomized noise augmentation.

Success requires either at least 3 percentage points in mean target ROC-AUC or
at least 20% relative reduction in source-to-target loss, without reducing
source ROC-AUC by more than 2 points.

### H2 — Domain-balanced representation learning

Compare the complete model with an otherwise identical model without domain
balancing and consistency loss.

Success requires positive paired target ROC-AUC improvement across at least
three seeds with a 95% bootstrap confidence interval of the mean difference
that does not cross zero.

### H3 — Compact learned embeddings

Compare the compact CNN embedding model and statistical distance score against
the strongest reconstruction-error autoencoder and handcrafted OCSVM baseline.

Success requires at least 3 target ROC-AUC points or 2 pAUC points over the
strongest relevant baseline on the primary pump benchmark.

### H4 — Quantisation viability

INT8 quantisation must reduce model size by at least 30%, keep target ROC-AUC
and pAUC degradation within 2 points, and complete inference before the next
analysis window.

### H5 — Threshold transfer

A threshold calibrated from normal training/validation recordings is evaluated
without local anomaly tuning. Target: at most 1 false alarm/hour; minimum MVP:
at most 2/hour; failure: more than 5/hour after legitimate normal calibration.

## Claim boundary

Permitted: "The observed machine sound is unusual; inspection is recommended."

Prohibited without a separate justified labelled experiment: exact fault
diagnosis, remaining useful life, exact failure dates, guaranteed prevention,
or safety certification.
