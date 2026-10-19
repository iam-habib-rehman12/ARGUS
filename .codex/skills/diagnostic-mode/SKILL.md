---
name: diagnostic-mode
description: Procedure for running read-only diagnostic analysis sessions in Argus.
---

# Diagnostic Analysis Session Procedure

## Purpose
Investigate empirical anomalies, model bottlenecks, distribution skews, and calibration collapses strictly within allowed development data, without contaminating the pristine evaluation/test sets or triggering post-hoc gate tuning.

## Invariants & Data Boundary Rules
1. **Permitted Splits Only**:
   - `model_train_source_normal` (training source normals)
   - `model_selection_source` (model selection source recordings)
2. **Strictly Forbidden Roles**:
   - `normal_validation_source` (held out normal validation)
   - `reserved_target_adaptation_normal` (target adaptation)
   - `final_source_test` (final source evaluation)
   - `final_target_test` (final target evaluation)
   - No post-hoc threshold adjustment on `threshold_calibration_source` during a diagnostic session.
3. **Read-Only Operation**:
   - Diagnostic analysis must not write to training caches, alter frozen checkpoints, or overwrite existing baseline reports.
   - Diagnostic outputs belong in `results/diagnostics/` or scratch reports.

## Procedure
1. Verify role filtering: confirm all analyzed records originate solely from `model_train_source_normal` or `model_selection_source`.
2. Extract or load scores/embeddings for allowed records.
3. Group by section (e.g., sections 00, 01, 02) and condition label (normal vs anomaly).
4. Compute distribution statistics: minimum, 25th percentile, median, 75th percentile, maximum, mean, standard deviation, interquartile range (IQR).
5. Generate distribution plots or ASCII tables illustrating inter-section variance and score offset.
6. Formulate prospective hypotheses (such as per-section z-score / IQR standardization) for future preregistered experiment gates.
