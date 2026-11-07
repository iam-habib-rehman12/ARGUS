# ADR-009: Score-Standardisation Fit Role

- **Status:** Approved
- **Date:** 2026-10-27
- **Approval date:** 2026-11-06
- **Decision:** Option A — training-normal records exclusively for standardiser fitting
- **Supersedes:** the mislabelled "ADR-001 standardisation" references in the Day 39/Day 40 reports and the former diagnostic calibration-fit exception
- **Related:** `docs/project_specification.md` §14; `src/argus/evaluation/score_standardization.py`; `docs/roadmap_2026_10_to_2027_03/research_decisions_required.md` (D2)

---

## Context

PSD §14 historically permitted normal calibration recordings for score normalisation and threshold fitting, whereas the original standardiser implementation fitted only training-normal scores. A subsequent implementation permitted both roles while still listing `threshold_calibration_source` as forbidden. This contradictory permission set is resolved by the approved decision below.

The recorded Day 39 development ablation retained `mean + none` because the evaluated standardisation changes were inconclusive and increased selection false-positive rates. In its clean control-arm comparison, selection FPR was `0.0944` for `none`, `0.1222` for calibration-fit `zscore`, and `0.1111` for calibration-fit `iqr`. The reported paired 95% ROC-AUC difference intervals crossed zero: `[-0.0082, +0.0240]` for `zscore` and `[-0.0072, +0.0210]` for `iqr`.

These are historical development findings, not final-test estimates or proof of statistical equivalence. Positive affine rescaling preserves within-section ranks; this does not establish the cause of a section's ranking failure.

---

## Decision

**Approved decision: Option A.**

1. Fit any per-section score-standardisation location/scale parameters exclusively on **normal recordings from `model_train_source_normal`**. The public permission contract is:
   ```python
   PERMITTED_STANDARDIZER_FIT_ROLES = ("model_train_source_normal",)
   ```
2. Keep **`threshold_calibration_source` exclusively in `FORBIDDEN_FIT_ROLES` for standardiser fitting**, including when explicitly supplied as `fit_role`. No diagnostic flag may bypass this restriction.
3. Fit the scalar decision threshold exclusively on **normal recordings from `threshold_calibration_source`**, using the frozen scoring rule. Threshold fitting and score-standardiser fitting are distinct operations.
4. Retain **`mean + none`** as the approved scoring rule for downstream experiments: arithmetic mean of the five window scores, with no score standardisation.
5. Report calibration metrics as threshold-fit diagnostics, not out-of-sample generalisation estimates. `model_selection_source` may compare candidates but may not fit standardisation parameters or thresholds.
6. Never read or process `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, or `final_target_test` during development.

**Option B is not permitted for new execution**, including labelled diagnostics. Previously generated calibration-fit results remain historical evidence; their existence does not authorise further calibration-fit processing.

---

## Ratified scoring outcome and evidence

- `results/experiments/day39_temporal_aggregation_v1/experiment_report.md`, §§1–4: partially blocked aggregation inputs and inconclusive standardisation; explicitly retains the unstandardised mean baseline.
- `results/experiments/b5_scoring_ablation_v1/experiment_report.md`, Decision: the later B5 window-score ablation records 6,000 metric rows and 25 distinct scoring cells per group, and also selects `mean:none`.
- `results/experiments/b5_scoring_ablation_v1/decision.json`: `selected_rule = "mean:none"`, `passing_candidates = []`. Its recorded criterion requires a higher three-seed mean ROC-AUC, paired 95% CI lower bounds above zero for at least two of three seeds, and selection FPR ≤ 0.10 for every seed.

The later B5 outcome is supporting evidence, not a claim that all 6,000 metric rows were executed in the original Day 39 experiment. Its ranked-candidate bootstrap intervals are conditional on selection and not multiplicity-corrected. Retention of the simplest scoring rule does not certify baseline performance, all-arm FPR compliance, noise robustness, or unseen-domain generalisation.

---

## Consequences

- Permitted and forbidden standardiser-fit roles must be disjoint; only training-normal records may fit `zscore` or `iqr` moments.
- Reusing training-normal scores for post-hoc scaling must be declared. It does not turn training diagnostics into held-out evidence.
- Any future approved standardisation result must record its fit role, sample counts and standardiser hash; none may fit on the evaluation or calibration role.
- Historical calibration-fit tables, frozen scores and experiment receipts remain unchanged. They are not reinterpreted as compliant prospective executions.
- Replacing `mean + none` requires a separately approved protocol and new permitted-development evidence; this ADR does not authorise retraining or holdout access.

---

## Alternatives considered

1. **Option B as default or diagnostic (PSD-literal).** Rejected prospectively: calibration recordings are reserved for threshold fitting, not standardiser fitting.
2. **No standardisation.** Retained as the frozen scoring rule; the evaluated candidates did not satisfy the recorded replacement criterion.
3. **Fit on protected normal-validation or final-test data.** Rejected: protected roles cannot influence development fitting or selection.

---

## Implementation notes

- Enforce the singleton tuple and reject anomalous, calibration, selection and protected-role fit inputs.
- Update regression tests so an explicit calibration fit role is rejected rather than accepted.
- Preserve the original Day 37 scores and Day 39/Day 40 experiment receipts.
- The separately authorised B4 comparison CSV correction is a table-only join repair, not a model rerun. Its corrected hash differs from the historical Day 40 receipt; that receipt remains evidence of the original output, not verification of the repaired table.

---

## Approval

Approval is recorded from the Sprint 1 task authorization dated 2026-11-06; no individual names or signatures are inferred.

| Date | Role | Status |
|---|---|---|
| 2026-11-06 | Academic Supervisor & Team Leads | Approved |
