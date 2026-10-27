# ADR-009: Score-Standardisation Fit Role

- **Status:** Proposed — pending supervisor sign-off (Decision D2 / ARGUS-011)
- **Date:** 2026-10-27
- **Supersedes:** the mislabelled "ADR-001 standardisation" references in the Day 39/Day 40 reports
- **Related:** `docs/project_specification.md` §14; `src/argus/evaluation/score_standardization.py`; `docs/roadmap_2026_10_to_2027_03/research_decisions_required.md` (D2)

---

## Context

Two documents disagree about which normal recordings may fit per-section score-standardisation parameters:

- **PSD §14** states that *normal calibration* data are permitted for score normalisation and threshold fitting.
- **`score_standardization.py`** originally hard-coded `model_train_source_normal` and rejected `threshold_calibration_source`.

The Day 39 ablation showed that fitting on the 60 calibration normals (20 per section) inflates out-of-sample FPR from `0.0944` (`none`) to `0.1222` (`zscore`) and `0.1111` (`iqr`) on clean data. Every 95% paired bootstrap interval crossed zero. Fitting on the 900 train normals per section is statistically more stable, but it uses data that were also used to train the encoder; that is not leakage for a *post-hoc affine rescaling* of held-out scores, but it must be declared.

The code now permits both roles (`PERMITTED_STANDARDIZER_FIT_ROLES`), while `FORBIDDEN_FIT_ROLES` still lists `threshold_calibration_source`. That contradiction must be resolved.

---

## Decision

**Option A is the default for all primary experiments:**

1. Fit per-section location/scale `(μ_s, σ_s)` or `(median_s, IQR_s)` on **normal recordings from `model_train_source_normal`**.
2. Fit the scalar decision threshold `τ` on **normal recordings from `threshold_calibration_source`** after standardisation.
3. Report the calibration-set metrics as **diagnostic**, not as out-of-sample generalisation.

**Option B remains permitted only as a labelled diagnostic:**

- Fit the standardiser on `threshold_calibration_source` normals (20/section) and report it explicitly as `fit_role=threshold_calibration_source, in_sample_calibration=true`.
- It may not be used to select the default pipeline.

No other role may fit standardisation parameters. The four protected roles remain prohibited.

---

## Consequences

- `score_standardization.py` must expose a single, non-contradictory permission set. `threshold_calibration_source` is permitted only under an explicit diagnostic flag.
- Every reported standardisation result must record `fit_role`, `sample_count`, `standardizer_sha256`, and whether the evaluation role was used for fitting.
- Day 39 and Day 40 tables must be relabelled: the calibration-fit rows are in-sample diagnostics.
- The default `mean + none` rule is retained until a candidate beats it with a paired 95% CI excluding zero and calibration FPR ≤ 0.10.

---

## Alternatives considered

1. **Option B as default (PSD-literal).** Rejected: n=20/section makes the scale estimate unstable and inflates FPR.
2. **No standardisation.** Retained as the current default; the ablation will decide whether any standardisation earns adoption.
3. **Fit on `normal_validation_source`.** Rejected: it is a protected holdout reserved for a single Gate 4 check.

---

## Implementation notes

- Add `fit_role` and `in_sample_calibration` columns to the standardisation receipts.
- Keep the strict rejection of anomalous records and protected roles.
- Do not change the frozen Day 37 scores.
- The B5 ablation (`results/experiments/b5_window_export_v1`) must report both fit roles side by side under this ADR.

---

## Approval

| Role | Name | Signature | Date |
|---|---|---|---|
| Student A (ML/statistics) | | | |
| Student B (data/governance) | | | |
| Student C (edge/systems) | | | |
| Supervisor | | | |
