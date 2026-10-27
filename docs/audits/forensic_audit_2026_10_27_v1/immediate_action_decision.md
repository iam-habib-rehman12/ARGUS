# Immediate Action Decision — Argus / PumpGuard Edge

- **Audit ID:** `forensic-audit-2026-10-27-v1`
- **Decision date:** 2026-10-27
- **Decision owner:** Student A (ML & Statistical Evaluation Lead), with Student B (data/governance) and Student C (edge/systems)
- **Status:** Recommended; not executed during this audit.

---

## 1. The decision in one sentence

**Repair the B5 K=5 window-score export and re-run the pre-registered 3×5×2 temporal-aggregation / standardisation ablation on B5 across 3 seeds × 2 arms × 5 conditions, from a clean committed tree, with the decision rule frozen before looking at results.**

---

## 2. Why this action, and not another

The project's evaluation pipeline is the root dependency for every remaining scientific claim. Day 40 claimed to resolve the window-score blockers but exported **zero B5 rows**. B5 is the primary model; B1/B3/B4 are auxiliary. As a result:

- The temporal-aggregation conclusion (H5) is untested on the model that will be deployed.
- The Section 02 inversion cannot be diagnosed at window level for B5.
- Model P, the noise ladder, quantisation, and the final test would all inherit an unfrozen scoring rule.
- The Day 40 report contains a false "resolved" claim, so the record must be corrected before it is cited.

This action also forces three governance repairs that are prerequisites for everything else:

1. a clean, committed tree so the run is replayable;
2. a pre-registered decision rule so the 336-cell / 30-cell search does not inflate optimism;
3. a per-role Section 02 diagnostic instead of the current pooled one.

### Candidate scoring (1 = poor, 5 = excellent)

| Criterion | A. B5 scoring ablation | B. B4 pretrained rerun | C. Model P training | D. Noise ladder | E. Real INT8 parity | F. Docs/protocol freeze only |
|---|---:|---:|---:|---:|---:|---:|
| 1. Research-validity impact | 5 | 3 | 5 | 4 | 3 | 4 |
| 2. Critical-path importance | 5 | 3 | 5 | 4 | 3 | 5 |
| 3. Expected information gain | 4 | 3 | 4 | 3 | 3 | 3 |
| 4. Reproducibility / thesis value | 5 | 4 | 4 | 4 | 4 | 5 |
| 5. Dependency resolution | 5 | 2 | 5 | 3 | 2 | 5 |
| 6. Cost / engineering effort (inverse) | 4 | 3 | 2 | 3 | 3 | 5 |
| 7. Risk of wasted work if delayed | 5 | 4 | 5 | 4 | 3 | 4 |
| **Total** | **33** | **22** | **30** | **25** | **21** | **31** |

**Interpretation**

- **A (33)** wins because it is the cheapest action that unblocks the most downstream work and corrects a false claim.
- **F (31)** is a prerequisite, not an alternative. It is folded into A (commit, pre-register, ADR, correct the record).
- **C (30)** is the core proposed contribution, but it is blocked by A: running Model P before the scoring rule is frozen would produce another ambiguous result.
- **B (22)** is a secondary baseline. It can be corrected cheaply in reporting, but a real pretrained run requires external weights and supervisor sign-off (D3). It should not displace A.
- **D (25)** is important but confounded until the clean-reference covariance protocol is fixed; it should follow A.
- **E (21)** is downstream of a frozen model and cannot be interpreted before A/C.

### Uncertainty in the scores

- The information gain of A is uncertain: Day 39 suggests the standardisation/aggregation effects may be within noise. Even a null result is valuable because it freezes the simplest pipeline and prevents further tuning.
- The effort score assumes the six B5 trainings can be re-run on the cached 13,500 windows. If checkpoints cannot be reproduced deterministically, effort rises.
- B's score would rise if a pretrained checkpoint can be obtained and converted quickly. That is not assumed here.

---

## 3. Precise objective

Produce, for B5 only, a complete and auditable window-level score table and a pre-registered scoring ablation that answers:

> For the compact CNN B5, does any combination of per-section score standardisation and K=5 temporal aggregation beat the current `mean + none` rule on the permitted development data, with uncertainty that excludes zero and without inflating the out-of-sample false-positive rate above 0.10?

---

## 4. Scope and permitted data roles

| Role | Permission |
|---|---|
| `model_train_source_normal` | Fit B5 encoder, spectral standardiser, Ledoit-Wolf references, and (Option A) score standardiser |
| `model_selection_source` | Ranking diagnostic only; not for threshold fitting |
| `threshold_calibration_source` | Threshold fitting on **normal** recordings only; diagnostic reporting |
| `normal_validation_source` | **Prohibited** (Gate 4 only) |
| `reserved_target_adaptation_normal` | **Prohibited** (Gate 4/6 only) |
| `final_source_test` | **Prohibited** (Gate 6 only) |
| `final_target_test` | **Prohibited** (Gate 6 only) |

No protected audio is to be decoded, cached, scored, or inspected.

---

## 5. Files and modules involved

**Modify (minimal, export-only):**

- `src/argus/models/due_demand_b5.py` — persist `window_0_score`…`window_4_score` and the recording `score` at the points where window scores are currently collapsed (lines ~811, ~820, ~956, ~964). Do not change the RNG, training loop, loss, or existing `development_scores.csv` schema.
- `src/argus/models/pretrained_b4_development.py` — fix `_build_baseline_summary_row` to filter by `method_id` as well as `split_role`; relabel B4 rows as `B4-RandomFrozen`.
- `src/argus/evaluation/temporal_aggregation.py` — remove the duplicate `none`/fit-role cells from the emitted grid; add a per-role Section 02 grouping.
- `src/argus/evaluation/score_standardization.py` — reconcile `FORBIDDEN_FIT_ROLES` with `PERMITTED_STANDARDIZER_FIT_ROLES` under a new ADR.
- `configs/experiments/day40_pretrained_b4_and_window_ablation_v1.toml` — either freeze the 3×5×2 grid or add a dated amendment explaining the 7×3×2 expansion. Prefer the pre-registered grid.

**Add:**

- `scripts/run_b5_window_ablation.py` — one deterministic entry point.
- `tests/models/test_b5_window_export.py` — parity, ordering, role rejection.
- `tests/evaluation/test_b5_scoring_grid.py` — grid accounting, no duplicate `none` cells, bootstrap determinism.
- `configs/experiments/b5_window_ablation_v1.toml` — seeds, conditions, aggregation list, standardisation list, fit roles, decision rule, bootstrap seed.
- `docs/decisions/ADR-009-score-standardisation-fit-role.md` — the pending D2 decision, with the approved fit role and the in-sample caveat.
- `results/experiments/b5_window_ablation_v1/` — metrics, summary, provenance, report.

**Do not modify:**

- `data/splits/*`, `data/manifests/*`, the Day 21 cache, the Day 37 frozen scores, or any protected-role artifact.
- The Day 40 result artifacts. Correct them in a new report; do not overwrite them.

---

## 6. Dependencies and prerequisites

1. **Commit the current work.** The Day 40 code must be committed before any new run. Do not record an anchor commit that predates the code.
2. **ADR-009 signed** for the standardisation fit role (D2). Without it, the calibration-fit arm is not authorised.
3. **Deterministic B5 training.** The Day 23/Day 37 seeds and cache must reproduce the frozen `development_scores.csv` within `1e-12`. If they do not, stop and fix determinism before scoring.
4. **Window ordering.** Reuse the CV-01 fix; `window_index` must be `0..4` in order for every recording.
5. **Hash-pinned inputs.** Cache, lineage, and frozen score hashes must match the Day 40 config.

---

## 7. Ordered execution steps

1. **Freeze the record (0.5 day).** Confirm the Day 40 code is committed at `bb6e8d7` (or a later clean commit) and re-anchor the report; do not cite `a473eca`. Write a one-page correction note: B4 is random-init, the comparison table is being regenerated, and BLK-001/002 remain open for B5.
2. **Sign ADR-009 (0.5 day).** Choose the fit role:
   - Option A: `model_train_source_normal` (n≈900/section), threshold still on `threshold_calibration_source` normals.
   - Option B: `threshold_calibration_source` (n=20/section), as PSD §14 permits.
   Record that Option B produces in-sample calibration metrics and high FPR variance.
3. **Add the B5 export (1 day).** Write `window_0_score`…`window_4_score` plus `score` for every seed/arm/condition/recording. Keep `score = mean(windows)`.
4. **Verify parity (0.5 day).** For every seed/arm/condition, `max |mean(windows) - frozen score| ≤ 1e-12`. Emit a receipt.
5. **Verify role isolation (0.5 day).** Assert that the exports contain only the three permitted roles; run `scripts/check_repository.py` and the leakage guard.
6. **Run the pre-registered grid (1–2 days).** Exactly 3 standardisation × 5 aggregation × 2 fit roles per method per condition. No post-hoc additions.
7. **Compute uncertainty (0.5 day).** Paired stratified recording-level bootstrap (5,000 replicates, fixed seed); report per-seed deltas and min/max as well as the 3-seed mean.
8. **Diagnose Section 02 per role (0.5 day).** Separate `model_selection_source` from `threshold_calibration_source`; report window-level vs recording-level AUCs and max/mean ratios.
9. **Apply the pre-registered decision rule (0.5 day).** Change the default only if the best candidate beats `mean + none` with a 95% paired CI excluding zero and calibration FPR ≤ 0.10; otherwise retain `mean + none`. Treat the grid as exploratory if no multiplicity correction is applied.
10. **Write and commit the report (0.5 day).** Include the corrected B4 table, the 336-row reconciliation, and a clear statement of what is and is not resolved.

**Total:** ~6–8 person-days, with a 2-day buffer.

---

## 8. Owner allocation

| Owner | Responsibility |
|---|---|
| **Student A** | Export contract, grid, statistics, decision rule, report |
| **Student B** | Hash/parity receipts, role isolation, independent replay on a second machine, ADR-009 text |
| **Student C** | Correction note, per-role diagnostic tooling, B4 table regeneration, edge feasibility note for B5 |

Student names must be confirmed under ARGUS-011 / Decision D1 before the report is signed.

---

## 9. Tests and acceptance criteria

### Tests

- `test_b5_window_export_preserves_frozen_means` — parity ≤ 1e-12 for all seeds/arms/conditions.
- `test_b5_window_export_rejects_protected_roles`.
- `test_b5_window_export_preserves_window_order`.
- `test_grid_has_no_duplicate_none_cells`.
- `test_grid_cell_count_matches_config` — 3 × 5 × 2 per method per condition.
- `test_bootstrap_is_deterministic` — same seed, same CI.
- `test_section02_diagnostic_separates_roles`.
- `test_b4_comparison_rows_are_distinct` — YAMNet ≠ PANNs.

### Acceptance

1. 7,200 development recording rows (3 seeds × 2 arms × 5 conditions × 240 recordings), each with 5 ordered window scores; plus 16,200 train-normal recording rows (2,700 × 3 seeds × 2 arms), each with 5 ordered window scores.
2. Parity ≤ 1e-12 against the frozen Day 37 `development_scores.csv`.
3. Zero protected-role rows.
4. Exactly 30 cells per method per condition; no duplicate `none` cells.
5. One pre-registered decision, stated before the results table.
6. Per-seed and 3-seed results, with paired 95% CIs.
7. Section 02 reported separately for selection and calibration.
8. Clean tree; report and code committed together; `pytest` passes.
9. B4 table corrected and relabelled; no claim of pretrained weights.

---

## 10. Metrics and statistical analysis

- **Primary:** recording-level ROC-AUC on `model_selection_source`, 3-seed mean and per-seed.
- **Secondary:** pAUC@0.10, recall, precision, F1, FPR at the frozen threshold, per section and overall.
- **Uncertainty:** paired stratified recording-level bootstrap, 5,000 replicates, fixed seed; report CI for ΔROC-AUC and ΔpAUC.
- **Multiplicity:** either Holm-correct the 30 cells or declare the grid exploratory and retain the simplest rule.
- **Decision rule (pre-registered):** adopt a non-default rule only if its paired 95% CI excludes zero and its calibration FPR ≤ 0.10; otherwise retain `mean + none`.
- **Seed reporting:** per-seed deltas and min/max, not only the mean.

---

## 11. Expected artifacts

```
results/experiments/b5_window_ablation_v1/
  config.toml
  development_window_scores.csv
  train_normal_window_scores.csv
  parity_receipt.json
  leakage_receipt.json
  metrics_by_seed.csv
  summary.csv
  window_ablation_bootstrap.csv
  section02_by_role.json
  experiment_report.md
  provenance.json
```

Plus:

- `docs/decisions/ADR-009-score-standardisation-fit-role.md`
- `docs/audits/forensic_audit_2026_10_27_v1/day40_correction_note.md`
- a regenerated `frozen_baseline_comparison.csv` with distinct B4 rows.

---

## 12. Time estimate and likely failure modes

**Estimate:** 6–8 person-days, plus a 2-day buffer.

| Failure mode | Mitigation |
|---|---|
| B5 training is not bit-reproducible from the frozen seeds | Stop; fix determinism; do not synthesize window scores |
| Window ordering is scrambled (CV-01 repeat) | Assert `window_index == 0..4` per recording; reuse the existing bijection test |
| Export changes the frozen `development_scores.csv` | Keep `score = mean(windows)` and write to a new file; never overwrite the frozen CSV |
| Calibration-fit arm is unauthorised | Wait for ADR-009; run only the train-fit arm in the meantime |
| The grid is inconclusive | Retain `mean + none`; report the null result; do not add new aggregators |
| CPU time exceeds the estimate | Run one seed first, verify, then scale; do not reduce the grid silently |
| Selection multiplicity | Pre-register the decision rule; declare exploratory cells |

---

## 13. Reduced fallback

If the full rerun cannot be completed:

1. Export B5 window scores for **one seed per arm** on the clean condition only.
2. Verify parity against the frozen CSV.
3. Report the per-role Section 02 diagnostic for that seed.
4. Retain `mean + none` as the frozen default.
5. Mark H5 as `NOT_YET_TESTED` for the full 3-seed × 5-condition grid.

**Do not** fabricate window scores from recording-level means, infer missing windows, or claim the blocker is resolved.

---

## 14. Stop/go criteria

**Go to Model P only when all of the following hold:**

- [ ] B5 window export and parity receipt are committed.
- [ ] The pre-registered 3×5×2 grid is complete for 3 seeds × 2 arms × 5 conditions.
- [ ] One scoring rule is frozen in an ADR.
- [ ] The Day 40 correction note is committed.
- [ ] The leakage receipt shows zero protected-role access.
- [ ] `pytest` and `scripts/check_repository.py` pass from a clean tree.

**Stop immediately if:**

- any protected role appears in an export;
- the frozen Day 37 scores cannot be reproduced;
- the export requires changing the training RNG or the cache;
- the team is tempted to select a rule on calibration metrics without declaring it in-sample.

**Next decision after review:** whether to train Model P with the frozen scoring rule, or to run the clean-reference noise ladder first. That decision should be made from the B5 ablation result, not from the calendar.

---

## 15. What must wait

Do **not** start the following until the stop/go criteria are met:

1. Model P 3-seed training.
2. PSD §19 noise-ladder execution.
3. Real-audio INT8 parity.
4. Physical Raspberry Pi procurement or benchmarking.
5. FastAPI / SQLite / dashboard implementation.
6. Any final-test access.
7. Any new architecture or hyperparameter search on `model_selection_source`.

The order is deliberate: evaluation validity first, then the proposed model, then robustness and compression, then hardware and integration.
