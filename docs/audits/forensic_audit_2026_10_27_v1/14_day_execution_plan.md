# 14-Day Execution Plan — 2026-10-27 to 2026-11-09

- **Audit ID:** `forensic-audit-2026-10-27-v1`
- **Immediate action:** B5 K=5 window-score export + pre-registered 3×5×2 scoring ablation.
- **Owners:** Student A (ML/statistics), Student B (data/DSP/governance), Student C (edge/systems).
- **Rule:** No protected role access. No final test. No new architecture search. No hardware purchase. No dashboard work.

---

## 1. Schedule overview

| Day | Date | Task ID | Owner | Deliverable | Gate |
|---|---|---|---|---|---|
| 1 | Tue 27 Oct | T01 | A + All | Day 40 correction note; re-anchor to bb6e8d7 | — |
| 1 | Tue 27 Oct | T02 | B | ADR-009 draft (standardisation fit role) | — |
| 2 | Wed 28 Oct | T03 | A | B5 window-export patch + unit tests | — |
| 2–3 | Wed–Thu 28–29 Oct | T04 | A + B | Re-run 3 seeds × 2 arms × 5 conditions; export windows | — |
| 4 | Fri 30 Oct | T05 | B | Parity + leakage + hash receipts | **Gate 1** |
| 4 | Fri 30 Oct | T06 | C | Regenerate B4 comparison table; relabel B4-RandomFrozen | — |
| 5–6 | Sat–Sun 31 Oct–1 Nov | T07 | A | Run pre-registered 3×5×2 grid; bootstrap | — |
| 7 | Mon 2 Nov | T08 | A + C | Per-role Section 02 diagnostic; plots | — |
| 7 | Mon 2 Nov | T09 | All | Scoring decision review | **Gate 2** |
| 8 | Tue 3 Nov | T10 | A + B | Commit report, provenance, ADR-009 final | — |
| 9 | Wed 4 Nov | T11 | C | B4 pretrained checkpoint feasibility note (no download without sign-off) | — |
| 10 | Thu 5 Nov | T12 | B | Noise-ladder clean-reference covariance design (no run) | — |
| 11 | Fri 6 Nov | T13 | A | Model P driver design review (no training) | — |
| 12 | Sat 7 Nov | T14 | C | B5 edge-profile refresh on real embeddings (static only) | — |
| 13 | Sun 8 Nov | **Buffer** | All | Catch-up, exam contingency, supervisor pre-read | — |
| 14 | Mon 9 Nov | T15 | All | Supervisor review; decide next work package | **Gate 3** |

---

## 2. Task detail

### T01 — Freeze and correct the Day 40 record

- **Owner:** Student A (lead), all review.
- **Objective:** Confirm the Day 40 code is committed at `bb6e8d7` (or later), re-anchor the report to that commit, and publish a correction note that states: B4 is random-init; the B4 comparison table duplicated PANNs rows; BLK-001/BLK-002 remain open for B5; the ablation excluded B5; the 336-row accounting.
- **Dependencies:** None.
- **Files:** `docs/audits/forensic_audit_2026_10_27_v1/day40_correction_note.md`; the Day 40 source files at `bb6e8d7`.
- **Deliverable:** One-page correction note; a report anchored to a commit that contains the producing code.
- **Acceptance:** `git status` clean; correction note lists every affected artifact by path and hash.
- **Effort:** 0.5 day.
- **Risk:** Re-writing history instead of adding a correction. Do not amend published results; add a note.
- **Review gate:** Instructor/supervisor sign-off on the correction wording.

### T02 — ADR-009: standardisation fit role

- **Owner:** Student B.
- **Objective:** Resolve the PSD §14 vs `score_standardization.py` conflict. Choose Option A (`model_train_source_normal`) or Option B (`threshold_calibration_source`), state the in-sample caveat for Option B, and reconcile `FORBIDDEN_FIT_ROLES`.
- **Dependencies:** T01.
- **Files:** `docs/decisions/ADR-009-score-standardisation-fit-role.md`; `src/argus/evaluation/score_standardization.py`.
- **Deliverable:** Signed ADR; code constants consistent with it.
- **Acceptance:** No constant both permits and forbids the same role; tests updated.
- **Effort:** 0.5 day.
- **Risk:** Choosing a role because it gives a better number. The choice must be methodological, not result-driven.
- **Review gate:** Supervisor sign-off (D2).

### T03 — B5 window-export patch

- **Owner:** Student A.
- **Objective:** Persist `window_0_score`…`window_4_score` and the recording `score` for B5 at the four collapse points. Do not change training, RNG, loss, or the frozen CSV.
- **Dependencies:** T01.
- **Files:** `src/argus/models/due_demand_b5.py`; `tests/models/test_b5_window_export.py`.
- **Deliverable:** Export path and tests.
- **Acceptance:** Tests cover ordering, mean preservation, and protected-role rejection.
- **Effort:** 1 day.
- **Risk:** Accidentally altering the RNG state or the frozen scores.
- **Review gate:** Code review by B.

### T04 — Re-run B5 and export window scores

- **Owner:** Student A + B.
- **Objective:** Run 3 seeds × 2 arms × 5 conditions; export 5 window scores per recording.
- **Dependencies:** T03.
- **Files:** `scripts/run_b5_window_ablation.py`; `results/experiments/b5_window_ablation_v1/`.
- **Deliverable:** `development_window_scores.csv` (7,200 rows) and `train_normal_window_scores.csv` (16,200 rows).
- **Acceptance:** Every recording has windows 0–4 in order; no protected roles; run completes.
- **Effort:** 1.5 days.
- **Risk:** CPU time; non-determinism; window order.
- **Review gate:** B signs the run log.

### T05 — Parity and leakage receipts

- **Owner:** Student B.
- **Objective:** Prove `mean(windows) == frozen score` within 1e-12 for every seed/arm/condition; prove role isolation.
- **Dependencies:** T04.
- **Files:** `parity_receipt.json`; `leakage_receipt.json`.
- **Deliverable:** Two signed receipts.
- **Acceptance:** Max abs diff ≤ 1e-12; zero protected rows; `scripts/check_repository.py` passes.
- **Effort:** 0.5 day.
- **Risk:** A parity failure that is "fixed" by loosening the tolerance. Do not loosen it.
- **Review gate:** **Gate 1** — no grid run until this passes.

### T06 — Regenerate the B4 comparison table

- **Owner:** Student C.
- **Objective:** Fix the `method_id` join, relabel B4-RandomFrozen, and regenerate `frozen_baseline_comparison.csv` and the markdown table from `b4_section_metrics.csv`.
- **Dependencies:** T01.
- **Files:** `src/argus/models/pretrained_b4_development.py`; a new correction report.
- **Deliverable:** Distinct B4 rows; a table that matches `b4_section_metrics.csv`.
- **Acceptance:** YAMNet selection 0.4486 and PANNs 0.5600 appear separately; no "pretrained" label.
- **Effort:** 0.5 day.
- **Risk:** Re-running B4 instead of fixing the join. Do not re-run; fix the report.

### T07 — Pre-registered 3×5×2 grid

- **Owner:** Student A.
- **Objective:** Run exactly 3 standardisation × 5 aggregation × 2 fit roles per condition; 5,000-replicate paired bootstrap.
- **Dependencies:** T05.
- **Files:** `configs/experiments/b5_window_ablation_v1.toml`; `results/experiments/b5_window_ablation_v1/`.
- **Deliverable:** `metrics_by_seed.csv`, `summary.csv`, `window_ablation_bootstrap.csv`.
- **Acceptance:** 30 cells per condition; no duplicate `none` cells; CIs deterministic; per-seed table.
- **Effort:** 1 day.
- **Risk:** Post-hoc adding aggregators; selecting on calibration; ignoring multiplicity.
- **Review gate:** A + B review the decision rule before reading the results table.

### T08 — Per-role Section 02 diagnostic

- **Owner:** Student A + C.
- **Objective:** Separate selection and calibration; compute window-level vs recording-level AUCs and max/mean ratios per role.
- **Dependencies:** T04.
- **Files:** `section02_by_role.json`; plots.
- **Deliverable:** A diagnostic that can distinguish transient, composition, and distribution explanations.
- **Acceptance:** Role is a grouping key; no pooled AUC is used to explain the inversion.
- **Effort:** 0.5 day.
- **Risk:** Repeating the pooled diagnostic. Do not.

### T09 — Scoring decision review

- **Owner:** All.
- **Objective:** Apply the pre-registered rule: adopt a non-default rule only if the paired 95% CI excludes zero and calibration FPR ≤ 0.10; otherwise retain `mean + none`.
- **Dependencies:** T07, T08.
- **Deliverable:** A one-line decision plus the evidence table.
- **Acceptance:** The decision references the pre-registered rule, not a post-hoc preference.
- **Effort:** 0.5 day.
- **Review gate:** **Gate 2**.

### T10 — Commit the report

- **Owner:** Student A + B.
- **Objective:** Commit code, config, results, provenance, and ADR-009 together from a clean tree.
- **Dependencies:** T09.
- **Deliverable:** A replayable commit and a report with hashes.
- **Acceptance:** `git status` clean; `pytest` passes (≥337); `scripts/check_repository.py` passes.
- **Effort:** 0.5 day.
- **Risk:** Anchoring the report to an older commit. Do not.

### T11 — B4 pretrained feasibility note

- **Owner:** Student C.
- **Objective:** Determine whether YAMNet or PANNs CNN14 weights can be obtained, licensed, converted, and SHA-256 pinned within the budget. Do not download without supervisor sign-off.
- **Dependencies:** T01.
- **Deliverable:** A one-page feasibility note with size, licence, conversion path, and effort.
- **Acceptance:** No weights committed; no claims of pretrained evaluation.
- **Effort:** 0.5 day.
- **Risk:** Scope creep. Time-box to half a day.

### T12 — Noise-ladder design (no run)

- **Owner:** Student B.
- **Objective:** Design the clean-reference covariance protocol and the paired CI for H1/H4. Do not execute.
- **Dependencies:** T09.
- **Deliverable:** A protocol document with arms, SNRs, covariance fit role, seeds, and decision rule.
- **Acceptance:** The confound is removed by design: both arms fit covariance on clean normals.
- **Effort:** 0.5 day.
- **Risk:** Repeating the Day 37 confound.

### T13 — Model P driver design (no training)

- **Owner:** Student A.
- **Objective:** Specify the 4-arm Model P ablation and its integration with the frozen scoring rule. Code review only.
- **Dependencies:** T09.
- **Deliverable:** A design note and a skeleton script.
- **Acceptance:** No training run; dependencies and acceptance criteria stated.
- **Effort:** 0.5 day.
- **Risk:** Starting training before the scoring rule is frozen. Do not.

### T14 — Static edge refresh

- **Owner:** Student C.
- **Objective:** Re-profile the actual B5 parameter count from the instantiated model and update the edge table. No hardware.
- **Dependencies:** T04.
- **Deliverable:** A single parameter count and a refreshed static profile.
- **Acceptance:** 45,131 / 38,395 / 34,019 discrepancy resolved to one number.
- **Effort:** 0.5 day.
- **Risk:** Confusing static profile with a device measurement.

### T15 — Supervisor review and next decision

- **Owner:** All.
- **Objective:** Present the corrected record, the scoring decision, and the next-work-package options.
- **Dependencies:** T10, T11, T12, T13, T14.
- **Deliverable:** A supervisor brief and a signed decision.
- **Acceptance:** One of: (a) start Model P, (b) run the noise ladder, (c) stop and fix a blocking defect.
- **Effort:** 0.5 day.
- **Review gate:** **Gate 3**.

---

## 3. Dependency graph

```
T01 (correction + commit)
 ├── T02 (ADR-009)
 │    └── T03 (B5 export) ── T04 (rerun) ── T05 (parity/leakage) ── T07 (grid) ── T09 (decision) ── T10 (commit)
 │                                 └── T08 (Section02) ─────────────┘
 ├── T06 (B4 table fix)
 └── T11 (B4 feasibility)

T09 ── T12 (noise-ladder design)
T09 ── T13 (Model P design)
T04 ── T14 (static edge refresh)

T10 + T11 + T12 + T13 + T14 ── T15 (supervisor gate)
```

---

## 4. Effort and buffer

| Owner | Days |
|---|---:|
| Student A | 5.0 |
| Student B | 3.5 |
| Student C | 3.0 |
| Shared review/gates | 1.5 |
| **Total** | **13.0** |
| Buffer | 1 day (Day 13) |

The plan assumes the six B5 trainings can be re-run on the cached 13,500 windows. If they cannot, T04 expands and T07/T08 compress; do not silently reduce the grid.

---

## 5. What is deliberately not scheduled

- Model P training.
- PSD §19 noise-ladder execution.
- Real-audio INT8 parity.
- Physical Raspberry Pi purchase or benchmark.
- FastAPI / SQLite / dashboard.
- Final-test access.
- Any new architecture or hyperparameter search.

These are deferred until the scoring rule is frozen and the Day 40 record is corrected.

---

## 6. Gate definitions

| Gate | Date | Pass condition | Fail action |
|---|---|---|---|
| **Gate 1** | 30 Oct | Parity ≤ 1e-12; zero protected rows; clean tree | Stop; fix export; do not run the grid |
| **Gate 2** | 2 Nov | One pre-registered scoring decision with CI and FPR evidence | Retain `mean + none`; mark H5 untested |
| **Gate 3** | 9 Nov | Supervisor sign-off on correction + next work package | Do not start Model P or hardware |

---

## 7. Weekly review questions

1. Did any protected role appear in an export or a report? If yes, stop.
2. Does the report cite a commit that contains the producing code? If no, fix.
3. Is every number traceable to a hashed artifact? If no, remove it.
4. Is the decision rule the one written before the results? If no, declare the analysis exploratory.
5. Are we about to start a task that depends on an unfrozen scoring rule? If yes, wait.
