# Critical Findings — Argus / PumpGuard Edge

- **Audit ID:** `forensic-audit-2026-10-27-v1`
- **Date:** 2026-10-27
- **Severity scale:** `P0` invalidates a reported result or a downstream experiment; `P1` materially weakens a claim or blocks the critical path; `P2` integrity/maintenance issue.

---

## A. Confirmed defects

### C-01 — `P0` — B4 is not a pretrained-embedding baseline; it is a random-weight encoder

**Evidence**

- `configs/models/pretrained_b4_v1.toml` declares `pretrained_source` and `license_id` but **no `checkpoint_path` and no `expected_checkpoint_sha256`**.
- `src/argus/models/pretrained_embeddings.py::build_frozen_pretrained_encoder` loads weights only when `spec.checkpoint_path is not None`; otherwise it applies Kaiming/orthogonal init and records `deterministic_frozen_init:seed_22082026`.
- `results/baselines/day40_pretrained_b4_and_window_ablation_v1/report.json` records `"weights_provenance": "deterministic_frozen_init:seed_22082026"` for both encoders.
- `data/pretrained/` does not exist; no `.pt`, `.pth`, `.onnx`, or `.pkl` weights exist outside `.venv`.
- The encoders are reduced topologies: 199,424 params ("YAMNet") and 1,238,432 params ("PANNs CNN14 compact"), far below the published models.

**Consequence**

The report's B4 rows measure random convolutional features, not AudioSet transfer. Hypothesis H2 ("compact B5 approaches pretrained B4 with far fewer MACs") is untested. Any thesis sentence that describes these runs as "pretrained YAMNet / PANNs" is false. The rows must be relabelled `B4-RandomFrozen`; the pretrained arm is `NOT_YET_TESTED` until a checkpoint is pinned.

**Smallest safe correction**

Relabel the existing artifacts in a new report, add `weights_provenance` to every B4 table, and either (a) obtain and SHA-256-pin a real checkpoint, or (b) add a signed ADR that B4-pretrained is out of scope and B4-RandomFrozen is retained as an ablation control.

---

### C-02 — `P0` — B4 comparison table duplicates PANNs rows for YAMNet

**Evidence**

- `src/argus/models/pretrained_b4_development.py::_build_baseline_summary_row` filters `m_rows` by `split_role` only, then builds `by_sec = {section: row ...}`. With both YAMNet and PANNs rows present, PANNs overwrites YAMNet.
- `frozen_baseline_comparison.csv` and `experiment_report.md` report both B4 rows as `0.5600 / 0.5424 / 0.4600 / 0.5525 / 0.6250`.
- `b4_section_metrics.csv` reports YAMNet selection overall `0.4486`, calibration `0.4847`; PANNs selection `0.5600`, calibration `0.5639`.

**Consequence**

The published B4 table is wrong for YAMNet. The real YAMNet result is below chance. The "two independent pretrained encoders agree" appearance is an artifact.

**Correction**

Filter by `method_id` as well as `split_role`; regenerate `frozen_baseline_comparison.csv` and the markdown table from `b4_section_metrics.csv` (no model re-run needed).

---

### C-03 — `P0` — Day 40 is not reproducible from its stated commit

**Evidence**

- `report.json` records `"git_commit": "a473eca897e53be84dc661b137e04c949a3e9673"`.
- `git cat-file -e a473eca:src/argus/models/pretrained_b4_development.py` fails: the file did not exist at that commit.
- The same applies to `scripts/run_pretrained_baseline.py`.
- During the audit, an external commit `bb6e8d7` (`Changes from Command Code`) added the Day 40 code and results. The code is now committed, but the report still records `a473eca`, which predates it. The report cannot be replayed from the commit it cites.

**Consequence**

The experiment cannot be replayed from the recorded anchor. This violates `AGENTS.md` ("Clean-Working-Tree Commit Rule" and committed-builder replay) and makes the Day 40 receipt non-auditable.

**Correction**

Commit the producing code first, re-run from a clean tree, and record the new commit. Never record a commit that predates the code.

---

### C-04 — `P0` — BLK-001/BLK-002 are not resolved for B5

**Evidence**

- `development_window_scores.csv`: 960 rows, all for `all_features_ledoit_wolf_mahalanobis_sq`, `dense_feature_autoencoder_reconstruction_mse`, `b4_yamnet...`, `b4_panns...`. Zero B5 rows.
- `train_normal_window_scores.csv`: 10,800 rows, same four methods. Zero B5 rows.
- `src/argus/models/due_demand_b5.py` still reduces window scores with `aggregate_recording_scores(...)` at lines 811, 820, 956, 964.
- The `simulate_ablation_cells.csv` grid likewise excludes B5.

**Consequence**

The Day 40 executive summary's first bullet is false. The temporal-aggregation and standardisation ablation has not been run on the primary model. The project still cannot choose the B5 scoring pipeline. H5 remains untested for B5.

---

### C-05 — `P0` — Protocol drift and unaccounted ablation rows

**Evidence**

- `docs/roadmap_2026_10_to_2027_03/experiment_registry.csv` pre-registers `EXP-WP1.2`: 3 standardisation × 5 aggregation × 2 fit roles, 3 seeds, 5 SNRs, and `EXP-WP1.3` with a `B4_random_frozen` arm.
- Day 40 ran 7 aggregations × 3 modes × 2 fit roles on the clean condition only, with no B5 and no `B4_random_frozen` arm.
- `window_ablation_cells.csv` has **336 rows** = 4 methods × 7 aggregations × 3 modes × 2 fit roles × 2 split roles.
- The `none` mode is fit-role invariant but is emitted under both fit roles: 112 `none` rows, of which 56 are duplicates.

**Consequence**

The result is not the pre-registered experiment. Selection multiplicity on the 120-recording selection split is higher than declared, and the report's "7×3×2" description does not reconcile with 336 rows.

---

### C-06 — `P1` — The noise-augmentation claim is seed-fragile and confounded

**Evidence** (computed from `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv`)

| Condition | Seed 22082026 Δ | Seed 22082027 Δ | Seed 22082028 Δ | 3-seed mean |
|---|---:|---:|---:|---:|
| Clean | +0.0297 | +0.0006 | −0.0072 | +0.0077 |
| +12 dB | +0.0122 | −0.0225 | −0.0083 | −0.0062 |
| +6 dB | +0.0206 | −0.0083 | −0.0167 | −0.0015 |
| 0 dB | +0.0819 | −0.0103 | +0.0061 | +0.0259 |
| −6 dB | +0.0628 | +0.0086 | +0.0661 | +0.0458 |

- No paired bootstrap CI exists in the Day 37 artifacts.
- The treatment's Ledoit-Wolf references were fitted on post-augmentation embeddings; the control's on clean embeddings (`docs/day37_review.md`). Encoder training and density estimation are confounded.

**Consequence**

"Augmentation improves robustness" is at best partially supported. The stable part is false-alarm containment at 0/−6 dB (all three seeds). The ROC-AUC gain at 0 dB is one-seed driven. Mild-noise robustness is not improved.

**Correction**

Run the noise ladder with clean-only covariance fitting in both arms and a paired recording-level bootstrap; report per-seed deltas and min/max.

---

### C-07 — `P1` — Section 02 diagnostic pools two data roles

**Evidence**

- `src/argus/models/pretrained_b4_development.py::compute_section02_window_diagnostic` selects `sec_rows = [r for r in rows if section]` without filtering `split_role`.
- `rows` contains both `model_selection_source` and `threshold_calibration_source`.
- For B1 Section 02: selection AUC `0.6550`, calibration AUC `0.4975`; the report's pooled value is `0.5725`.

**Consequence**

The diagnostic averages away the calibration inversion it claims to explain. The Section 02 hypothesis is not tested.

**Correction**

Report Section 02 separately for selection and calibration; add role as a grouping key.

---

### C-08 — `P1` — "ADR-001 standardisation" is misattributed; the decision is still pending

**Evidence**

- `docs/decisions/ADR-001-dataset-first.md` is "Dataset and evaluation gates precede model training".
- The standardisation fit-role decision is `D2` in `docs/roadmap_2026_10_to_2027_03/research_decisions_required.md` and is marked *required sign-off*.
- `score_standardization.py` both permits `threshold_calibration_source` and lists it in `FORBIDDEN_FIT_ROLES`; the two constants contradict each other.
- When calibrating on `threshold_calibration_source`, the same 60 normals fit the standardiser and the threshold, so calibration metrics are in-sample.

**Consequence**

The claim "ADR-001 Governance Harmonisation Verified" is false. The policy conflict is unresolved. The code contains a latent misuse hazard.

**Correction**

Create a new ADR with the next free number; remove `threshold_calibration_source` from `FORBIDDEN_FIT_ROLES` only if the ADR permits it; document the in-sample calibration status.

---

### C-09 — `P1` — Documentation metrics do not reconcile

**Evidence**

- B5 parameter count: `45,131` (Day 23 `report.json`), `38,395` (staged roadmap), `34,019` (Day 40 CSV).
- PANNs parameter count: `367,168` (Day 40 `experiment_report.md` §1) vs `1,238,432` (Day 40 `report.json` / CSV).
- Test counts: `304` (`evidence_audit.md`), `315` (`day37_review.md`), `331` (`PROJECT_AUDIT.md`), `337` (actual).
- Day 37 augmentation direction: positive in `day37_review.md` and the committed CSV; negative in `evidence_audit.md` and `blocker_register.md`, with values that do not match the CSV.

**Consequence**

A supervisor or examiner cannot tell which number is authoritative. The roadmap's evidence audit is not a reliable summary of the artifacts.

---

### C-10 — `P2` — Edge gate for B4 fails (expected, but must be stated)

**Evidence**

- `report.json` lists B4-YAMNet gate violations: 199,424 params, 199,424 B INT8 flash, 405,504 B peak RAM, 51,660,032 MACs, unsupported `AdaptiveMaxPool2d` and `LayerNorm`.
- B4-PANNs: 1,238,432 params, 642,175,232 MACs, same unsupported operators.

**Consequence**

B4 cannot be the edge model. This is correctly recorded but should be stated in the baseline table, not left implicit.

---

### C-11 — `P2` — Repeated selection on the 120-recording split

**Evidence**

- B5/B1/B2/B3 were compared on `model_selection_source` on Days 17, 23, 24, 37, 39, and 40.
- Day 40 alone evaluated 336 cells on the same 120 recordings.
- `normal_validation_source` (300 normals) is reserved for a single Gate 4 check; there is no fresh labelled validation set.

**Consequence**

Reported "best" configurations are optimistic. The report's `interpretation_warning` acknowledges this for B4 but not for the ablation selection.

---

### C-12 — `P2` — Split lineage limitation is unresolved

**Evidence**

- `data/splits/mimii_due_pump_primary_v1.leakage.json`: `known_parent_lineage_single_role: not_evaluable_all_lineage_unknown`; `overall_status: pass_with_known_lineage_limitation`.
- All 4,209 rows carry `parent_recording_lineage: unknown`.

**Consequence**

Session-level leakage cannot be excluded. This is a documented limitation, but it must appear in the thesis limitations, not only in the JSON receipt.

---

## B. Suspected defects (not confirmed)

### S-01 — Repeated `standardized_pauc_at_0_1` values

`b4_section_metrics.csv` reports the same `standardized_pauc_at_0_1` (`0.5029239766081871`) for YAMNet overall on both selection and calibration, and repeats other values across section rows. This may be a legitimate consequence of identical raw pAUC quantisation, but it should be checked against `partial_roc_auc_binary` with a hand-computed case.

### S-02 — B4 "pretrained_source" URLs may be copied metadata rather than an intended provenance claim

The registry records Apache-2.0/MIT sources for topologies that were never downloaded. This could be a placeholder that escaped review. It should be treated as a documentation defect until an ADR states otherwise.

### S-03 — B5 parameter-count drift may reflect different counting conventions

45,131 vs 38,395 vs 34,019 could be (a) with/without classifier, (b) with/without BN buffers, or (c) a stale copy. The project needs one function that computes and records the count from the instantiated model.

### S-04 — Day 40's 5,000-replicate bootstrap may not correct for the 336-cell search

The reported CIs are per-contrast; they do not account for selecting the best of many cells. This is a multiplicity issue, not a bug in the bootstrap itself.

---

## C. Missing evidence

1. No pretrained checkpoint file, SHA-256 receipt, or licence copy for B4.
2. No B5 K=5 window scores for any seed, arm, or condition.
3. No paired bootstrap CI for the Day 37 noise ladder.
4. No per-role Section 02 diagnostic.
5. No real-audio FP32/INT8 parity receipt.
6. No physical-device latency, RAM, thermal, or microphone measurement.
7. No FastAPI, database, dashboard, or end-to-end integration evidence.
8. No signed ADR for the standardisation fit role.
9. No single source of truth for model parameter counts or test counts.
10. No committed replay of Day 40 from the recorded commit.

---

## D. Scientific risks and dependency blockers

| Risk | Severity | Why it matters | Dependency |
|---|---|---|---|
| B4 is a random-projection control | High | Removes the "pretrained vs compact" comparison from the thesis | Real checkpoint or relabel |
| B5 scoring is unfrozen | High | Every downstream comparison uses an unvalidated scoring rule | B5 window export + ablation |
| Noise result is seed-fragile and confounded | High | H1 may not survive a clean-reference rerun | Noise ladder with clean covariance |
| No target-domain evidence | Critical | The central research question is unanswered | Gate 4/6 authorisation |
| Section 02 inversion is unexplained | High | A third of the machine sections may be undetectable | Per-role window diagnostic |
| Selection multiplicity | High | Reported gains may be optimism | Pre-registration + fresh validation |
| No physical edge evidence | Medium | The title promises low-cost edge monitoring | Hardware after software MVP freeze |
| No backend/dashboard | Medium | The product claim is incomplete | After research freeze |
| Documentation contradictions | Medium | Examiner risk and wasted effort | Single-source receipts |

---

## E. What must not be claimed in the thesis yet

- "Pretrained YAMNet/PANNs were evaluated."
- "Noise augmentation improves robustness" without the per-seed caveat and confound disclosure.
- "Temporal aggregation improves detection" for B5.
- "Score standardisation improves cross-section comparability" as a reliable pooled improvement.
- "INT8 quantisation preserves performance" on real audio.
- "The system runs on a low-cost edge device."
- "The backend and dashboard are integrated."
- "The system generalises to unseen target domains."
- "The project provides a defensible answer to the central research question."

Each of these is either `NOT_YET_TESTED` or `PARTIALLY_SUPPORTED` with a material limitation.
