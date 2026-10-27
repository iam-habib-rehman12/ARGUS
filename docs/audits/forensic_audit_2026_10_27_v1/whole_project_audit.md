# Whole-Project Forensic Audit — Argus / PumpGuard Edge

- **Audit ID:** `forensic-audit-2026-10-27-v1`
- **Audit date:** 2026-10-27
- **Repository:** `D:\FYP\Argus`
- **Branch / HEAD at audit start:** `main` @ `a473eca897e53be84dc661b137e04c949a3e9673`
- **HEAD at audit close:** `bb6e8d7` (`Changes from Command Code`). The previously staged Day 40 artifacts were committed during the audit by an external process. The tree is clean apart from `docs/audits/`.
- **Auditor stance:** independent technical review; no code, configuration, dataset, manifest, checkpoint, or frozen result was modified.
- **Protected data:** no protected audio was opened. Only split metadata and result files were inspected. The four protected roles (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) were not read, decoded, scored, or evaluated.
- **Independently executed:** the full test suite (`337 passed, 2 warnings in 109.94s`). No training, scoring, or experiment was launched.

---

## 1. Executive verdict

Argus is a **well-engineered research scaffold with a weak and partly invalid empirical evidence base**. The data governance, split hashing, leakage receipts, reproducibility machinery, and test discipline are genuinely strong for an undergraduate FYP. The *research* claims, however, do not yet meet the same standard.

The single most important finding is that **Day 40's headline Baseline B4 result is not a pretrained-embedding result at all**. Both "pretrained" encoders were instantiated with deterministic random weights (`weights_provenance = "deterministic_frozen_init:seed_22082026"`), because no checkpoint path is configured and no checkpoint exists on disk. The B4 comparison table then duplicated the PANNs rows for YAMNet through a reporting join bug. The real YAMNet result in `b4_section_metrics.csv` is **ROC-AUC 0.4486 on selection and 0.4847 on calibration — below chance**.

A second critical finding is that **Day 40 claims to resolve BLK-001/BLK-002 but exports no B5 window scores**. B5 is the primary compact model. The temporal-aggregation/standardisation ablation therefore evaluates only B1, B3, and the two random-init B4 encoders. The claim that the K=5 temporal-aggregation question is resolved for the project's main model is false.

The project is best described as:

> **CODE_IMPLEMENTED + UNIT_TESTED + EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA for classical/B5 baselines, with an unreliable latest report and no target-domain, real-quantisation, or physical-edge evidence.**

It is not yet at `EVALUATED_ON_AUTHORISED_FINAL_TEST`. It is not at `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE`. It is not ready for a defensible answer to the central research question.

---

## 2. Evidence ladder — true state by subsystem

Status vocabulary is the audit's nine-state ladder. A subsystem is listed at the highest state for which direct evidence exists, not the highest state claimed.

| Subsystem | Highest defensible state | Direct evidence | What is *not* established |
|---|---|---|---|
| MIMII DUE acquisition / manifest / split | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `data/splits/mimii_due_pump_primary_v1.csv` (4,209 rows), `.leakage.json` (`pass_with_known_lineage_limitation`), unique file IDs and SHA-256 counts = 4,209 | Parent/session lineage is unknown and cannot be proven disjoint; sections are not verified physical machine identities |
| Zero-leakage role enforcement | `INTEGRATION_TESTED` | Role counts 2,700 / 120 / 120 / 300 / 9 / 360 / 600; Day 40 exports contain only the three permitted source roles | Future derivatives and experiments are guarded by fixtures, not by a real end-to-end replay of every experiment |
| Day 21 log-mel cache | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `logmel_float32.npy` shape (14,700, 198, 64), hash-pinned; lineage alignment checks pass | No independent re-extraction from raw audio during this audit |
| B0 statistical sanity | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` + `REPRODUCED` | `results/baselines/day15_statistical_sanity_v1/report.json` | No final-test evidence |
| B1 Mahalanobis | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` + `REPRODUCED` | Day 16 report; Day 40 window-score parity `max_abs_diff = 0.0` over 240 recordings | No final-test evidence |
| B2 OCSVM | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` + `REPRODUCED` | Day 13 report | No final-test evidence |
| B3 autoencoder | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` + `REPRODUCED` | Day 19 report; Day 40 parity `5.55e-17` | No final-test evidence |
| B4-YAMNet / B4-PANNs | `EXECUTED_ON_REAL_AUDIO` + `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` **as random-init frozen encoders** | `report.json` governance records random init; `b4_section_metrics.csv` has real per-method metrics | **No pretrained weights were used.** The "pretrained embedding" hypothesis is untested |
| B5 compact CNN | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` + `REPRODUCED` | Day 23 report; Day 37 3-seed CSV; clean ROC-AUC ≈ 0.6399 | Window-level scores were never persisted; no target/edge evidence |
| DEMAND noise augmentation | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | Day 37 `snr_degradation_metrics.csv` | Confounded covariance fitting; seed-fragile gains; no paired CI |
| Temporal aggregation | `UNIT_TESTED` on B5; `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` only on B1/B3/B4 | Day 40 `window_ablation_cells.csv` | **Not evaluated on B5**; no valid primary-model conclusion |
| Score standardisation | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` (diagnostic) | Day 39 report; Day 40 fit-role table | Effects are within noise; calibration-fit is in-sample; ADR decision still pending |
| Domain generalisation (Model P) | `CODE_IMPLEMENTED` + `UNIT_TESTED` | `src/argus/models/domain_generalization.py`; synthetic unit tests | Never trained on real MIMII DUE; no source-to-target evaluation |
| Quantisation / BN folding | `CODE_IMPLEMENTED` + `UNIT_TESTED` | `src/argus/edge/quantization_parity.py`; synthetic tensors | No real-audio FP32/INT8 parity; no ONNX/TFLite engine |
| Edge profiling gate | `UNIT_TESTED` (synthetic tensor only) | `src/argus/edge/profiling.py`; B5 static envelope | No latency, RAM, thermal, or microphone measurement on hardware |
| FastAPI / SQLite / dashboard | `PLANNED` | No code under `src/argus/service/`, `src/argus/api/`, or `src/argus/dashboard/` | Everything |
| Final-test evaluation | Not started (correctly sealed) | `scope_guard` in Day 40 report | No final-test evidence exists |

---

## 3. Research contribution

### What is genuinely there

- A **reproducible data-governance layer**: hash-pinned acquisition, a 4,209-recording split, leakage checks, and a 14,700-window cache restricted to source development roles.
- A **baseline ladder** B0–B3 and B5 evaluated on real MIMII DUE pump audio, with mostly modest but honest results.
- A **negative-result discipline** that is unusual and valuable: B3 failing to beat B2, and B5 failing to beat B1 with statistical confidence, are recorded rather than hidden.
- An **engineering contribution**: a compact CNN plus Mahalanobis scoring pipeline and an in-memory INT8 parity implementation.
- A **methodological contribution candidate**: the per-section standardisation and temporal-aggregation analysis, if it is ever completed on the primary model and reported with proper uncertainty.

### What is not there

- No **valid pretrained-embedding baseline**. B4 is a random-projection control.
- No **domain-generalisation experiment**. Model P is code plus synthetic unit tests.
- No **target-domain evaluation**. All target roles remain sealed.
- No **real quantisation evaluation** and no **physical edge measurement**.
- No **end-to-end system**. FastAPI, database, and dashboard are absent.
- No **statistically significant improvement** over the simple B1 Mahalanobis baseline on the permitted development data.

### Is the central research question measurable?

Yes, in principle: the split contains source and target domains, permitted development roles, and a protected final test. But the current experiment design cannot answer it yet because (a) the target roles have never been evaluated, (b) the primary model has no window-level scores, (c) the noise-robustness result is confounded and seed-fragile, and (d) the proposed DG model has never been trained.

### Novelty

Using a compact CNN, Mahalanobis scoring, DEMAND noise, and INT8 quantisation is **not novel** by itself. A defensible contribution would have to be the *combination*: a controlled, leakage-audited, source-to-target study of whether noise augmentation and normal-only compactness training improve robustness under genuinely unseen environmental noise, with quantisation drift measured on real audio. That contribution is currently **not demonstrated**.

---

## 4. Baseline audit

### B4 — invalid as a pretrained baseline (critical)

Direct evidence:

- `configs/models/pretrained_b4_v1.toml` declares `pretrained_source` URLs and licences but **no `checkpoint_path` and no expected SHA-256**.
- `src/argus/models/pretrained_embeddings.py::build_frozen_pretrained_encoder` loads a checkpoint only if `spec.checkpoint_path is not None`; otherwise it applies Kaiming/orthogonal initialisation and records `deterministic_frozen_init:seed_22082026`.
- `report.json` records exactly that provenance for both encoders.
- `data/pretrained/` does not exist; no `.pt`, `.pth`, `.onnx`, or `.pkl` model file exists in the repository outside `.venv`.
- The parameter counts (199,424 for "YAMNet"; 1,238,432 for "PANNs CNN14 compact") are far below the real YAMNet (~3.7M) and PANNs CNN14 (~80M). These are reduced *topologies*, not the published models.

Consequence: B4 answers "what does a frozen random convolutional projection score?" It does **not** answer "do pretrained AudioSet embeddings transfer to pump anomaly detection?" The report's B4 rows must be relabelled `B4-RandomFrozen`, and the pretrained arm must be marked `NOT_YET_TESTED` until real weights are pinned.

### B4 — duplicated comparison rows (confirmed reporting defect)

`src/argus/models/pretrained_b4_development.py::_build_baseline_summary_row` selects rows using only `split_role`:

```python
by_sec = {str(r["section"]): r for r in m_rows if str(r["split_role"]) == split_role}
```

For B4, `m_rows` contains both YAMNet and PANNs rows. The later PANNs rows overwrite the YAMNet rows in the dict. Therefore:

- `frozen_baseline_comparison.csv` and `experiment_report.md` report both B4 rows as `0.5600 / 0.5424 / 0.4600 / 0.5525 / 0.6250`.
- `b4_section_metrics.csv` — the artifact generated per method — reports YAMNet as `0.4486 / 0.5029 / 0.2850 / 0.4350 / 0.6025` on selection and `0.4847 / 0.5029 / 0.5225 / 0.4025 / 0.5225` on calibration.

The two B4 rows are not independent evidence. The report table is wrong for YAMNet. This is a reporting join bug, not a model bug, but it invalidates the B4 comparison as published.

### B4 — internal metadata inconsistency

`experiment_report.md` §1 states PANNs has **367,168** parameters. `report.json` and `frozen_baseline_comparison.csv` state **1,238,432**. One of these is stale. The report cannot be cited as-is.

### B4 — edge gate

Both B4 encoders fail the edge gate on parameter count, flash size, peak activation RAM, MACs, and unsupported INT8 operators (`AdaptiveMaxPool2d`, `LayerNorm`). This is expected for a server-grade baseline and is correctly reported. It means B4 cannot be the deployed model; it does not invalidate B5.

### B1–B3 and B5

- B1 and B3 window-score parity with the frozen recording-level scores is genuinely verified (`0.0` and `5.55e-17`).
- B5's Day 23 and Day 37 metrics are traceable to committed reports.
- No baseline has a statistically significant advantage over the others on the permitted development data; the paired bootstrap intervals cross zero.
- B5 parameter count is reported as **45,131** (Day 23 `report.json`), **38,395** (roadmap), and **34,019** (Day 40 CSV). There is no single source of truth.

---

## 5. Data and split integrity

**What holds:**

- 4,209 split rows; 4,209 unique `file_id`; 4,209 unique `file_sha256`; 4,209 unique paths.
- Role counts exactly match the documented partition: 2,700 train-normal, 120 selection, 120 calibration, 300 normal-validation, 9 target-adaptation, 360 final-source, 600 final-target.
- Day 40 window-score exports contain **only** `model_train_source_normal`, `model_selection_source`, and `threshold_calibration_source`; no protected role appears.
- The 14,700-window cache covers 2,940 permitted recordings (2,700 + 120 + 120), five 2 s windows each.

**What does not hold:**

- `parent_recording_lineage` is unknown for every row. The leakage receipt says `known_parent_lineage_single_role: not_evaluable_all_lineage_unknown`. Session-level leakage cannot be excluded.
- Sections are stratification/reporting attributes, not verified physical machine identities.
- Exact byte hashes do not exclude re-encodings or near-duplicate excerpts.
- The split is source-heavy: only 609 target-domain recordings exist, and 600 of them are sealed for the final test.

These are documented limitations, not new defects, but they bound what the thesis can claim.

---

## 6. Noise-robustness audit (H1)

The committed Day 37 CSV supports the numbers in `docs/day37_review.md`:

| Condition | Control mean ROC-AUC | Treatment mean ROC-AUC | Mean Δ | FPR control → treatment |
|---|---:|---:|---:|---:|
| Clean | 0.6399 | 0.6476 | +0.0077 | 0.0944 → 0.1278 |
| +12 dB | 0.6484 | 0.6422 | −0.0062 | 0.0889 → 0.1389 |
| +6 dB | 0.6528 | 0.6513 | −0.0015 | 0.1056 → 0.0833 |
| 0 dB | 0.6054 | 0.6313 | +0.0259 | 0.3667 → 0.0833 |
| −6 dB | 0.5557 | 0.6016 | +0.0458 | 0.8333 → 0.1056 |

But the per-seed deltas undermine the "supported" verdict:

- **0 dB:** seed 22082026 `+0.0819`, seed 22082027 `−0.0103`, seed 22082028 `+0.0061`. The mean is driven by one seed; two seeds show no meaningful gain.
- **−6 dB:** `+0.0628`, `+0.0086`, `+0.0661`. Two seeds show a gain, one is negligible.
- **Clean:** `+0.0297`, `+0.0006`, `−0.0072`.
- **+6 dB / +12 dB:** the treatment is neutral or worse.

There is **no paired bootstrap confidence interval** in the Day 37 artifacts. The only uncertainty reported is a 3-seed standard deviation.

There is also a **confound**: the control's Ledoit-Wolf references were fitted on unaugmented embeddings, while the treatment's references were fitted on the post-epoch augmented embedding pass (`docs/day37_review.md`). The comparison therefore mixes two changes: encoder training distribution and density-estimation distribution. The observed high-noise FPR stabilisation may come from the latter, not from noise-invariant representation learning.

**Verdict:** H1 is `PARTIALLY_SUPPORTED`. The robust part is false-alarm containment at 0 dB and −6 dB (all three seeds). The ROC-AUC improvement is seed-fragile. Mild-noise robustness is not improved. The staged `evidence_audit.md` and `blocker_register.md` go further and claim augmentation *degraded* performance with numbers (`0.6456/0.6396`, `0.5879/0.5629`) that do **not** match the committed CSV; those documents are internally inconsistent with the artifacts they cite.

---

## 7. Temporal aggregation and standardisation audit

### B5 is missing

`development_window_scores.csv` contains 960 rows: 240 each for B1, B3, B4-YAMNet, and B4-PANNs. There are **zero B5 rows**. `train_normal_window_scores.csv` contains 10,800 rows, again only for B1/B3/B4. `src/argus/models/due_demand_b5.py` still collapses window scores with `aggregate_recording_scores(...)` at lines 811, 820, 956, and 964.

Therefore:

- BLK-001 and BLK-002 are **not** resolved for B5. They are resolved only for the three auxiliary methods.
- The Day 40 ablation excludes the primary model. Its conclusions cannot select the B5 scoring pipeline.
- The Day 40 statement "`BLK-001` & `BLK-002` Resolved" is false as written.

### Ablation accounting

`window_ablation_cells.csv` has **336 rows**, not 168:

- 4 methods × 7 aggregations × 3 standardisation modes × 2 fit roles × 2 split roles = 336.
- The `none` mode is fit-role invariant, but it is emitted once for each fit role: 4 × 7 × 2 split roles × 2 fit roles = 112 `none` rows, of which **56 are duplicates**.
- The stated "7 × 3 × 2" grid is 42 configurations per method, not 42 total experiments. The report never reconciles the 336 rows to the grid.

### Protocol drift

`docs/roadmap_2026_10_to_2027_03/experiment_registry.csv` pre-registers:

- 3 standardisation × 5 aggregation × 2 fit roles;
- 3 seeds and 5 SNR conditions;
- a `B4_random_frozen` arm alongside the pretrained arms.

Day 40 executed:

- 7 aggregations (added `percentile_80` and `top_3_mean`);
- clean condition only;
- B1/B3/B4 only, no B5;
- no `B4_random_frozen` arm.

This is post-hoc protocol expansion without a dated amendment. It increases selection multiplicity on the 120-recording selection split.

### Standardisation

- `score_standardization.py` now permits both `model_train_source_normal` and `threshold_calibration_source`.
- `FORBIDDEN_FIT_ROLES` still contains `threshold_calibration_source`, contradicting `PERMITTED_STANDARDIZER_FIT_ROLES`.
- When fitting on calibration normals, the same 60 normal recordings are used to fit the standardiser and then to fit the threshold; the calibration metrics are therefore in-sample.
- The report calls this "ADR-001 Governance Harmonisation Verified". The actual `docs/decisions/ADR-001-dataset-first.md` is about dataset gates. The standardisation decision is still **D2 / ADR-002-equivalent and unsigned**. The citation is wrong.
- The Day 39 result was already inconclusive: every 95% CI crossed zero and out-of-sample FPR rose from 0.0944 to 0.1222 (`zscore`) and 0.1111 (`iqr`). Day 40 does not overturn that.

### Section 02

`compute_section02_window_diagnostic` filters only by section:

```python
sec_rows = [r for r in rows if str(r["section"]) == section]
```

`rows` contains both `model_selection_source` and `threshold_calibration_source`. The "Section 02" AUCs in the report are therefore **pooled across two roles**. For B1 Section 02, selection is 0.6550 and calibration is 0.4975; the reported pooled value is 0.5725. Pooling hides the calibration inversion that the diagnostic is supposed to explain.

The report's claim that within-recording transient behaviour explains Section 02 is not established. The diagnostic has not separated role, and the max/mean ratios for normals and anomalies are close (e.g. B1 Section 02: 1.2938 vs 1.3601).

---

## 8. Edge and software readiness

- **Static envelope:** B5 passes the synthetic parameter/flash/RAM/MAC gate. That is a useful design check, not a device measurement.
- **Quantisation:** BN folding and per-channel INT8 weight simulation are unit-tested on synthetic tensors. No real B5 or Model P weights have been run through an INT8 engine, and no real-audio ROC-AUC drift has been measured.
- **Physical hardware:** zero measurements. No Raspberry Pi, Pi Zero, or Cortex-M board has run the pipeline.
- **Audio capture / buffering / microphone:** no implementation.
- **FastAPI / SQLite / dashboard:** no implementation. `src/argus/api/`, `src/argus/service/`, and `src/argus/dashboard/` do not exist.
- **Failure handling / offline operation:** not implemented.

The project is **not** at a stage where hardware should be purchased. The software MVP does not yet produce a frozen, validated scoring pipeline.

---

## 9. Reproducibility and documentation integrity

- The full test suite passes: **337 passed, 2 warnings in 109.94s** (independently executed). This is a genuine strength, but it tests code contracts, not research validity.
- Day 40 is **not reproducible from its stated anchor commit**. `src/argus/models/pretrained_b4_development.py` and `scripts/run_pretrained_baseline.py` do not exist at `a473eca`. The code was committed as `bb6e8d7` during this audit, but the report still records `git_commit = a473eca...`, which is the commit *before* the producing code existed. This violates the project's clean-tree/committed-replay rule.
- `PROJECT_AUDIT.md` describes B4 as unrun and 331 tests; it predates Day 40 and is stale.
- Test counts across documents: 304 (`evidence_audit.md`), 315 (`day37_review.md`), 331 (`PROJECT_AUDIT.md`), 337 (actual). Only 337 is current.
- B5 parameter count: 45,131 / 38,395 / 34,019 across documents.
- PANNs parameter count: 367,168 / 1,238,432 across the same report.
- Project name: "Argus" in the repository, "PumpGuard Edge" in the audit prompt and roadmap title. This must be fixed for the thesis.

---

## 10. Audit limitations

1. No protected audio was opened. Target-domain and final-test claims cannot be assessed beyond metadata.
2. No training or scoring was run. All numerical results are either read from committed artifacts or recomputed arithmetically from committed CSVs (seed means and per-seed deltas). They are not independent reproductions of the models.
3. The full test suite was run; individual test semantics were not exhaustively reviewed.
4. Pretrained weights were not downloaded; the absence of a checkpoint is established from configuration and filesystem, not from a network call.
5. Hardware was not available; no physical-device claim is made.
6. The roadmap documents were treated as claims to audit, not as authority. Where they conflict with committed artifacts, the artifacts were preferred.
7. Near-duplicate or re-encoded audio cannot be excluded with the available metadata.

---

## 11. Bottom line

The repository is **governance-strong and evidence-weak**. The fastest route to a defensible FYP is not another model or another dashboard. It is to **repair the B5 evaluation export, re-run the pre-registered scoring ablation once, freeze one scoring rule, and correct the Day 40 record**. Until that is done, Model P, the noise ladder, quantisation, hardware, and the backend are all built on an evaluation pipeline that has not been validated for the primary model.
