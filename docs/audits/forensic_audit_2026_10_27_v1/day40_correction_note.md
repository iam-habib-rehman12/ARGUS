# Day 40 Correction Note

- **Supersedes:** specific claims in `results/baselines/day40_pretrained_b4_and_window_ablation_v1/experiment_report.md` and `report.json`
- **Does not modify:** the original Day 40 artifacts, the frozen Day 37 scores, or any dataset/manifest/checkpoint
- **Date:** 2026-10-27
- **Reason:** independent forensic audit `docs/audits/forensic_audit_2026_10_27_v1/`

---

## 1. B4 is a random-init frozen encoder, not a pretrained model

**Correct statement:** both B4 encoders were instantiated with deterministic random weights and evaluated in frozen mode.

**Evidence:**

- `configs/models/pretrained_b4_v1.toml` has no `checkpoint_path` and no `expected_checkpoint_sha256`.
- `src/argus/models/pretrained_embeddings.py::build_frozen_pretrained_encoder` uses Kaiming/orthogonal initialisation when `checkpoint_path is None`.
- `report.json` records `"weights_provenance": "deterministic_frozen_init:seed_22082026"` for both `b4_yamnet_mobilenet_v1` and `b4_panns_cnn14_compact`.
- `data/pretrained/` does not exist, and no `.pt`, `.pth`, `.onnx`, or `.pkl` model file exists outside `.venv`.
- The parameter counts (199,424 and 1,238,432) correspond to reduced topologies, not the published YAMNet (~3.7M) or PANNs CNN14 (~80M).

**Required relabel:** `B4-YAMNet` → `B4-RandomFrozen-YAMNetTopology`; `B4-PANNs` → `B4-RandomFrozen-PANNsTopology`. The pretrained arms are `NOT_YET_TESTED`.

**Consequence:** the Day 40 claim that "Baseline B4 ... was executed" is true only for a random-projection control. Hypothesis H2 (compact CNN versus pretrained embeddings) is untested.

---

## 2. The B4 comparison table duplicated the PANNs rows

**Correct statement:** `b4_section_metrics.csv` is correct per method. `frozen_baseline_comparison.csv` and the markdown table incorrectly show both B4 rows with the PANNs values.

**Root cause:** `_build_baseline_summary_row` filters `m_rows` only by `split_role` and then builds a `section → row` dict. When both YAMNet and PANNs rows are present, the later PANNs rows overwrite the YAMNet rows.

**Correct values (from `b4_section_metrics.csv`):**

| Split | Method | Overall ROC-AUC | pAUC@0.1 | Sec 00 | Sec 01 | Sec 02 |
|---|---|---:|---:|---:|---:|---:|
| selection | B4-RandomFrozen-YAMNetTopology | 0.4486 | 0.5029 | 0.2850 | 0.4350 | 0.6025 |
| selection | B4-RandomFrozen-PANNsTopology | 0.5600 | 0.5424 | 0.4600 | 0.5525 | 0.6250 |
| calibration | B4-RandomFrozen-YAMNetTopology | 0.4847 | 0.5029 | 0.5225 | 0.4025 | 0.5225 |
| calibration | B4-RandomFrozen-PANNsTopology | 0.5639 | 0.4912 | 0.4950 | 0.5750 | 0.5975 |

**Required fix:** filter by `method_id` as well as `split_role`; regenerate the comparison CSV and the markdown table. No model re-run is required.

---

## 3. BLK-001 / BLK-002 remain open for B5

**Correct statement:** Day 40 exported K=5 window scores for B1, B3, and the two B4 random encoders only. B5 has no window scores.

**Evidence:**

- `development_window_scores.csv`: 960 rows = 240 each for `all_features_ledoit_wolf_mahalanobis_sq`, `dense_feature_autoencoder_reconstruction_mse`, `b4_yamnet...`, `b4_panns...`. Zero B5 rows.
- `train_normal_window_scores.csv`: 10,800 rows = 2,700 each for the same four methods. Zero B5 rows.
- `src/argus/models/due_demand_b5.py` still collapsed B5 window scores with `aggregate_recording_scores(...)` at the time of the report.

**Consequence:** the temporal-aggregation and standardisation ablation did not evaluate the primary model. The Day 40 statement "`BLK-001` & `BLK-002` Resolved" must be replaced with "resolved for B1/B3/B4; open for B5".

### 3.1 Scoped DEF-011 tracking and receipt-preservation amendment — 2026-11-07

**Status: artifact tracking resolved; historical producing-code provenance and model replay remain unverified.** Section 3 describes the original Day 40 outputs. The later, separate B5 exports do not retroactively add B5 rows to that original experiment.

A read-only audit from clean checkout `4df53fd` directly verified:

- All 13 files in `results/experiments/b5_window_export_v1/` and `results/experiments/b5_scoring_ablation_v1/`, plus both verifier/ablation scripts, are tracked. The two scripts entered Git in `670409a3ac6546722e53a60ab45844e777bf05be`; the audit's claim that they exist only uncommitted on disk is stale.
- Five export artifact hashes, two ablation input-hash references, and the ablation configuration hash match their receipts: eight references covering six unique files. This is a consistency check, not eight independent reproduction results.
- Twelve of the 13 artifact files match the checkout commit's raw Git bytes. The original `verification_receipt.json` has 720 CRLF line endings while its Git blob uses LF. Parsed JSON and LF-normalised bytes are identical, but raw SHA-256 values differ: working file `741f880eb0650afc6a3c649e8270b836fbd1f76661e4673075e541a7d0c7e314`; Git blob `98f0fb410b9302b92e5d828d90d9634e1b0b77965d9d63eecf79278f2d6684c2`. The original file is preserved, not reformatted.
- The export report records `9f961d2d0808b9dae9c88fb45d374bf2b8f8bbf7`, which lacks both the verifier and ablation scripts. This does not identify the code that actually produced the original neural-model run. The ablation's `provenance.json` contains no producing Git identity. Neither later commit is substituted into either historical receipt.

`scripts/verify_b5_window_export.py` now requires an explicit `--output`, rejects an existing destination before reading scores, and uses exclusive creation with LF output bytes. It also refuses a destination created concurrently after the preflight check. Verification must use a new directory, not the archived receipt destination.

**Observed development checks:** 11 B5 export/verifier tests (including five new receipt-safety cases), 22 B4 tests, and 57 evaluation tests passed: 90 scoped tests, plus repository-policy and whitespace checks. Re-verification from the hash-checked saved scores covered 7,200 development window/recording rows and 16,200 train-normal rows; both maximum absolute window-mean discrepancies were `0.0`. The newly written scratch verification receipt matched the committed LF receipt byte-for-byte at SHA-256 `98f0fb410b9302b92e5d828d90d9634e1b0b77965d9d63eecf79278f2d6684c2`. The original CRLF receipt retained its original hash. This reproduces a derived verification receipt from persisted scores, not the neural-model experiment, a new scoring ablation, or a clean-tree committed-builder replay. The complete test suite was not run for this amendment.

The archived calibration-fit ablation remains historical evidence under ADR-009, not an authorised prospective execution. `mean:none` remains the approved rule; retention does not prove optimality or robustness. These checks do not certify original input lineage, all dependencies, protected-role access during the historical run, or a clean-tree model replay. No audio/cache access, training, new scoring ablation, weight change or protected-recording access is authorised by this amendment.

---

## 4. The ablation accounting is 336 rows, not 168

**Correct statement:** `window_ablation_cells.csv` contains 336 rows:

- 4 methods × 7 aggregations × 3 standardisation modes × 2 fit roles × 2 split roles = 336.
- The `none` mode is fit-role invariant but is emitted under both fit roles: 112 `none` rows, of which 56 are duplicates.

**Required fix:** emit `none` once per method/aggregation/split role; or document the duplication explicitly. The pre-registered registry calls for a 3×5×2 grid, not the executed 7×3×2 expansion.

---

## 5. The report's git anchor predates the producing code

**Correct statement:** `report.json` records `git_commit = a473eca...`, but `src/argus/models/pretrained_b4_development.py` and `scripts/run_pretrained_baseline.py` did not exist at that commit. They were committed later as `bb6e8d7`.

**Required fix:** re-run from a clean commit that contains the code and record that commit; do not cite `a473eca`.

### 5.1 Scoped DEF-003 containment — 2026-11-07

**Status: OPEN for historical replay.** The pre-execution provenance guard prevents recurrence; it does not recover or certify the original execution.

A read-only Git-object check from clean checkout `ea31457` directly verified the following, without reading audio, feature caches or protected recordings:

| Git identity | Day 40 builder module present | Declared CLI present | Evidence meaning |
|---|---|---|---|
| `a473eca897e53be84dc661b137e04c949a3e9673` | No | No | The original report anchor cannot reproduce the Day 40 builder |
| `bb6e8d72ba4b6b4c3a13afa858e1e35601bf358c` | Yes | Yes | A later committed code snapshot, not proof that this commit produced the original run |

The original `report.json` remains unchanged at SHA-256 `b5d3279f1fa238537b63272206b234cfa13930b2cec07e08633fbc59f6776908`. Its `git_commit` is not replaced with a later commit. The separately authorised comparison-table correction retains its own changed hash; it is not a replay of the original receipt.

The implementation in `run_day40_pretrained_b4_and_window_ablation` now:

1. Preserves ADR-009's forbidden-fit-role rejection before input access.
2. Requires the repository root to contain the loaded builder, a clean working tree including non-ignored untracked files, and a full hexadecimal commit identity.
3. Checks both declared builder/CLI files exist in that captured commit and match checkout bytes before the first frozen-input hash read, cache load or model call.
4. Uses the captured start commit in the report instead of querying `HEAD` after computation/output writes.

Guard verification uses mocked Git and code-only failure fixtures, including a synthetic CLI invocation that stops before input access. These checks establish guard behavior, not a real-data replay, model reproduction, all-dependency provenance, or a lock against later workspace modification. Byte comparison is deliberately exact; a checkout/filter or line-ending mismatch is rejected rather than silently accepted. The declared CLI check does not prove the origin of an arbitrary copied launcher outside the checkout.

**Observed development checks:**

- `pytest tests/models/test_pretrained_b4_development.py`: 22 passed, including 11 new committed-builder guard tests.
- `pytest tests/evaluation`: 57 passed; these are evaluation regressions, not a new experiment.
- Repository-policy and `git diff --check` checks passed.
- Nine existing Day 40 artifact hashes and both experiment/model configuration hashes matched their pre-amendment SHA-256 values.
- An additional live-Git negative check rejected the actual dirty working tree before frozen-input access, using a synthetic configuration binding without changing the archived configuration.

These are scoped development checks. The complete test suite and committed-builder model replay were not run for this amendment; the earlier 352-test result must not be attributed to this working tree.

**Residual blocker:** ADR-009 prohibits new calibration-fit standardisation, including labelled diagnostics. The historical configuration and hard-coded calibration-fit contrast remain incompatible with a prospective replay. No training, alternate protocol, weight change or holdout access is authorised by this amendment. Closing DEF-003 requires a separately authorised, hash-pinned clean-tree protocol and a new uniquely named receipt directory; the original artifacts must remain intact.

---

## 6. What remains valid

- B1 and B3 window-score parity with the frozen recording-level scores (`0.0` and `5.55e-17`).
- The per-method B4 metrics in `b4_section_metrics.csv`.
- The B4 edge-gate failures (parameter count, flash, RAM, MACs, unsupported operators).
- The scope guard: no protected role was accessed.
- The `mean` aggregation definition and the threshold-fitting procedure.

---

## 7. Required actions before the Day 40 report is cited

1. Apply the relabel in §1.
2. Regenerate the comparison table in §2.
3. Mark BLK-001/BLK-002 open for B5 in §3.
4. Reconcile the 336-row accounting in §4.
5. Re-anchor and replay from a clean commit in §5.
6. Remove the "ADR-001 standardisation" label; the actual `ADR-001` is dataset-first, and the standardisation decision is still pending as `ADR-009`.
