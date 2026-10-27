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
