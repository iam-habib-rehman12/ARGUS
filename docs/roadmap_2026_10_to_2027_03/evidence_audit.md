# Phase 0 — Forensic Repository and Evidence Audit (`evidence_audit.md`)

**Project:** Argus — Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Institution:** Department of Computer Systems Engineering, MUET Jamshoro  
**Planning Horizon:** 20 October 2026 – 20 March 2027  
**Git Baseline:** Branch `main` @ Commit `a473eca897e53be84dc661b137e04c949a3e9673`  
**Audit Date:** 20 October 2026  

---

## 1. Authoritative Evidence Classification Taxonomy

Every subsystem, baseline, hypothesis, and deployment requirement in Argus is audited against an immutable 9-state evidence ladder. Software existence (`CODE_IMPLEMENTED`) or synthetic unit testing (`UNIT_TESTED`) is strictly distinguished from scientific validation on real development audio (`EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA`) and physical embedded hardware verification (`BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE`):

1. `PLANNED` — Specified in `docs/project_specification.md` (PSD v2.1) or roadmap; no source implementation present.
2. `CODE_IMPLEMENTED` — Python module or script exists in `src/argus/` or `scripts/`.
3. `UNIT_TESTED` — Verified on deterministic synthetic fixtures in `tests/` (currently 304/304 tests passing).
4. `INTEGRATION_TESTED` — End-to-end synthetic pipeline or committed-builder smoke gate verified (`results/checkpoints/day22_*`, `day25_*`, `day30_*`).
5. `EXECUTED_ON_REAL_AUDIO` — Executed on real 16 kHz mono WAV recordings from MIMII DUE (`dev_data_pump`) and/or DEMAND (`16k`).
6. `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` — Evaluated on permitted source development roles (`model_selection_source` and/or `threshold_calibration_source`) with locked receipts.
7. `REPRODUCED_FROM_FROZEN_ARTIFACTS` — Deterministically re-verified from hash-pinned score matrices, manifests, and provenance receipts (`scripts/run_reproducibility_checkpoint.py`, Day 39 `WP-1.1`).
8. `EVALUATED_ON_AUTHORISED_FINAL_TEST` — Evaluated on held-out `final_source_test` / `final_target_test` after formal Final-Test Gate opening (currently **0 components**; strictly locked).
9. `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE` — Measured on physical target hardware (Raspberry Pi 4 / Zero 2 W or Cortex-M) for latency, RAM, and 60-minute thermal stability (currently **0 components**).

---

## 2. Cryptographic Verification of Core Governance & Data Artifacts

All primary manifests, split definitions, feature caches, and score receipts have been byte-verified against SHA-256 digests:

| Artifact Path (Repository-Relative) | Verified SHA-256 Digest | Verified Structural Summary |
|---|---|---|
| `docs/project_specification.md` | `08af7a7e47177fb7c6169ac804c3eae3e38b54229b7a3ebccf7b89ee2a520425` | PSD `DGNR-AAD-PSD-001` v2.1 (20 Aug 2026) |
| `docs/requirements_traceability_matrix.md` | `2294d342c987f232521fa2199d6de41a261bab367bd7335442a66ba81be617e1` | RTM mapping ER-01..ER-16, SR-01..SR-06 |
| `data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | 4,209 MIMII DUE pump recordings across 7 roles |
| `data/splits/mimii_due_pump_primary_v1.leakage.json` | `a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5` | `"passed": true`, zero role/file/hash overlap |
| `outputs/representations/day21_logmel_cache_v1/lineage.csv` | `69e8b40c99b9431712f8fc967f6849cc2a62b3de748702f2a2b9937716a1267d` | 14,700 windows (2,940 recordings $\times$ 5 windows) |
| `results/baselines/day23_compact_cnn_development_v1/development_scores.csv` | `1c2ba5faf8b35b80b17f0a6dd5f64cb9b6716b7449e01573c804d366b069ebd9` | 240 rows (1 seed `22082026`, clean source dev) |
| `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | 7,200 rows (3 seeds $\times$ 2 arms $\times$ 5 conditions $\times$ 240 recs) |
| `results/experiments/day39_temporal_aggregation_v1/provenance.json` | `f611c8bf9b09a9c2810b79619b02427fd46311f6ceec6f784871deee0e7a2b57` | Day 39 WP-1.1 ablation receipt (`final_test_accessed: false`) |

### 2.1 Verified Split Role Partition (`data/splits/mimii_due_pump_primary_v1.csv`)
Total recordings: **4,209** across sections `00`, `01`, and `02` (1,403 per section):
- `model_train_source_normal`: **2,700** recordings (900 per section; 100% normal; source domain).
- `model_selection_source`: **120** recordings (40 per section: 20 normal, 20 anomaly; source domain).
- `threshold_calibration_source`: **120** recordings (40 per section: 20 normal, 20 anomaly; source domain).
- `normal_validation_source`: **300** recordings (100 per section; 100% normal; source domain — **PROTECTED HOLDOUT**).
- `reserved_target_adaptation_normal`: **9** recordings (3 per section; 100% normal; target domain — **PROTECTED HOLDOUT**).
- `final_source_test`: **360** recordings (120 per section: 60 normal, 60 anomaly; source domain — **PROTECTED HOLDOUT**).
- `final_target_test`: **600** recordings (200 per section: 100 normal, 100 anomaly; target domain — **PROTECTED HOLDOUT**).

### 2.2 Verified Log-Mel Cache (`outputs/representations/day21_logmel_cache_v1/`)
- Contains strictly the **2,940** permitted source development recordings (`2,700` `model_train_source_normal` + `120` `model_selection_source` + `120` `threshold_calibration_source`).
- Segmented into **5 non-overlapping 2.0 s windows** per 10.0 s recording (`32,000` samples/window at 16 kHz; 25 ms Hann window = 400 samples, 10 ms hop = 160 samples, 512-point FFT, 64 Mel bins from 50–7,800 Hz).
- Stored in `logmel_float32.npy` with exact shape `(14700, 198, 64)`. Zero protected recordings are present in the cache.

---

## 3. Candidate Path Existence & Module Inventory Verification

Every candidate file path referenced in project documentation was verified against the live filesystem:

| Candidate Path | Exists in Repo? | Actual Verified Path & Forensic Status |
|---|---|---|
| `src/argus/evaluation/temporal_aggregation.py` | **YES** | Implemented & unit-tested (`mean`, `max`, `top_k_mean`, `percentile_90`, `trimmed_mean_20`). |
| `src/argus/evaluation/score_standardization.py` | **YES** | Implemented & unit-tested; executed in Day 39 diagnostic track. |
| `src/argus/models/pretrained_embeddings.py` | **YES** | Implemented & unit-tested (YAMNet MobileNetV1 & PANNs CNN14 topologies + Ledoit-Wolf). |
| `scripts/run_pretrained_baseline.py` | **NO** | **Does not exist.** No CLI runner script or real-audio experiment receipt exists for B4 yet. |
| `src/argus/models/domain_generalization.py` | **YES** | Implemented & unit-tested (`SectionBalancedBatchSampler`, `SectionCenterCompactnessLoss`). |
| `src/argus/evaluation/edge_profiler.py` | **NO** | Located at **`src/argus/edge/profiling.py`** (with CLI runner `scripts/run_edge_profile_gate.py`). |
| `src/argus/edge/quantization_parity.py` | **YES** | Implemented & unit-tested (in-memory BN folding, per-channel INT8 weight + dynamic activation quantization). |
| `src/argus/api/` or `src/argus/dashboard/` | **NO** | **Does not exist.** Zero FastAPI, SQLite, or frontend files exist yet (`PLANNED`). |

---

## 4. Forensic Audit of Experimental Evidence (Days 15–39)

### 4.1 Baseline Ladder Status (`B0`–`B5`) on Real Development Audio
All executed baselines were evaluated on `model_selection_source` ($n=120$: 60 normal, 60 anomaly) and calibrated on `threshold_calibration_source` normal records ($n=60$ normal; target $\text{FPR} \le 0.10$):

| Baseline ID | Model Description | Highest Evidence State | `model_selection_source` ROC-AUC | `model_selection_source` pAUC@0.1 | `threshold_calibration_source` ROC-AUC | Key Forensic Observation |
|---|---|---|---:|---:|---:|---|
| **B0** | Random / Trivial Sanity (`day15`) | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `0.4879` | `0.5068` | `0.5112` | Confirms pipeline neutrality ($\approx 0.50$ chance). |
| **B1** | Summary-Feature Mahalanobis (`day16`) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `0.6258` | `0.5625` | `0.6319` | Strong on Section `01` (`0.7850`), near chance on `00`/`02`. |
| **B2** | Summary-Feature OC-SVM (`day17`) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `0.5697` | `0.5259` | `0.5389` | Underperforms B1 across sections; severe calibration drift. |
| **B3** | Log-Mel Conv Autoencoder (`day19`) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `0.5792` | `0.5561` | `0.5978` | Reconstruction MSE dominated by background variance (`day20`). |
| **B4** | Frozen Pretrained Embeddings | `UNIT_TESTED` | *Not Run* | *Not Run* | *Not Run* | Code in `src/argus/models/pretrained_embeddings.py`; no real-audio run or checkpoint weights yet. |
| **B5 (1-seed)** | Compact CNN Section Encoder (`day23`) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `0.6428` | `0.5272` | `0.4936` | Seed `22082026`: Sec `00` (`0.6100`), Sec `01` (`0.8375`), Sec `02` (`0.5450`). |
| **B5 (3-seed)** | Unaugmented vs. DEMAND-Augmented (`day37`) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `0.6456` vs `0.6396` (clean) | `0.5240` vs `0.5225` (clean) | `0.5008` vs `0.4933` (clean) | Augmentation did not improve noisy AUC (`-0.006` to `-0.025` delta). |

### 4.2 Critical Statistical & Methodological Audit of Day 39 (`WP-1.1`)
In Day 39 (`results/experiments/day39_temporal_aggregation_v1/`), we audited whether post-hoc per-section score standardisation and temporal aggregation could be evaluated on `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv`. Four foundational forensic findings govern all subsequent roadmap work:

1. **Blocker 1 — Temporal Aggregation Incompleteness in Day 37 Artifact:**
   - `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` persists only the scalar recording-level arithmetic mean (`score`, computed via `np.mean(window_scores, axis=1)` at line 582 of `src/argus/models/due_demand_b5.py`).
   - Individual window scores ($K=5$ windows per recording) were discarded in memory and no model checkpoints were serialized to disk.
   - Because $K=1$ scalar cannot distinguish `mean`, `max`, `top_k_mean`, `percentile_90`, or `trimmed_mean_20`, all 20 non-mean temporal cells were formally blocked (`INELIGIBLE_REQUIRES_WINDOW_SCORES`).
2. **Blocker 2 — Score Standardisation Fit-Role Conflict (`model_train_source_normal` vs. `threshold_calibration_source`):**
   - `src/argus/evaluation/score_standardization.py` enforces `ALLOWED_FIT_ROLE = "model_train_source_normal"`.
   - However, `development_scores.csv` contains only `model_selection_source` (120 rows) and `threshold_calibration_source` (120 rows), omitting the 2,700 `model_train_source_normal` recordings.
   - Furthermore, PSD §14 (`docs/project_specification.md` line 552) states that threshold and score-standardisation parameters belong to `threshold_calibration_source` normal records.
   - In Day 39, fitting on `threshold_calibration_source` normal records ($n=20$ per section) was executed strictly as a labeled `DIAGNOSTIC_CALIBRATION_NORMAL_FIT` track.
3. **Forensic Distinction Between In-Sample and Out-of-Sample Threshold Metrics in Day 39:**
   - **In-Sample Fitted Quantity (`threshold_calibration_source` normal FPR):** Both the conservative empirical threshold $\tau$ (`fit_conservative_normal_threshold`, target $\text{FPR} \le 0.10$, allowing at most $\lfloor 0.10 \times 60 \rfloor = 6$ false positives) and the diagnostic per-section moments ($\mu_s, \sigma_s$ for `zscore`; $m_s, \text{IQR}_s$ for `iqr`) are fitted on the **exact same 60 normal recordings** of `threshold_calibration_source`. Consequently, the `threshold_calibration_source` normal FPR of `0.1000` (`6/60`) is an **in-sample fitted quantity**, not an out-of-sample generalisation estimate.
   - **Label-Out-of-Sample on Calibration Split (`threshold_calibration_source` anomaly recall/F1):** The 60 anomaly recordings in `threshold_calibration_source` are excluded from fitting $\tau$ and $(\mu_s, \sigma_s)$, so recall on `threshold_calibration_source` (rising from `0.1500` [`none`] to `0.2111` [`zscore`] and `0.1944` [`iqr`] on Control clean) reflects genuine cross-section scale alignment on calibration anomalies, but still shares the calibration partition.
   - **Strictly Out-of-Sample Evaluation (`model_selection_source`):** The 120 `model_selection_source` recordings (60 normal, 60 anomaly) are **strictly out-of-sample** with respect to both training (`model_train_source_normal`) and calibration fitting (`threshold_calibration_source`). On `model_selection_source`, pooled ROC-AUC improves slightly on clean data (`+0.0156` for `zscore`, 95% CI `[-0.0680, +0.0977]`), and anomaly recall improves at low-to-moderate noise (`+12 dB`: `0.2111 -> 0.2333`; `+6 dB`: `0.2222 -> 0.2556`), **but out-of-sample FPR on `model_selection_source` increases** from `0.0944` (`none`) to `0.1222` (`zscore`) and `0.1111` (`iqr`) on clean data, and up to `0.1389` at `+0 dB`. This FPR inflation occurs because estimating $\sigma_s$ and $\text{IQR}_s$ from only $n=20$ normal recordings per section introduces finite-sample scale variance. Furthermore, repeated querying of `model_selection_source` across development cycles carries selection-multiplicity risk, reinforcing why `normal_validation_source` and `final_*_test` must remain untouched.
4. **Forensic Critique of Day 39 Paired Bootstrap Confidence Intervals:**
   - In Day 39, `draw_stratified_indices` resampled the 120 `model_selection_source` recordings with replacement stratified by `(section, label)` (6 strata $\times$ 20 recordings = 120 recordings) across $B = 5{,}000$ replicates (`seed = 20260339`), and averaged the candidate-minus-baseline delta across the 3 fixed seeds (`22082026`, `22082027`, `22082028`) inside each replicate.
   - **Statistical Limitation:** This bootstrap distribution quantifies **finite-sample recording variability on `model_selection_source` conditional on the 3 fixed training seeds**. It does **not** treat random seed initialization as an independent random effect, nor are 3 seeds trained on the exact same 2,700 training recordings statistically independent samples. All future multi-seed experiments (WP-1.2 through WP-2.4) must report both: (a) per-seed point estimates and min/max range across seeds, and (b) recording-level stratified bootstrap CIs alongside exact paired sign-flip / permutation checks where appropriate.
5. **Root Cause of Calibration Failure — Section `02` Score Inversion:**
   - Why do threshold-dependent F1 (`0.228`–`0.299`) and recall (`0.150`–`0.256`) remain weak even after `zscore`/`iqr` standardisation?
   - On `threshold_calibration_source`, Section `02` exhibits **inverted anomaly scoring** (`ROC-AUC = 0.3650` to `0.4225` across seeds, strictly below `0.50` chance), where normal calibration recordings produce Mahalanobis distances as large as or larger than anomaly recordings.
   - Because per-section `zscore` and `iqr` are strictly monotonic positive affine transformations within each section ($z_{i,s} = (s_{i,s} - \mu_s)/\sigma_s$ with $\sigma_s > 0$), they **cannot repair rank inversions inside a section** (per-section ROC-AUC is mathematically invariant under positive affine scaling). Repairing Section `02` requires either non-mean temporal window aggregation (e.g., `top_k_mean` or `max` to isolate localized transient anomalies in 2 s windows rather than averaging them out over 10 s) or improved encoder representations (B4 pretrained embeddings / Model P compactness loss).
$>
