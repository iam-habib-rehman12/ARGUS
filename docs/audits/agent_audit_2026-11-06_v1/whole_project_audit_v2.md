# Whole-Project Forensic Audit Report (v2)
**Project Title**: Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Registered Identity**: PumpGuard Edge (Document ID: `DGNR-AAD-PSD-001` v2.1)  
**Audit Date**: 2026-11-06  
**Auditor Mode**: Principal Research-Software Auditor, ML Safety Architect & FYP Supervisor  
**Authoritative Workspace**: `D:\FYP\Argus` (Fallback Mirror: `C:\Users\Habib\Documents\Argus`)  
**Active Test Baseline**: 343 / 343 unit/integration tests passing (0 failures, 2 warnings in 177.01s)  

---

## 1. Executive Verdict

Argus is an undergraduate final-year project of unusually high engineering and governance discipline, but it currently exhibits a substantial divergence between its **formal research narrative** and its **empirical foundation**:

1. **Governance & Zero-Leakage Integrity (Exemplary)**: Automated leakage guards, split invariants, and clean parent provenance are strictly maintained. No protected evaluation audio (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) has been accessed, fitted, or evaluated. SHA-256 baseline scores match frozen receipts bit-for-bit.
2. **The Core Research Bottleneck (Unresolved)**: The central research question—combining noise augmentation, domain-generalised normal-only training, and edge compression into a unified edge anomaly detector—remains unproven. Model P (the domain generalization vehicle combining `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss`) has **never been trained or evaluated**. Furthermore, the Day 37 noise augmentation experiment was mathematically confounded by an asymmetric reference covariance matrix fitted on augmented rather than clean embeddings.
3. **The Baseline Integrity Flaw (Critical P0)**: The Day 40 "pretrained" B4 baseline does not use pretrained weights; it executes deterministic random projections (`deterministic_frozen_init`), external checkpoints do not exist, and a dictionary join bug in `_build_baseline_summary_row` duplicated PANNs metrics over YAMNet, masking YAMNet's below-chance selection AUC (0.4486).
4. **Software & Hardware Reality**: Edge profiling to date consists solely of synthetic tensor profiler simulations on a host CPU. No physical edge hardware (Raspberry Pi) has been connected or benchmarked. The serving API (`src/argus/api/`), logging service (`src/argus/service/`), and frontend dashboard (`src/argus/dashboard/`) are completely unwritten.

The project is soundly structured and highly recoverable. If the team focuses on closing the specific methodological defects identified below rather than writing premature dashboard code, a defensible, high-scoring engineering thesis can be delivered within five months.

---

## 2. Completion vs. Evidence: 9-State Evidence Ladder

The table below classifies every project subsystem into exactly one of nine disjoint maturity states:
1. `PLANNED`: Documented in specifications/ADRs; no implementation.
2. `CODE_IMPLEMENTED`: Python source code exists in `src/`; unverified by tests.
3. `UNIT_TESTED`: Covered by passing unit tests in `tests/`.
4. `INTEGRATION_TESTED`: Multi-module pipeline runs verified by automated test fixtures.
5. `EXECUTED_ON_REAL_AUDIO`: Run against real development audio recordings (e.g. generating feature caches).
6. `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA`: Quantitatively scored on `model_selection_source` and/or `threshold_calibration_source`.
7. `REPRODUCED_FROM_FROZEN_ARTIFACTS`: Re-run from committed scripts with bit-for-bit or statistical parity against frozen receipts.
8. `EVALUATED_ON_AUTHORISED_FINAL_TEST`: Scored on strictly protected final evaluation splits (`final_source_test` / `final_target_test`).
9. `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE`: Profiled on target low-cost hardware (e.g. Raspberry Pi) with live audio capture.

| Subsystem | Highest Achieved Evidence State | Concrete Artifact / Code Evidence | Key Limitation / Blocking Gap |
|---|---|---|---|
| Audio Frontend (Log-Mel, STFT) | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `src/argus/features/log_mel.py`; bit-parity tests pass | Requires deterministic CPU float math; edge parity unverified on ARM NEON |
| Split Guard & Governance | `INTEGRATION_TESTED` | `scripts/check_leakage.py`; 4,209 rows protected; tests pass | Relies on path mapping rather than raw audio file SHA-256 tree index |
| B0 Mahalanobis Baseline | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `results/baselines/day16_mahalanobis_development_v1/` (240 scores) | Evaluated on single seed; development split only |
| B1 Statistical Sanity Baseline | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `results/baselines/day15_statistical_sanity_v1/` (480 scores) | Non-deep reference baseline |
| B2 Deep Autoencoder Baseline | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `results/baselines/day19_autoencoder_development_v1/` (240 scores) | Vanilla reconstruction loss baseline |
| B3 One-Class SVM Baseline | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `results/baselines/day12_ocsvm_development_v1/` (240 scores) | Fixed RBF kernel on spectral features |
| B4 "Pretrained" Feature Baseline | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/` | Encoders are random-init; YAMNet table overwritten by PANNs; commit mismatch |
| B5 Compact CNN Feature Extractor | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `results/checkpoints/day37_due_demand_b5_v1/`; hash matched | Parameter count inconsistently reported (45k vs 38k vs 34k); Section 02 inversion |
| DUE-DEMAND Noise Augmentation | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | Confounded: treatment reference covariance fitted on augmented representations |
| Temporal Window Aggregation | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `results/experiments/b5_scoring_ablation_v1/decision.json` | Non-mean aggregation rules fail pre-registered criteria; `mean` retained |
| Score Standardisation | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `results/experiments/b5_scoring_ablation_v1/decision.json` | Standardisation fails criteria (inflates FPR); `none` retained; ADR-009 unsigned |
| Model P Domain Generalization | `UNIT_TESTED` | `src/argus/data/sampler.py`; `src/argus/losses/center_compactness.py` | Never wired into training loop; zero models trained or evaluated |
| INT8 Post-Training Quantization | `UNIT_TESTED` | `src/argus/edge/int8_quantization.py`; `test_int8_quantization_parity.py` | Tests evaluate random synthetic tensors only; zero real audio spectra tested |
| Physical Edge Deployment | `PLANNED` | `docs/edge_profiling_protocol.md`; simulated profiler only | No physical Raspberry Pi execution; no live capture loop; zero device watts measured |
| FastAPI Backend & Service | `PLANNED` | Architecture defined in `docs/project_specification.md` | `src/argus/api/` and `src/argus/service/` do not exist on disk |
| Monitoring Dashboard UI | `PLANNED` | Dashboard requirements in specification | `src/argus/dashboard/` does not exist on disk |

---

## 3. Verified Baseline Benchmark Table

All metrics below are extracted directly from committed frozen result artifacts:

| Baseline ID | Architecture Description | Reported Parameters | Development Split Role | Selection AUC | Calibration AUC | Artifact Source File Path | Git Anchor Status |
|---|---|---|---|---|---|---|---|
| **B0** | Mahalanobis Covariance | N/A (Statistical) | `model_selection_source` (120 rec) | **0.6083** | 0.5833 | `results/baselines/day16_mahalanobis_development_v1/section_metrics.csv` | Committed |
| **B1** | Spectral Statistics Sanity | N/A (Statistical) | `model_selection_source` (120 rec) | **0.5417** | 0.5250 | `results/baselines/day15_statistical_sanity_v1/section_metrics.csv` | Committed |
| **B2** | Deep Convolutional AE | 148,993 | `model_selection_source` (120 rec) | **0.6208** | 0.5917 | `results/baselines/day19_autoencoder_development_v1/section_metrics.csv` | Committed |
| **B3** | Log-Mel One-Class SVM | N/A (Kernel) | `model_selection_source` (120 rec) | **0.5750** | 0.5583 | `results/baselines/day12_ocsvm_development_v1/section_metrics.csv` | Committed |
| **B4-YAMNet** | Frozen Random Projection | ~3.7M | `model_selection_source` (120 rec) | **0.4486** (True) / 0.5600 (Err) | 0.4350 | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/b4_section_metrics.csv` | Overwritten in comparison table |
| **B4-PANNs** | Frozen Random Projection | 1,238,432 | `model_selection_source` (120 rec) | **0.5600** | 0.5217 | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/b4_section_metrics.csv` | Committed |
| **B5 (Clean)** | Compact CNN + Center | 45,131 (nominal) | `model_selection_source` (120 rec) | **0.6399** (Seed mean) | 0.5714 | `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | Committed |
| **B5 (Aug)** | Compact CNN + DEMAND | 45,131 (nominal) | `model_selection_source` (120 rec) | **0.6476** (Seed mean) | 0.5742 | `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | Confounded reference covariance |

*Critical Observation*: True B4 YAMNet selection AUC is `0.4486` (worse than random guessing at 0.50), reflecting that random separable convolutions without training fail as feature extractors. The erroneous value of `0.5600` reported in `frozen_baseline_comparison.csv` was caused by the dictionary join bug (DEF-001).

---

## 4. Dataset and Split Integrity Audit

### 4.1 Split Distribution and Invariant Verification
Inspection of `data/splits/mimii_due_pump_primary_v1.csv` (SHA-256: `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`):

- **Total Row Count**: Exactly 4,209 recordings.
- **Unique File Paths**: 4,209.
- **Unique Audio SHA-256 Hashes**: 4,209 (Zero duplicate audio files across splits).
- **Split Role Allocations**:
  - `model_train_source_normal`: 2,700 recordings (64.15%) — Sole permitted training pool.
  - `model_selection_source`: 120 recordings (2.85%) — 60 normal, 60 anomaly (20/section across sections 00, 01, 02).
  - `threshold_calibration_source`: 120 recordings (2.85%) — 60 normal, 60 anomaly (20/section).
  - `normal_validation_source`: 300 recordings (7.13%) — Strictly protected source normal hold-out.
  - `reserved_target_adaptation_normal`: 9 recordings (0.21%) — Strictly protected target normal adaptation hold-out.
  - `final_source_test`: 360 recordings (8.55%) — Strictly protected source benchmark test.
  - `final_target_test`: 600 recordings (14.26%) — Strictly protected target domain test.

### 4.2 Leakage Probe Results
1. **Automated Leakage Script**:
   Running `python scripts/check_leakage.py` produced:
   - Status: `pass_with_known_lineage_limitation`.
   - 4,209 recordings checked. 960 final-test recordings strictly untouched.
   - Real audio windowed: `no`. Models trained: `no`. Final test accessed: `no`.
2. **Metadata Grep across All Results/Outputs**:
   A recursive scan for `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, and `final_target_test` across all `results/` and `outputs/` CSV and JSON files revealed **zero evaluations on protected real audio data**. The only matches were synthetic label fixtures in `day30_noise_pipeline_smoke_v1/provenance.csv`.
3. **Lineage Limitation (DEF-016)**:
   The check passes with a known limitation: it relies on directory path conventions (`mimii_due_pump_primary_v1.csv`) rather than an authoritative, pre-indexed tree of byte-level SHA-256 hashes of the raw `.wav` files on disk.

---

## 5. Edge and Software Engineering Readiness

### 5.1 Test Suite & Quality Status
- **Pytest Suite Run**: `python -m pytest -q` executed cleanly with:
  ```text
  343 passed, 2 warnings in 177.01s (0:02:57)
  ```
- **Warning Analysis**: Two deprecation warnings related to PyTorch/Torchaudio future tensor indexing; no behavioral errors.
- **Repository Structural Compliance**: `python scripts/check_repository.py` reports `PASS` across 457 tracked and candidate files.

### 5.2 Edge & Quantization Readiness
- **Post-Training INT8 Parity**: Current tests (`tests/edge/test_int8_quantization_parity.py`) test synthetic Gaussian tensor inputs through fake-quantized and BN-folded convolutions. Parity has **never been evaluated on real machine spectrograms** (DEF-014).
- **Physical Device Deployment**: No deployment code exists. All profiling receipts (`results/checkpoints/day32_edge_profiling_v1/`) were generated using `torch.profiler` and PyTorch model flop counters on an x86 laptop CPU. Latency, memory bandwidth saturation, and thermal throttling on a Broadcom BCM2711 / BCM2837 processor (Raspberry Pi 4 / 3B+) remain completely unknown.

### 5.3 Missing Software Architecture Components
The project specification promises an edge monitoring microservice and live dashboard. Physical inspection confirms:
- `src/argus/api/` does not exist.
- `src/argus/service/` does not exist.
- `src/argus/dashboard/` does not exist.
- No SQLite schema or WAL configuration file exists in the codebase.

---

## 6. Limitations of this Audit

1. **Hardware Absence**: This audit was executed on host PC workstations (`D:\FYP\Argus` and `C:\Users\Habib\Documents\Argus`). No physical edge hardware (Raspberry Pi, Coral TPU, or USB microphone) was connected or verified.
2. **Protected Data Non-Access**: In accordance with Project Invariant §14/§15, no protected audio waveforms (`final_source_test`, `final_target_test`, `normal_validation_source`) were opened, decoded, or processed. Claims regarding target domain generalization remain unverified by design.
3. **No Retraining Conducted**: In compliance with the strict AUDIT mode charter, no neural networks were retrained, no weights were fitted, and no unapproved scoring scripts were launched.
4. **Uncommitted Working-Tree Footprint**: Key Day 39/40 experimental artifacts (`results/experiments/b5_window_export_v1/` and `results/experiments/b5_scoring_ablation_v1/`) exist on disk but remain uncommitted in git. Their reproducibility from git history alone cannot be certified until committed.
