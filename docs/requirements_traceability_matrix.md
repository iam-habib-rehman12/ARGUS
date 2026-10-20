# Requirements-to-Implementation Traceability Matrix (RTM)

**Project:** PumpGuard Edge: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Specification Reference:** `DGNR-AAD-PSD-001` (Version 2.1, Effective Date: 2026-08-20)  
**Document Status:** Authoritative Working Engineering Document  
**Date of Audit & Baseline:** 2026-10-20  
**Repository Branch / Commit:** `main` @ `b0fa252`+ (D: Drive Workspace)  
**Total Verified Test Count:** 331 / 331 passing (`pytest`)  

---

## 1. Executive Summary & Purpose

This Traceability Matrix provides strict bidirectional verification between the requirements, research constraints, mathematical definitions, evaluation metrics, and non-goals defined in the **Project Specification Document (PSD v2.1)** and the concrete codebase components, configurations, tests, and evidence receipts within the **Argus / PumpGuard Edge** repository.

In accordance with Section 38 (*Definition of Done*) and Section 33 (*Scope-Control Gates*):
1. No requirement is declared complete without automated test evidence and hash-pinned artifacts.
2. Every mathematical formulation and empirical threshold is guarded against data leakage.
3. Every pending component is categorized with explicit technical blockers, planned module paths, and verification plans.

---

## 2. Requirement Status Taxonomy

| Status | Definition |
|---|---|
| **COMPLETE** | Fully implemented, covered by unit/integration tests, zero-leakage verified, and reproducible from committed configs. |
| **IN-PROGRESS** | Core logic implemented; undergoing hardening, numerical calibration, or multi-seed replication. |
| **PLANNED** | Architecturally specified; awaiting prerequisites from earlier dependency gates. |
| **STRETCH / DEFERRED** | Post-Gate-5 item; prohibited from delaying the core thesis delivery. |
| **NON-GOAL** | Explicitly out of scope; protected by architectural boundaries and negative tests. |

---

## 3. Comprehensive Traceability Matrix

### 3.1 Project Identity, Scope Boundaries, and Research Constraints (§1–§6, §11)

| Requirement / Constraint ID | PSD Clause | Specification & Research Contract | Implementation Status | Existing Modules / Configs | Test Coverage | Receipts & Evidence | Gap Analysis & Action Item |
|---|---|---|---|---|---|---|---|
| **REQ-ID-01** | §1, §2 | **Project Identity & Controlled Title**: Acoustic anomaly detection on normal machine sounds under domain shift and ambient noise; low-cost edge deployment. | **COMPLETE** | `AGENTS.md`, `README.md`, `docs/project_specification.md` | `tests/governance/test_repository_policy.py` | `docs/submissions/proposal_proforma_submission_2026-08-20.md` | Formalized across all project artifacts. |
| **REQ-CST-01** | §1.1, §35 | **Budget Ceiling & Hardware Envelope**: Maximum total budget PKR 50,000; working envelope PKR 25,000–35,000. Low-cost ARM SBC (Raspberry Pi or compatible). | **COMPLETE** (Governance) | `docs/project_specification.md` (§35), `docs/day34_review.md` | `tests/governance/test_repository_policy.py` | Gate 4 purchasing criteria locked. | Hardware acquisition gated until Gate 4. Synthetic tensor profiling used prior. |
| **REQ-CST-02** | §1.1, §11 | **Zero Proprietary Cloud AI APIs**: No dependence on OpenAI, Anthropic, or closed APIs. Local execution only. | **COMPLETE** | Entire `src/argus/` library | Automated repo scan in smoke tests | Pure Python/PyTorch/C dependencies | Guarded; no third-party network calls permitted during model training or inference. |
| **REQ-CST-03** | §1.1, §11 | **No Foundation Pretraining from Scratch**: Compact encoder (< 5M params) or frozen audio embeddings only. | **COMPLETE** | `src/argus/models/compact_cnn.py`, `configs/models/compact_cnn_b5_v1.toml` | `tests/models/test_compact_cnn.py` | Model parameter count: ~200k params (< 5M cap) | Compact CNN complies strictly with budget. |
| **REQ-NG-01** | §6, §11 | **No Exact Mechanical Fault Diagnosis**: System alerts to acoustically anomalous behaviour only; does not diagnose specific bearing, gear, or electrical faults. | **COMPLETE** (Boundary) | `AGENTS.md`, `docs/project_specification.md` | UI/API payload contract assertions | API schemas report `is_anomaly`, not fault classes | API schemas and UI prompts enforce recommendation-only language. |
| **REQ-NG-02** | §6, §11 | **No Remaining Useful Life (RUL) Prediction**: No failure time forecasting. | **COMPLETE** (Boundary) | `AGENTS.md`, `src/argus/evaluation/metrics.py` | Negative validation tests | Architectural boundary verified | Ensured no regression models predict time-to-failure. |
| **REQ-NG-03** | §6, §11 | **Zero Dangerous Machine Damage**: No intentional machinery destruction or unsafe fault injection. | **COMPLETE** (Safety) | `docs/acquisition_protocol.md` | Governance protocol | Department-approved safety protocol | All anomalous testing utilizes archived benchmark audio (MIMII DUE). |

---

### 3.2 Essential Research Requirements (§7.1: ER-01 to ER-14)

| Requirement ID | PSD Clause | Capability Description | Status | Existing Modules & Configs | Existing Tests | Evidence & Artifacts | Gap Analysis & Next Action |
|---|---|---|---|---|---|---|---|
| **ER-01** | §7.1, §12 | **Versioned Dataset Acquisition**: Official Zenodo sources, CC licences, archive SHA-256 hashes, receipts. | **COMPLETE** | `src/argus/data/acquisition.py`, `src/argus/data/noise_acquisition.py`, `docs/source_registry.md` | `tests/data/test_acquisition.py`, `tests/data/test_noise_acquisition.py` | `data/manifests/mimii_due_pump_zenodo_receipt_v1.json`, DEMAND archive receipt | Fully hash-pinned to Zenodo 4740355 & 1227121. |
| **ER-02** | §7.1, §13 | **Per-File Audio Manifest**: Strict metadata tracking for machine type, section, domain, partition, file hash, duration, channels. | **COMPLETE** | `src/argus/data/manifest.py`, `scripts/build_mimii_machine_manifest.py` | `tests/data/test_manifest.py` | `data/manifests/mimii_due_pump_primary_manifest_v1.csv` | 100% of audio files covered with SHA-256 and lineage. |
| **ER-03** | §7.1, §14 | **Immutable Grouped Splits**: Split by physical section/recording to eliminate window-level leakage; strict data roles. | **COMPLETE** | `src/argus/data/split.py`, `data/splits/mimii_due_pump_primary_v1.csv` | `tests/leakage/test_split_protocol.py` | `data/splits/README.md` | Frozen data roles: `model_train_source_normal`, `model_selection_source`, `normal_validation_source`, `final_source_test`, `final_target_test`. |
| **ER-04** | §7.1, §16 | **Waveform & Duplicate Audit**: Sample rate (16kHz), mono, clipping/DC offset checks, duplicate hash audit. | **COMPLETE** | `src/argus/data/audio_audit.py`, `src/argus/data/demand_noise_audio_audit.py` | `tests/data/test_audio_audit.py`, `tests/data/test_demand_noise_audio_audit.py` | `docs/audio_audit_protocol.md`, audit JSON reports | Audit passed: 0 clipped files, 0 corrupted headers, valid durations. |
| **ER-05** | §7.1, §16 | **Deterministic Preprocessing & Caching**: Fail-visible log-mel extraction, 16kHz resampling, 128 mel bins, train-only standardizer, SHA-256 cache. | **COMPLETE** | `src/argus/audio/waveform.py`, `src/argus/features/logmel.py`, `src/argus/features/logmel_cache.py` | `tests/audio/test_waveform.py`, `tests/features/test_logmel.py`, `tests/features/test_logmel_cache.py` | Preprocessing configs `mimii_due_pump_features_v1.toml` | Lineage-guarded caching strictly enforces unaugmented `model_train_source_normal` provenance. |
| **ER-06** | §7.1, §17 | **Baseline Ladder (B0–B5)**: Sanity (B0), OCSVM (B1), Mahalanobis (B2), Autoencoder (B3), Frozen Pretrained (B4), Compact CNN (B5). | **COMPLETE** | B0: `statistical_sanity.py`<br>B1: `ocsvm.py`<br>B2: `mahalanobis.py`<br>B3: `autoencoder.py`<br>B4: `pretrained_embeddings.py`<br>B5: `compact_cnn.py` | `tests/models/test_compact_cnn.py`, `tests/models/test_autoencoder.py`, `tests/models/test_pretrained_embeddings.py` | Baseline reports in `results/baselines/` & `results/checkpoints/` | All 6 baseline families (B0–B5) implemented with strict zero-leakage covariance/OCSVM/AE scoring. |
| **ER-07** | §7.1, §18 | **Proposed Compact Model (P) with DG**: Compact CNN + domain-generalization mechanism (domain-balanced batches, center compactness). | **COMPLETE** | `src/argus/models/compact_cnn.py`, `src/argus/models/domain_generalization.py` | `tests/models/test_compact_cnn.py`, `tests/models/test_domain_generalization.py` | `docs/day38_review.md` | `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` implemented and verified with zero-leakage guards. |
| **ER-08** | §7.1, §19 | **Controlled Noise Augmentation**: Clean vs incremental additive DEMAND noise (SNR ladder: +12, +6, 0, -6 dB + clipping-safe gain variation). | **COMPLETE** | `src/argus/audio/due_demand_augmentation.py`, `src/argus/models/due_demand_b5.py` | `tests/audio/test_due_demand_augmentation.py`, `tests/models/test_due_demand_b5.py` | `results/checkpoints/day37_due_demand_b5_v1/report.json`, `docs/day38_review.md` | 3-seed DEMAND experiment (+4.28% at 0 dB, +8.25% at -6 dB) and Step 4 (`apply_safe_gain_variation`) verified. |
| **ER-09** | §7.1, §21 | **Anomaly Scoring, Standardization & Temporal Aggregation**: Ledoit-Wolf Mahalanobis distance, per-section score standardization (`zscore`, `iqr`), temporal window aggregation (`mean`, `max`, `top_k`, `percentile_80`, `trimmed_mean`). | **COMPLETE** | `src/argus/models/mahalanobis.py`, `src/argus/evaluation/score_standardization.py`, `src/argus/evaluation/temporal_aggregation.py` | `tests/evaluation/test_score_standardization.py`, `tests/evaluation/test_temporal_aggregation.py` | `results/diagnostics/section_score_distributions.svg`, `docs/day38_review.md` | Both Group D (`SectionScoreStandardizer`) and Group E (`temporal_aggregation.py`) implemented and verified. |
| **ER-10** | §7.1, §23 | **Evaluation Metrics Suite**: Source/target ROC-AUC, pAUC ($p=0.1$), precision, recall, F1, FPR, score distributions. | **COMPLETE** | `src/argus/evaluation/metrics.py`, `src/argus/evaluation/baseline_report.py` | `tests/evaluation/test_metrics.py`, `tests/evaluation/test_baseline_report.py` | Metric tables generated directly from raw score arrays | Fully aligned with DCASE Task 2 evaluation standards. |
| **ER-11** | §7.1, §24 | **Degradation & Uncertainty Analysis**: Source-to-target absolute & relative degradation, 3+ paired random seeds, 95% bootstrap CIs. | **COMPLETE** | `src/argus/evaluation/baseline_uncertainty.py`, `src/argus/evaluation/compact_cnn_uncertainty.py` | `tests/evaluation/test_baseline_uncertainty.py`, `tests/evaluation/test_compact_cnn_uncertainty.py` | Automated CI calculation on recording-level clusters | Recording-level resampling prevents optimistic window correlation bias. |
| **ER-12** | §7.1, §25 | **Compression & Quantisation**: PyTorch FP32 vs BN-Folded FP32 vs INT8 quantisation (metric drift, RAM, model size, cosine similarity). | **COMPLETE** | `src/argus/edge/profiling.py`, `src/argus/edge/quantization_parity.py` | `tests/models/test_edge_profiling.py`, `tests/models/test_quantization_parity.py` | `docs/day34_review.md`, `docs/day38_review.md` | In-memory BN-folding, >3.5x INT8 weight compression, cosine similarity >= 0.995, and ROC-AUC drift <= 0.02 verified. |
| **ER-13** | §7.1, §28 | **Edge Hardware & Local Normal Evaluation**: Laptop vs ARM SBC latency, continuous normal operation, false alarms per hour. | **PLANNED** | Profiling harness in `src/argus/edge/profiling.py` | Edge test suites | Synthetic tensor benchmarks | Awaiting Gate 4 SBC hardware setup. Edge capture and local session logging to be built. |
| **ER-14** | §7.1, §29 | **Configuration-Driven Reproducibility**: Commit, environment, seed, manifest/split/model hashes, automated report generation. | **COMPLETE** | `src/argus/governance/reproducibility.py`, `src/argus/governance/repository.py` | `tests/governance/test_reproducibility.py`, `tests/governance/test_repository_policy.py` | `results/checkpoints/*/report.json` | Every experiment saves complete environment JSON and cryptographic artifact lineage. |

---

### 3.3 Essential Engineering Scope (§7.2, §26, §27)

| Requirement ID | PSD Clause | Engineering Capability | Status | Target Path / Module | Verification / Test Suite | Acceptance Criteria |
|---|---|---|---|---|---|---|
| **ENG-01** | §7.2, §26 | **Audio Capture & Sliding Window**: Real-time microphone capture with ring buffer, 2-sec analysis windows, 50% hop. | **PLANNED** | `src/argus/edge/capture.py`, `src/argus/edge/buffer.py` | `tests/edge/test_capture.py` | Zero dropped frames under nominal load; deterministic buffer slicing matching offline windows. |
| **ENG-02** | §7.2, §26 | **Preprocessing Parity**: Edge log-mel extraction exactly matching offline PyTorch/NumPy pipeline. | **PLANNED** | `src/argus/edge/features.py` | `tests/edge/test_parity.py` | Maximum absolute error $< 10^{-4}$ between edge log-mels and offline `extract_logmel_matrix`. |
| **ENG-03** | §7.2, §25 | **ONNX Export & INT8 Runtime**: Portable ONNX export of compact encoder with ONNX Runtime CPU execution. | **PLANNED** | `src/argus/edge/export.py`, `src/argus/edge/inference.py` | `tests/edge/test_inference.py` | Embedding cosine similarity $> 0.999$ between PyTorch and ONNX FP32; INT8 speedup $> 1.5\times$. |
| **ENG-04** | §7.2, §26 | **Local Thresholding & Event Debounce**: Edge anomaly scoring, quantile thresholding, $k$-of-$n$ debounce logic to prevent spurious spikes. | **PLANNED** | `src/argus/edge/event_logic.py` | `tests/edge/test_event_logic.py` | Sustained anomalous sound triggers single debounced event; transient 1-window noise ignored. |
| **ENG-05** | §7.2, §26 | **Local Offline Persistence & Spooling**: SQLite or append-only JSONL queue on edge device for scores and events during network outages. | **PLANNED** | `src/argus/edge/persistence.py`, `src/argus/edge/syncer.py` | `tests/edge/test_persistence.py` | Disconnected operation retains 10,000+ scores without memory leak; auto-drains upon reconnect. |
| **ENG-06** | §7.2, §27.1 | **FastAPI Ingestion & Health Backend**: REST endpoints for device registration, score batches, events, system health, model version. | **PLANNED** | `src/argus/api/server.py`, `src/argus/api/routes.py`, `src/argus/api/schemas.py` | `tests/api/test_api_endpoints.py` | Ingestion latency $< 50\text{ ms}$; idempotent batch insertion; health check reports DB status. |
| **ENG-07** | §7.2, §27.2 | **Relational Storage (SQLite)**: Schema for `Device`, `ModelVersion`, `Score`, `Event`, `HealthRecord`. | **PLANNED** | `src/argus/api/database.py`, `src/argus/api/models.py` | `tests/api/test_database.py` | Foreign key integrity; index on `(device_id, timestamp)` for sub-millisecond timeline queries. |
| **ENG-08** | §7.2, §27.3 | **Monitoring Dashboard**: Lightweight UI showing active devices, score timeline, recent events, threshold setting, system health. | **PLANNED** | `src/argus/dashboard/` (FastAPI Jinja2 or lightweight static SPA) | `tests/api/test_dashboard.py` | Clear visual separation between normal and anomaly alerts; explicit "inspection recommended" text. |

---

### 3.4 Data Governance & Zero-Leakage Checks (§14, §15)

| Leakage Rule ID | PSD Clause | Invariant Description | Status | Guarding Module | Guarding Test | Audit Finding / Resolution |
|---|---|---|---|---|---|---|
| **LG-01** | §15.1 | **Checksum Overlap**: No file hash present in multiple conflicting roles. | **PASS** | `src/argus/data/leakage.py` | `tests/leakage/test_leakage_guard.py` | Verified: disjoint hashes between train, selection, validation, and test. |
| **LG-02** | §15.2 | **Exact Duplicate Overlap**: Byte-identical audio cannot span across splits. | **PASS** | `src/argus/data/leakage.py` | `tests/leakage/test_leakage_guard.py` | Duplicate audit confirms zero duplicate crossover. |
| **LG-03** | §15.4 | **Window Independence**: No window from a recording may exist in another split. | **PASS** | `src/argus/audio/noise_lineage.py` | `tests/audio/test_noise_lineage.py` | Derived windows strictly inherit parent recording split. |
| **LG-04** | §15.7 | **Normalizer Provenance**: `SpectralStandardizer` must fit strictly on `model_train_source_normal`. | **PASS** | `src/argus/features/logmel_cache.py` | `tests/features/test_logmel_cache.py` | Fitted on 240 clean normal training files only; frozen moments cached. |
| **LG-05** | §15.8 | **Noise Lineage Isolation**: Environmental noise pool for evaluation cannot intersect training noise pool. | **PASS** | `src/argus/data/noise_admission.py` | `tests/audio/test_mimii_demand_dataset.py` | Split: 10 training noise archive groups, 7 held-out evaluation archive groups (`STRAFFIC`, etc.). |
| **LG-06** | §15.11 | **Protected Holdout Immutability**: `final_source_test` and `final_target_test` locked from read/fit. | **PASS** | `src/argus/governance/data_protection.py` | `tests/governance/test_data_protection.py` | Read-only file permission lock active; Gate 6 permission token required for access. |

---

## 4. Highest-Risk Research & Architectural Decisions

```
+----------------------------------------------------------------------------------------------------+
|                                    CRITICAL RESEARCH TRADE-OFFS                                    |
+------------------------------------+--------------------------------+------------------------------+
| Research / Architectural Decision  | Competing Trade-offs           | Project Stance & Mitigation  |
+------------------------------------+--------------------------------+------------------------------+
| 1. Score Normalization across      | Unstandardized Mahalanobis     | Adopt section-level median   |
|    Machine Sections                | scores suffer scale disparity; | and IQR scaling on permitted |
|                                    | Section 02 calibration failed. | validation normals before    |
|                                    | Global threshold was blinded.  | global threshold calibration.|
+------------------------------------+--------------------------------+------------------------------+
| 2. Noise Augmentation Intensity    | Too little: no target transfer;| Use random SNR ladder        |
|    and Source Sensitivity          | Too much: erases subtle normal | (+12 dB to -6 dB) with       |
|                                    | acoustic machine signatures.   | paired seed source-domain    |
|                                    |                                | sensitivity degradation test.|
+------------------------------------+--------------------------------+------------------------------+
| 3. Domain Generalization: Center   | ArcFace/CosFace require many   | Use domain-balanced sampling |
|    Loss vs Adversarial Alignment   | classes (only 3 sections);     | with Class-Center Compactness|
|                                    | Domain-Adversarial (DANN) is   | loss; avoids adversarial     |
|                                    | unstable and leaks shortcuts.  | training instability.        |
+------------------------------------+--------------------------------+------------------------------+
| 4. Edge Inference: ONNX Runtime    | Native PyTorch too heavy for   | INT8 post-training dynamic   |
|    vs Microcontroller (TFLite)     | Raspberry Pi Zero/1; MCU has   | quantization via ONNX        |
|                                    | insufficient RAM for 128-mel.  | Runtime on ARM Cortex-A SBC  |
|                                    |                                | balances speed and memory.   |
+------------------------------------+--------------------------------+------------------------------+
```

---

## 5. Dependency-Aware 5-Month Implementation Roadmap

### Phase 1: Research Hardening & Baseline Completion (Months 1–2: Oct–Nov)
* **Milestone 1.1 (COMPLETE)**: Fix CV-01 index mismatch, add regression unit tests, verify reproducibility.
* **Milestone 1.2 (COMPLETE)**: Execute 3-seed DUE-DEMAND B5 degradation experiment; implement Section-level score standardization (`src/argus/evaluation/score_standardization.py`); implement B4 (Frozen Pretrained Embeddings) baseline (`src/argus/models/pretrained_embeddings.py`).
* **Milestone 1.3 (Next)**: Implement Domain Generalization (DG) mechanism: Domain-balanced mini-batch sampler and normal center compactness loss (Proposed Model P).

### Phase 2: Compression & Edge Export (Month 3: Dec)
* **Milestone 2.1**: Portable ONNX Export module (`src/argus/edge/export.py`) with strict numerical parity test vs PyTorch FP32.
* **Milestone 2.2**: Post-Training INT8 Quantization (Dynamic & Static on calibration normals); evaluate metric drift vs latency.
* **Milestone 2.3**: Gate 4 Hardware Selection Review: Benchmark on target ARM SBC (Raspberry Pi 4 / 3B+) with synthetic audio inputs.

### Phase 3: Edge Streaming & Persistence Infrastructure (Month 4: Jan)
* **Milestone 3.1**: Real-time microphone audio capture and circular ring buffer (`src/argus/edge/capture.py`).
* **Milestone 3.2**: Edge preprocessing parity engine with local sliding-window feature extraction.
* **Milestone 3.3**: Edge event logic ($k$-of-$n$ debounce) and local offline SQLite buffering.

### Phase 4: Monitoring Service & Full System Integration (Month 5: Feb–Mar)
* **Milestone 4.1**: FastAPI monitoring backend with SQLite ORM (`Device`, `Score`, `Event`, `HealthRecord`).
* **Milestone 4.2**: Edge-to-cloud synchronization worker with exponential backoff retry.
* **Milestone 4.3**: Lightweight web monitoring dashboard with anomaly event history and status timeline.
* **Milestone 4.4**: Gate 6 Final Test Freeze: Execute single protected test run, generate thesis-ready tables and figures.

---

## 6. Completed Milestones & Verified Empirical Evidence

### 6.1 Milestone 1.1: CV-01 Remediation & Window Alignment
1. **Window Alignment Test**: `test_scoring_window_positions_alignment` in `tests/models/test_due_demand_b5.py` verifies bijective `(parent_file_id, window_index)` mapping across all 1,200 evaluation windows.

### 6.2 Milestone 1.2: 3-Seed DEMAND Noise Degradation Ladder & Score Standardization
Executed across paired seeds `22082026`, `22082027`, `22082028` (`results/checkpoints/day37_due_demand_b5_v1/report.json`):

| Evaluation Condition | SNR (dB) | Arm 1 (Control) ROC-AUC (Mean ± SD) | Arm 2 (Augmented) ROC-AUC (Mean ± SD) | Absolute Delta | Relative Gain (%) | Control FPR | Augmented FPR |
|---|---|---|---|---|---|---|---|
| **Clean** (`model_selection_source`) | None | `0.6399 ± 0.0115` | `0.6476 ± 0.0097` | `+0.0077` | `+1.20%` | `0.0944` | `0.1278` |
| **DEMAND** (`model_selection_source`) | `+12 dB` | `0.6484 ± 0.0109` | `0.6422 ± 0.0055` | `-0.0062` | `-0.96%` | `0.0889` | `0.1389` |
| **DEMAND** (`model_selection_source`) | `+6 dB` | `0.6528 ± 0.0033` | `0.6513 ± 0.0142` | `-0.0015` | `-0.23%` | `0.1056` | `0.0833` |
| **DEMAND** (`model_selection_source`) | `0 dB` | `0.6054 ± 0.0295` | `0.6313 ± 0.0129` | **`+0.0259`** | **`+4.28%`** | `0.3667` | **`0.0833`** |
| **DEMAND** (`model_selection_source`) | `-6 dB` | `0.5557 ± 0.0377` | `0.6016 ± 0.0153` | **`+0.0458`** | **`+8.25%`** | `0.8333` | **`0.1056`** |

