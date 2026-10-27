# PUMPGUARD EDGE — FORENSIC PROJECT AUDIT, RESEARCH STATUS REVIEW & WORK BREAKDOWN

**Document Title:** Forensic Technical Audit, Research Validity Review, and Milestone Traceability Map  
**Project:** PumpGuard Edge: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Specification Reference:** `DGNR-AAD-PSD-001` (Version 2.1, Effective Date: 2026-08-20)  
**Lead Implementer & Technical Lead:** Habib (Computer Systems Engineering, MUET Jamshoro)  
**Audit Date:** 2026-10-20  
**Repository Branch / Commit:** `main` @ `a473eca897e53be84dc661b137e04c949a3e9673` (Clean working tree)  
**Primary Auditor Role:** Senior ML Safety Auditor, Audio DSP Specialist, and Embedded Edge Systems Architect  

---

## 1. Executive Summary

This forensic audit reconstructs the operational, software, and scientific state of the **PumpGuard Edge** (codename **Argus**) undergraduate Final Year Project. 

The central research hypothesis is whether stochastic noise augmentation, domain-generalised representation learning, and post-training compression enable accurate, low-false-alarm acoustic anomaly detection under previously unseen industrial noise and domain shifts while executing within the memory, compute, and thermal limits of a low-cost ARM Single-Board Computer (e.g., Raspberry Pi 4).

### Key Audit Findings

1. **Software Rigour vs. Empirical Completion:**
   - The repository exhibits **exceptional software engineering discipline, cryptographic provenance tracking, and data-governance guards**. There are 331 passing automated tests (`pytest`) and an automated repository policy checker (`scripts/check_repository.py`) enforcing zero leakage across 395 candidate paths.
   - However, **software completion must not be conflated with completed research**. Several core algorithmic modules (`pretrained_embeddings.py` for B4, `domain_generalization.py` for Model P, `temporal_aggregation.py` for Group E, and `quantization_parity.py` for Group H) are fully implemented, zero-leakage guarded, and unit-tested on synthetic fixtures, but **have not yet been executed as multi-epoch empirical experiments on the full 14,700-window real MIMII DUE pump dataset**.

2. **Dataset & Zero-Leakage Data Governance:**
   - The primary dataset is **MIMII DUE Pump** (4,209 uncompressed 16 kHz mono WAV recordings; 1.35 GB extracted; Zenodo DOI: `10.5281/zenodo.4740355`). The environmental noise corpus is **DEMAND** (17 archive groups, 272 audio channels; Zenodo DOI: `10.5281/zenodo.1227121`).
   - The split protocol (`data/splits/mimii_due_pump_primary_v1.csv`) is cryptographically frozen and immutable.
   - **Zero-leakage enforcement is 100% intact**: Protected roles (`normal_validation_source` [300 recordings], `reserved_target_adaptation_normal` [9 recordings], `final_source_test` [360 recordings], and `final_target_test` [600 recordings]) have **never been accessed, read, fitted, or evaluated**. All development and threshold calibration to date is strictly confined to `model_train_source_normal` (2,700 recordings), `model_selection_source` (120 recordings), and `threshold_calibration_source` (120 recordings).

3. **Status of the Baseline Ladder (B0–B5):**
   - **B0 (Statistical Sanity):** Executed and evaluated. Energy deviation achieves ROC-AUC = 0.5181 (`model_selection_source`) and 0.4858 (`threshold_calibration_source`). Transparent 6-feature diagonal RMS achieves 0.6378 (`selection`) and 0.4847 (`calibration`).
   - **B1 (Handcrafted OCSVM):** Executed and evaluated. 166 features (log-mel mean/std, MFCC 0-12, transparent stats) with RBF One-Class SVM achieves ROC-AUC = 0.5947 (`selection`) and 0.5506 (`calibration`, 6 FP, 48 FN).
   - **B2 (166-Feature Ledoit-Wolf Mahalanobis):** Executed and evaluated. Squared Mahalanobis distance achieves ROC-AUC = 0.6306 (`selection`) and 0.5936 (`calibration`, pAUC@0.1 = 0.5073).
   - **B3 (Dense Feature Autoencoder):** Executed and evaluated. 166-64-16-64-166 architecture (23,606 params) achieves ROC-AUC = 0.6186 (`selection`) and 0.5544 (`calibration`). Retrospective error analysis (Day 20) proved B3 was not statistically superior to B1 or B2.
   - **B4 (Frozen Pretrained Acoustic Embeddings):** Implemented (`src/argus/models/pretrained_embeddings.py`) for YAMNet and PANNs CNN14-compact with zero trainable parameters and Ledoit-Wolf covariance scoring. Unit-tested on synthetic audio; **real MIMII DUE empirical evaluation has NOT been run yet**.
   - **B5 (Compact CNN Section Encoder):** Executed and evaluated across 3 paired random seeds (`22082026`, `22082027`, `22082028`). Baseline clean ROC-AUC = 0.6399 ± 0.0115 (`model_selection_source`, FPR = 0.0944).

4. **Status of Hypothesis H1 (Noise Robustness):**
   - Re-executed under Milestone 1.2 with the CV-01 window-metadata alignment fix.
   - Mild held-out DEMAND noise (`+12 dB` and `+6 dB`) does not collapse performance (both arms retain ROC-AUC ≈ 0.64–0.65).
   - Under heavy unseen noise (`0 dB` and `-6 dB`), the unaugmented Control model degrades severely in discrimination (ROC-AUC drops to 0.6054 and 0.5557) and suffers catastrophic false-alarm explosion (FPR explodes from 9.44% to 36.67% and 83.33%).
   - DEMAND-augmented training (Arm 2) **empirically supports Hypothesis H1 in the high-noise regime**: it improves ROC-AUC by **+4.28%** at `0 dB` (0.6313 vs 0.6054) and **+8.25%** at `-6 dB` (0.6016 vs 0.5557) while keeping the false-positive rate bounded at 8.33% and 10.56%.

5. **Status of Edge Deployment, Backend, and Monitoring UI:**
   - **Synthetic Profile Gate:** B5 passes all static flash (44.07 KiB < 128 KiB limit), peak activation RAM (148.5 KiB < 256 KiB limit), parameter count (45,131 < 100k limit), and MACs (7.82 MMACs < 50 MMAC limit) constraints.
   - **Quantization Parity:** Batch-norm folding and symmetric per-channel INT8 weight quantization are verified in-memory (`src/argus/edge/quantization_parity.py`), achieving >3.5× weight compression and ROC-AUC drift ≤ 0.02.
   - **Hardware Reality Check:** **Zero physical edge hardware measurements exist**. No Raspberry Pi 4 or ARM SBC has been benchmarked for physical latency or thermal throttling yet.
   - **Backend & UI Reality Check:** **Zero backend or dashboard code exists**. FastAPI, SQLite relational tables, and monitoring UI are planned for Phase 4 / Gate 4 (Feb–Mar 2027); no web frameworks are installed in the locked virtual environment.

---

## 2. Repository and Git State

- **Repository Root:** `D:\FYP\Argus`
- **Fallback Workspace (Unmodified):** `C:\Users\Habib\Documents\Argus`
- **Active Git Branch:** `main`
- **Current HEAD Commit:** `a473eca897e53be84dc661b137e04c949a3e9673`
- **Remote Tracking:** `origin/main` (`https://github.com/iam-habib-rehman12/ARGUS.git`)
- **Working Tree Cleanliness:** Clean (`git status` reports 0 untracked, 0 modified files).
- **Active Python Environment:** `D:\FYP\Argus\.venv`
  - Python version: `3.12.10` (64-bit Windows)
  - Core libraries: `torch==2.7.1+cpu`, `numpy==2.3.5`, `scikit-learn==1.9.0`, `scipy==1.18.1`, `joblib==1.5.3`, `pillow==12.3.0`, `pytest==8.4.2`
  - Deliberately absent libraries: `fastapi`, `uvicorn`, `onnx`, `onnxruntime`, `sqlalchemy`, `librosa`

### Recent Commit History (Last 10 Commits)
| Commit Hash | Commit Type | Subject |
|---|---|---|
| `a473eca` | `feat` | Implement Day 38 PSD Group B/C/E/H modules (temporal aggregation, gain variation, DG, INT8 parity) |
| `b0fa252` | `feat` | Complete Milestone 1.2 with aligned DEMAND B5 replay, score standardization, and B4 baseline |
| `4653f4e` | `feat` | Implement Milestone 1.1 with RTM, CV-01 index alignment, and unit tests |
| `8b22bd3` | `feat` | Implement Days 32-37 edge profiling, DUE-DEMAND augmentation, and Day 37 experiment |
| `13b21c4` | `docs` | Accept Day 31 committed synthetic replay |
| `277681d` | `feat` | Integrate synthetic SNR augmentation with B5 smoke |
| `f932059` | `feat` | Day 30 validate split-safe synthetic SNR pipeline |
| `ad332ba` | `chore` | Day 29 review DEMAND admission prerequisites |
| `f840c0f` | `chore` | Accept Day 28 committed DEMAND audio audit |
| `1ec22ec` | `feat` | Day 28 audit governed DEMAND audio |

---

## 3. Actual Architecture and Directory Map

The codebase strictly follows a modern `src`-layout package structure:

```
D:\FYP\Argus\
├── configs/                       # Hash-pinned TOML experiment & model specifications
│   ├── augmentation/              # Noise pipeline smoke configurations (Days 25, 30)
│   ├── data/                      # Manifest, acquisition, and archive-role configs
│   ├── evaluation/                # Metrics, baseline uncertainty, and failure analysis configs
│   ├── experiments/               # Reproducible experiment configurations (B1–B5, DUE-DEMAND)
│   ├── leakage/                   # Cryptographic split leakage rules
│   ├── models/                    # Architecture definitions (OCSVM, Mahalanobis, AE, B5)
│   ├── preprocessing/             # Waveform, feature, and Day 21 logmel cache configs
│   ├── reproducibility/           # Clean replay checkpoint configurations (Day 14)
│   └── splits/                    # Primary split generation configurations
├── data/
│   ├── manifests/                 # Audit receipts, acquisition JSONs, audio audit CSVs
│   ├── raw/
│   │   ├── archives/              # dev_data_pump.zip (1.08 GB, Zenodo receipt-pinned)
│   │   ├── mimii_due/pump/pump/   # 4,209 uncompressed 16kHz mono WAV files
│   │   └── noise/demand/          # 17 DEMAND noise archives (272 channels extracted)
│   └── splits/
│       ├── mimii_due_pump_primary_v1.csv         # 4,209 recording split assignments
│       ├── mimii_due_pump_primary_v1.leakage.json # Zero-leakage verification record
│       └── mimii_due_pump_primary_v1.meta.json    # Cryptographic split metadata
├── docs/                          # Comprehensive governance documents & review logs
│   ├── charter/                   # Signed Project Charter v1.0 PDF
│   ├── decisions/                 # Architectural Decision Records (ADR-001 through ADR-008)
│   ├── submissions/               # Department proposal proforma submission record
│   ├── day1_review.md ... day38_review.md # Daily experimental reviews
│   ├── project_specification.md   # Authoritative PSD v2.1 contract (DGNR-AAD-PSD-001)
│   └── requirements_traceability_matrix.md # Full RTM linking PSD to code
├── outputs/ (Git-ignored)         # Large binary artifacts, caches, and inspectable files
│   ├── experiments/               # Day 12 OCSVM models (section_00..02.joblib) & features
│   └── representations/           # Day 21 log-mel cache: logmel_float32.npy (745 MB)
├── project/
│   └── issues.json                # Authoritative local issue tracker (ARGUS-001 to ARGUS-043)
├── results/                       # Tracked, lightweight experiment receipts & metrics
│   ├── baselines/                 # B0, B1, B2, B3, B5 point estimates & comparisons
│   ├── checkpoints/               # Replays, provenance logs, Day 37 DUE-DEMAND report
│   └── diagnostics/               # Section 02 distributions, failure audits, SVG plots
├── scripts/                       # Executable CLI drivers for all experimental milestones
├── src/argus/                     # Production Python package
│   ├── audio/                     # Waveform loading, SNR mixing, DUE-DEMAND dataset
│   ├── data/                      # Manifest parsing, audio audit, leakage verification
│   ├── edge/                      # In-memory profiling, BN-folding, INT8 quantization
│   ├── evaluation/                # DCASE metrics, score standardization, temporal aggregation
│   ├── features/                  # FFT log-mel filterbanks, memmapped cache builder
│   ├── governance/                # Reproducibility verification, repository policy check
│   └── models/                    # B0–B5 models, Ledoit-Wolf, domain generalisation
└── tests/                         # 331 unit, integration, smoke, and governance tests
```

---

## 4. Chronological Development History

| Day / Period | Intended Objective | Actual Code Changes | Tests Performed | Experiments Performed | Key Evidence | Confidence |
|---|---|---|---|---|---|---|
| **Day 1** (2026-08-17) | Governance freeze | Project charter, decision log, smoke tests | `test_repository_smoke.py` | None (Governance only) | `docs/charter/Argus_Project_Charter_v1.0.pdf` | High |
| **Days 2–4** (2026-08-17–18) | Dataset record & manifest | Dataset acquisition, manifest builder | Manifest parsing tests | `dev_data_pump.zip` Zenodo download | `data/manifests/mimii_due_pump_acquisition.json` | High |
| **Day 5** (2026-08-20) | Audio audit | PCM WAV header & clipping audit | `test_audio_audit.py` | 4,209 audio files audited | `data/manifests/mimii_due_pump_audio_audit_v1.csv` | High |
| **Day 6** (2026-08-23) | Grouped split v1 | Recording-level immutable split | `test_split_protocol.py` | Split v1 generated | `data/splits/mimii_due_pump_primary_v1.csv` | High |
| **Day 7** (2026-08-23) | Zero-leakage guard | Role permission matrix, hash overlap | `test_leakage_guard.py` | Leakage audit executed | `data/splits/mimii_due_pump_primary_v1.leakage.json` | High |
| **Days 8–10** (2026-08-24) | Preprocessing & features | 2s windows, 64-mel filterbank, MFCCs | `test_waveform.py`, `test_logmel.py` | 30-window feature smoke | `data/manifests/mimii_due_pump_feature_smoke_v1.csv` | High |
| **Day 11** (2026-08-24) | Evaluation metrics | DCASE ROC-AUC, pAUC@0.1, thresholding | `test_metrics.py` | Synthetic known-answer tests | `configs/evaluation/synthetic_metrics_v1.toml` | High |
| **Days 12–13** (2026-08-24) | Baseline B1 (OCSVM) | Section RBF OCSVM over 166 features | `test_ocsvm.py` | Fitted on 2,700 training normals | `results/baselines/day12_ocsvm_development_v1/` | High |
| **Day 14** (2026-08-24) | Clean replay checkpoint | Clean checkout replay validation | `test_reproducibility.py` | Days 1–13 replayed from git commit | `results/checkpoints/day14_reproducibility_v1/` | High |
| **Day 15** (2026-08-24) | Baseline B0 (Sanity) | RMS energy deviation, 6-feature RMS | `test_statistical_sanity.py` | Evaluated on source selection | `results/baselines/day15_statistical_sanity_v1/` | High |
| **Day 16** (2026-08-24) | Baseline B2 (Mahalanobis) | 166-feature Ledoit-Wolf covariance | `test_mahalanobis.py` | Evaluated on source selection | `results/baselines/day16_mahalanobis_development_v1/` | High |
| **Day 17** (2026-08-24) | Baseline uncertainty | 5,000 paired recording bootstraps | `test_baseline_uncertainty.py` | Bootstrapped B0/B1/B2 CIs | `results/baselines/day17_baseline_uncertainty_v1/` | High |
| **Days 18–19** (2026-08-24) | Baseline B3 (Autoencoder) | 166-64-16-64-166 Dense Autoencoder | `test_autoencoder.py` | 50 epochs on 2,700 normals | `results/baselines/day19_autoencoder_development_v1/` | High |
| **Day 20** (2026-08-24) | B3 failure analysis | Residual diagnostic, paired intervals | `test_autoencoder_failure.py` | Residual error audit | `results/diagnostics/day20_b3_failure_analysis_v1/` | High |
| **Day 21** (2026-08-24) | 2D log-mel cache | 14,700-window memory-mappable cache | `test_logmel_cache.py` | 745 MB binary cache built | `results/checkpoints/day21_logmel_cache_v1/` | High |
| **Days 22–23** (2026-08-25) | Baseline B5 (Compact CNN) | 45k-param Depthwise-Separable CNN | `test_compact_cnn.py` | 12 epochs on Day 21 cache (Seed 22082026) | `results/baselines/day23_compact_cnn_development_v1/` | High |
| **Day 24** (2026-08-25) | B5 uncertainty audit | 5,000 paired bootstraps B5 vs B1–B3 | `test_compact_cnn_uncertainty.py`| Bootstrapped B5 intervals | `results/diagnostics/day24_b5_uncertainty_failure_v1/` | High |
| **Days 25–29** (2026-08-25–10-03)| DEMAND noise governance | DEMAND 17-archive acquisition & audit | `test_noise_acquisition.py`, `test_noise_admission.py` | 272 noise channels verified | `data/manifests/demand_noise_audio_audit_v1.csv` | High |
| **Days 30–31** (2026-10-03) | Synthetic noise smoke | SNR mixing with B5 synthetic training | `test_augmentation_pipeline.py`, `test_augmented_b5_smoke.py` | Synthetic fixture mixing | `results/checkpoints/day31_synthetic_augmented_b5_v1/` | High |
| **Days 32–36** (2026-10-04) | ADR-008 & DUE-DEMAND adapter | `DueDemandTrainingDataset`, provider | `test_due_demand_augmentation.py`| Preflight join & role checks | `docs/day36_review.md`, ADR-008 | High |
| **Day 37** (2026-10-12) | DUE-DEMAND B5 Experiment | 3-seed paired experiment (Control vs Augmented) | `test_due_demand_b5.py` | 3 seeds × 2 arms × 5 SNR levels | `results/checkpoints/day37_due_demand_b5_v1/` | High |
| **Milestone 1.1** (2026-10-19) | CV-01 window alignment fix | Fixed unsorted window indexing bug | Regression tests in `test_due_demand_b5.py` | Verified bijective window mapping | Commit `4653f4e` | High |
| **Milestone 1.2** (2026-10-19) | Aligned replay, Standardization, B4 | Re-ran 3-seed B5; built `score_standardization.py` & `pretrained_embeddings.py` | `test_score_standardization.py`, `test_pretrained_embeddings.py` | Full 3-seed re-evaluation | Commit `b0fa252` | High |
| **Day 38** (2026-10-20) | Modular PSD extensions | Built `temporal_aggregation.py`, `domain_generalization.py`, `quantization_parity.py` | Unit tests for all 3 modules | Synthetic fixture parity | Commit `a473eca` | High |

---

## 5. Module-by-Module Status Matrix

*Status Vocabulary:* `PLANNED`, `IMPLEMENTED`, `UNIT-TESTED`, `INTEGRATION-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED`, `REPRODUCED`, `EDGE-VERIFIED`, `BLOCKED`, `UNVERIFIED`.

| Capability / Module | Code Location | Test Coverage | Actual Experiment Executed | Primary Evidence File | Current Status | Missing Proof / Gap | Next Immediate Action |
|---|---|---|---|---|---|---|---|
| **Audio Manifest & Split** | `src/argus/data/manifest.py`, `src/argus/data/split.py` | `tests/data/test_manifest.py`, `tests/leakage/test_split_protocol.py` | Split v1 generated on all 4,209 files | `data/splits/mimii_due_pump_primary_v1.csv` | `IMPLEMENTED`, `UNIT-TESTED`, `INTEGRATION-TESTED`, `REPRODUCED` | Physical recording sessions remain unrecorded in raw Zenodo metadata | Maintain frozen split v1 |
| **Audio Audit** | `src/argus/data/audio_audit.py` | `tests/data/test_audio_audit.py` | Decoded all 4,209 WAV files | `data/manifests/mimii_due_pump_audio_audit_v1.csv` | `IMPLEMENTED`, `UNIT-TESTED`, `EMPIRICALLY-EVALUATED` | None (Audit passed with 0 clipping, valid durations) | Complete |
| **Log-Mel Extraction & Cache** | `src/argus/features/logmel.py`, `logmel_cache.py` | `tests/features/test_logmel.py`, `test_logmel_cache.py` | Built 14,700-window development cache | `outputs/representations/day21_logmel_cache_v1/logmel_float32.npy` | `IMPLEMENTED`, `UNIT-TESTED`, `INTEGRATION-TESTED`, `REPRODUCED` | None (Exact bitwise parity verified) | Maintained in `outputs/` |
| **Baseline B0 (Sanity)** | `src/argus/models/statistical_sanity.py` | `tests/models/test_statistical_sanity.py` | Evaluated on source selection & calibration | `results/baselines/day15_statistical_sanity_v1/report.json` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED` | None | Frozen baseline |
| **Baseline B1 (OCSVM)** | `src/argus/models/ocsvm.py` | `tests/models/test_ocsvm.py` | Fitted on 2,700 training normals | `results/baselines/day13_ocsvm_evaluation_v1/report.json` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED` | Weak operating recall (0.20 on calibration) | Frozen baseline |
| **Baseline B2 (Mahalanobis)** | `src/argus/models/mahalanobis.py` | `tests/models/test_mahalanobis.py` | Fitted Ledoit-Wolf on 166 features | `results/baselines/day16_mahalanobis_development_v1/report.json` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED` | Section 02 calibration recall collapses to 0.0 | Frozen baseline |
| **Baseline B3 (Autoencoder)** | `src/argus/models/autoencoder.py` | `tests/models/test_autoencoder.py` | Trained 50 epochs on 2,700 normals | `results/baselines/day19_autoencoder_development_v1/report.json` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED` | No statistical advantage over B1/B2 in paired bootstrap | Frozen baseline |
| **Baseline B4 (Pretrained)** | `src/argus/models/pretrained_embeddings.py` | `tests/models/test_pretrained_embeddings.py` | Synthetic 16kHz audio fixture tests | `src/argus/models/pretrained_embeddings.py` | `IMPLEMENTED`, `UNIT-TESTED` | **Not executed on real MIMII DUE audio** | Run offline extraction & scoring on development cache |
| **Baseline B5 (Compact CNN)** | `src/argus/models/compact_cnn.py`, `due_demand_b5.py` | `tests/models/test_compact_cnn.py`, `test_due_demand_b5.py` | 3 seeds trained on real 14,700 windows | `results/checkpoints/day37_due_demand_b5_v1/report.json` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED`, `REPRODUCED` | Inter-section scale disparity blinds Section 02 | Pair with score standardizer |
| **DEMAND Augmentation** | `src/argus/audio/due_demand_augmentation.py` | `tests/audio/test_due_demand_augmentation.py` | 3 seeds paired run with 10 DEMAND archives | `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | `IMPLEMENTED`, `UNIT-TESTED`, `EXPERIMENT-RUN`, `EMPIRICALLY-EVALUATED` | Step 4 (Noise+Gain) tested on synthetic fixtures only | Evaluate Step 4 on B5 training |
| **Score Standardization** | `src/argus/evaluation/score_standardization.py` | `tests/evaluation/test_score_standardization.py` | Evaluated on Seed 22082026 real B5 scores | `src/argus/evaluation/score_standardization.py` | `IMPLEMENTED`, `UNIT-TESTED`, `EMPIRICALLY-EVALUATED` | Needs integration into 3-seed summary tables | Add standardizer to standard scoring driver |
| **Temporal Aggregation** | `src/argus/evaluation/temporal_aggregation.py` | `tests/evaluation/test_temporal_aggregation.py` | Evaluated on synthetic multi-window fixtures | `src/argus/evaluation/temporal_aggregation.py` | `IMPLEMENTED`, `UNIT-TESTED` | **Not evaluated across 3 seeds of real B5 windows** | Run 18-cell Group D×E grid on Day 37 scores |
| **Domain Generalisation (Model P)** | `src/argus/models/domain_generalization.py` | `tests/models/test_domain_generalization.py` | Synthetic cluster tightening tests | `src/argus/models/domain_generalization.py` | `IMPLEMENTED`, `UNIT-TESTED` | **Not integrated into a multi-epoch training script** | Build training driver for Model P |
| **Quantization & Parity** | `src/argus/edge/quantization_parity.py` | `tests/models/test_quantization_parity.py` | In-memory BN-folding & INT8 weight simulation | `src/argus/edge/quantization_parity.py` | `IMPLEMENTED`, `UNIT-TESTED` | **Zero physical hardware measurements** | Benchmark on physical Raspberry Pi 4 |
| **Synthetic Edge Profiling Gate** | `src/argus/edge/profiling.py` | `tests/models/test_edge_profiling.py` | Profiled B5 on synthetic tensor | `docs/day34_review.md` | `IMPLEMENTED`, `UNIT-TESTED`, `INTEGRATION-TESTED` | Synthetic tensor profile only; not actual latency | Gate passed for static memory envelope |
| **FastAPI Backend & Monitoring DB** | None | None | None | None | `PLANNED` | **No code exists** | Scheduled for Month 5 (Phase 4 / Gate 4) |
| **Monitoring Dashboard UI** | None | None | None | None | `PLANNED` | **No code exists** | Scheduled for Month 5 (Phase 4 / Gate 4) |

---

## 6. Dataset and Split Audit

### A. MIMII DUE Pump Dataset
- **Published Reference:** DCASE 2021 Task 2 Development Dataset (Pump). Zenodo DOI: `10.5281/zenodo.4740355` / `10.5281/zenodo.4562016`.
- **Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).
- **Physical Machine Coverage:** Pump machine type across three physical sections: `section_00`, `section_01`, `section_02`.
- **Files Present on Disk:** Exactly 4,209 WAV files located at `data/raw/mimii_due/pump/pump/` (100% extracted, verified, and matching Zenodo receipt `data/manifests/mimii_due_pump_acquisition.json` with archive MD5 `8c7090f0974336404070315a1e1445f4` and SHA-256 `2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177`).
- **Decoded Properties:** 16,000 Hz sample rate, mono (1 channel), 16-bit linear PCM (`PCM_S16LE`), 10.0 seconds nominal duration (160,000 samples).
- **Exact Duplicate Audit:** 0 exact duplicate byte hashes observed across all 4,209 files.
- **Lineage Limitation:** Parent-recording session identities were not published in the official DCASE challenge metadata; all rows explicitly track `parent_recording_lineage: unknown` to prevent fabricated independence claims.

### B. Immutable Split Governance (`data/splits/mimii_due_pump_primary_v1.csv`)
The 4,209 recordings are divided deterministically by recording ID hash ordering within each section and condition:
- `model_train_source_normal`: **2,700 recordings** (900 per section; 13,500 2s windows). Permitted for model training, feature normalization, and covariance reference fitting.
- `model_selection_source`: **120 recordings** (40 per section: 20 normal, 20 anomaly; 600 windows). Permitted for model ranking and validation.
- `threshold_calibration_source`: **120 recordings** (40 per section: 20 normal, 20 anomaly; 600 windows). Permitted for threshold calibration on the 60 normal files.
- `normal_validation_source`: **300 recordings** (100 per section). **Strictly held out / protected**.
- `reserved_target_adaptation_normal`: **9 recordings** (3 per section). **Strictly held out / protected**.
- `final_source_test`: **360 recordings** (120 per section: 60 normal, 60 anomaly). **Strictly protected final test**.
- `final_target_test`: **600 recordings** (200 per section: 100 normal, 100 anomaly). **Strictly protected final test**.

### C. Environmental Noise Dataset (DEMAND)
- **Published Reference:** Diverse Environments Multi-channel Acoustic Noise Database (DEMAND). Zenodo DOI: `10.5281/zenodo.1227121`.
- **Licence:** Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0).
- **Files Present on Disk:** All 17 archive groups downloaded and extracted at `data/raw/noise/demand/extracted/` (272 16kHz mono WAV channels; 300.0 seconds duration each).
- **Disjoint Archive-Level Splitting:**
  - **10 Training Archive Groups:** `DKITCHEN`, `DLIVING`, `NFIELD`, `NPARK`, `NRIVER`, `OHALLWAY`, `OMEETING`, `OOFFICE`, `PBIKE`, `PSTATION` (160 channels).
  - **7 Held-Out Evaluation Archive Groups:** `SCAFE`, `SRESTAUR`, `SPSQUARE`, `STRAFFIC`, `TBUS`, `TCAR`, `TMETRO` (112 channels).
  - Training and evaluation noise pools share **zero** archive groups, guaranteeing that evaluation noise represents genuinely unseen acoustic environments.

---

## 7. Baseline Model Audit

All baseline results below are extracted directly from committed, hash-verified report JSONs and comparison CSVs on `model_selection_source` (120 recordings, 60 normal / 60 anomaly) and `threshold_calibration_source` (120 recordings, 60 normal / 60 anomaly):

### Summary Comparison Table (Overall Across Sections 00, 01, 02)

| Baseline ID | Architecture & Scoring Method | Parameter Count | Selection ROC-AUC | Selection pAUC@0.1 | Selection Recall | Selection FPR | Calibration ROC-AUC | Calibration Recall | Calibration FPR | Evidence Receipt |
|---|---|---|---|---|---|---|---|---|---|---|
| **B0 (Energy)** | Absolute Robust $z$-Score of Frame RMS | 0 | 0.5181 | 0.5439 | 0.1500 | 0.0667 | 0.4858 | 0.0833 | 0.1000 | `results/baselines/day15_statistical_sanity_v1/report.json` |
| **B0 (Stats)** | 6-Feature Diagonal Standardized Distance | 0 | **0.6378** | 0.5702 | 0.2667 | 0.1000 | 0.4847 | 0.1333 | 0.1000 | `results/baselines/day15_statistical_sanity_v1/report.json` |
| **B1 (OCSVM)** | Section RBF One-Class SVM on 166 features | N/A (Non-param) | 0.5947 | 0.5819 | 0.2333 | **0.0333** | 0.5506 | 0.2000 | 0.1000 | `results/baselines/day13_ocsvm_evaluation_v1/report.json` |
| **B2 (Mahalanobis)**| 166-Feature Ledoit-Wolf Shrinkage Covariance | 0 (Covariance) | 0.6306 | 0.5482 | 0.1833 | 0.0833 | **0.5936** | 0.1167 | 0.1000 | `results/baselines/day16_mahalanobis_development_v1/report.json` |
| **B3 (Autoencoder)**| 166-64-16-64-166 Dense Autoencoder MSE | 23,606 | 0.6186 | 0.5102 | 0.1500 | 0.0833 | 0.5544 | 0.0667 | 0.1000 | `results/baselines/day19_autoencoder_development_v1/report.json` |
| **B4 (Pretrained)** | Frozen YAMNet / PANNs + Ledoit-Wolf | Frozen | *Unrun* | *Unrun* | *Unrun* | *Unrun* | *Unrun* | *Unrun* | *Unrun* | `src/argus/models/pretrained_embeddings.py` (No empirical run) |
| **B5 (Compact CNN)**| 45k-param Depthwise CNN + Ledoit-Wolf | 45,131 | 0.6292 | **0.5863** | **0.2833** | 0.0667 | 0.5611 | 0.1000 | 0.1000 | `results/baselines/day23_compact_cnn_development_v1/report.json` |

### Critical Observations on Baselines
1. **The Inconclusive Uncertainty Paradox (Day 17 & Day 24):** In 5,000-replicate paired recording bootstrap audits, all 95% confidence intervals for paired differences between B5, B3, B2, and B1 cross zero. Point estimates vary between 0.59 and 0.63, but **no baseline demonstrates statistically significant superiority over the others on the limited development set**.
2. **Autoencoder Failure Mode (Day 20):** B3 does not outperform simple linear shrinkage covariance (B2). On 95 of 166 features, B3 reconstructed anomalous inputs with *lower* error than normal inputs because broadband pump noise passed easily through the bottleneck.
3. **Section 02 Calibration Failure:** All baselines suffer severe recall collapse on Section 02 under global thresholding (Recall ≤ 0.10), proving that inter-section acoustic variance blinds unstandardized global thresholds.

---

## 8. Noise Robustness Audit

### A. The CV-01 Window-Alignment Bug & Resolution
In the initial Day 37 run, an apparent collapse of ROC-AUC to chance level (0.5007) was reported at `+12 dB` SNR. Forensic code audit of `src/argus/models/due_demand_b5.py` revealed that `_build_noisy_selection_SplitLogMelCache` iterated over `manifest.load_split_records` without ordering by `(recording_id, window_index)`, scrambling the window alignment relative to the clean cache. Milestone 1.1 patched this bug with bijective window-id verification.

### B. Corrected 3-Seed Empirical DEMAND Degradation Ladder
Measured across seeds `22082026`, `22082027`, and `22082028` on `model_selection_source` (overall):

| Evaluation Condition | SNR (dB) | Arm 1: Control Mean ROC-AUC | Arm 1: Control Mean FPR | Arm 2: DEMAND-Augmented ROC-AUC | Arm 2: Augmented Mean FPR | $\Delta$ ROC-AUC | Relative Gain | Hypothesis H1 Verdict |
|---|---|---|---|---|---|---|---|---|
| **Clean Development** | None | 0.6399 ± 0.0115 | 0.0944 | **0.6476 ± 0.0097** | 0.1278 | +0.0077 | +1.20% | Positive on Section 01 (+7.75%) |
| **Held-Out DEMAND** | +12 dB | **0.6484 ± 0.0109** | 0.0889 | 0.6422 ± 0.0055 | 0.1389 | -0.0062 | -0.96% | Inconclusive / Neutral |
| **Held-Out DEMAND** | +6 dB | **0.6528 ± 0.0033** | 0.1056 | 0.6513 ± 0.0142 | 0.0833 | -0.0015 | -0.23% | Inconclusive / Neutral |
| **Held-Out DEMAND** | 0 dB | 0.6054 ± 0.0295 | 0.3667 | **0.6313 ± 0.0129** | **0.0833** | **+0.0259** | **+4.28%** | **Supported** (FPR contained) |
| **Held-Out DEMAND** | -6 dB | 0.5557 ± 0.0377 | 0.8333 | **0.6016 ± 0.0153** | **0.1056** | **+0.0458** | **+8.25%** | **Supported** (Prevents FPR explosion) |

### Scientific Verdict on Hypothesis H1
- Under mild ambient noise (`+12 dB` and `+6 dB`), unaugmented B5 is already inherently robust; noise augmentation provides no statistical benefit.
- Under severe ambient noise (`0 dB` and `-6 dB`), the unaugmented model experiences severe metric degradation and **catastrophic false-alarm explosion** (FPR reaches 83.33% at -6 dB).
- **DEMAND-augmented training successfully prevents false-alarm explosion**, maintaining the operating false positive rate near the 10% target (10.56%) while achieving an **+8.25% relative improvement in ROC-AUC**.

---

## 9. Domain Generalisation Audit

### A. Current Implementation State
- Module [`src/argus/models/domain_generalization.py`](file:///D:/FYP/Argus/src/argus/models/domain_generalization.py) contains:
  1. [`SectionBalancedBatchSampler`](file:///D:/FYP/Argus/src/argus/models/domain_generalization.py#L75-L198): Deterministic epoch-seeded sampler enforcing exact 1:1:1 representation of sections `00`, `01`, `02` per mini-batch ($16 \times 3 = 48$ samples), strictly validated against `model_train_source_normal` provenance.
  2. [`SectionCenterCompactnessLoss`](file:///D:/FYP/Argus/src/argus/models/domain_generalization.py#L201-L276): Learnable L2-normalized section centroids penalizing intra-section normal dispersion:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{center}} \frac{1}{B}\sum_{i=1}^B \lVert z_i - c_{y_i} \rVert_2^2$$
- Unit tests (`tests/models/test_domain_generalization.py`) pass cleanly and verify gradient flow and cluster tightening on synthetic data.

### B. What Has NOT Been Done (Critical Research Gap)
- **Model P has NOT been trained on real MIMII DUE audio.** The training script `scripts/run_due_demand_b5_experiment.py` currently trains standard B5 without domain-balanced sampling or center compactness loss.
- **Source-to-Target generalisation has NOT been evaluated.** Because target audio is strictly sealed in `final_target_test` (600 recordings) and `reserved_target_adaptation_normal` (9 recordings), domain generalization cannot be measured on target machines until Gate 6.

---

## 10. Temporal Aggregation and Scoring Audit

### A. Per-Section Score Standardization (`src/argus/evaluation/score_standardization.py`)
Fitted strictly on 2,700 `model_train_source_normal` recording scores (900 per section) with $\epsilon = 10^{-8}$ floor protection:
- **Section 00 Normal Scores:** $\mu = 40.30, \sigma = 20.13 \mid \text{Median} = 36.38, \text{IQR} = 21.75$
- **Section 01 Normal Scores:** $\mu = 39.30, \sigma = 23.09 \mid \text{Median} = 34.49, \text{IQR} = 20.23$
- **Section 02 Normal Scores:** $\mu = 39.78, \sigma = 21.12 \mid \text{Median} = 34.61, \text{IQR} = 22.74$

**Empirical Impact on Seed 22082026 Clean B5:**
- **Unstandardized Global Threshold ($\tau = 120.03$):** Pooled ROC-AUC = 0.6292, Recall = 0.2833, F1 = 0.4198. Section 01 selection recall collapses to 0.0500. Calibration Section 01 and Section 02 recall collapses to 0.0000.
- **Method A ($z$-score, $\tau = 1.6682$):** Pooled selection ROC-AUC improves to **0.6394 (+1.02%)**, overall recall rises to **0.3500 (+23.5%)**, F1 rises to **0.4773 (+13.7%)**, and Section 01 selection recall increases 6× (**0.0500 → 0.3000**).
- **Method B (Robust IQR, $\tau = 1.3422$):** Pooled selection ROC-AUC improves to **0.6408 (+1.16%)**, overall recall rises to **0.3333**, F1 rises to **0.4651**, and **every single section (00, 01, 02) achieves an identical 0.1000 (10.0%) FPR**.

### B. Temporal Window Aggregation (`src/argus/evaluation/temporal_aggregation.py`)
- Implemented 6 deterministic window reduction rules across the $K=5$ 2-second windows per recording: `mean`, `max`, `top_2_mean`, `top_3_mean`, `percentile_80`, and `trimmed_mean`.
- Unit tests verify that on transient/impulsive single-window faults, `max` and `top_2_mean` paired with IQR standardization strictly outperform arithmetic `mean` pooling.
- **Empirical Gap:** The full 18-cell Group D $\times$ Group E grid has not yet been executed across all 3 seeds of real B5 windows.

---

## 11. Quantisation and Edge-Readiness Audit

### A. Architectural & Synthetic Envelope (PASS)
Evaluated via `src/argus/edge/profiling.py` against PSD §35 embedded hardware limits:
- **Total Parameters:** 45,131 (Budget: 100,000) — **PASS**
- **INT8 Flash Size:** 44.07 KiB (Budget: 128 KiB) — **PASS**
- **INT8 Peak Activation RAM (Arena):** 148.50 KiB (Budget: 256 KiB) — **PASS**
- **Multiply-Accumulate Operations (MACs):** 7,825,408 (Budget: 50 MMACs) — **PASS**
- **Operator Compatibility:** All layers (Conv2d, BatchNorm2d, ReLU6, DepthwiseSeparable, AdaptiveAvgPool2d, Linear) are supported standard embedded INT8 operators.

### B. Numerical Parity Audit (`src/argus/edge/quantization_parity.py`)
- **BatchNorm Folding:** All 13 `(Conv2d, BatchNorm2d)` pairs across `stem` and `DepthwiseSeparableBlock` layers are analytically folded with `max_abs_error < 1e-4` and `cosine_similarity > 0.99999`.
- **Per-Channel INT8 Quantization:** Compresses weight storage from 180,524 B to ~49,000 B (**>3.5× compression**), maintains mean embedding cosine similarity **≥ 0.995**, and constrains ROC-AUC drift to **≤ 0.02**.
- **In-Memory Trace Serialization:** TorchScript graph trace serializes in memory via `io.BytesIO()`, ensuring zero binary `.pt` or `.onnx` files are written to disk.

### C. Physical Hardware Reality Gap
- **No hardware latency measurements exist.** No Raspberry Pi 4, Pi Zero, or Cortex-M board has executed inference. All profiling to date is analytical or synthetic tensor profiling on an x86 Windows host.

---

## 12. Backend and Dashboard Audit

| Component | Target Path | Planned Capability | Actual State | Code Present? | Tests Present? |
|---|---|---|---|---|---|
| **Audio Ingestion API** | `src/argus/api/server.py` | FastAPI endpoints for audio upload | **NOT IMPLEMENTED** | No | None |
| **Relational Storage** | `src/argus/api/database.py` | SQLite schema (`Device`, `Score`, `Event`) | **NOT IMPLEMENTED** | No | None |
| **Edge Syncer** | `src/argus/edge/syncer.py` | Offline SQLite buffer with retry | **NOT IMPLEMENTED** | No | None |
| **Monitoring Dashboard** | `src/argus/dashboard/` | Web UI showing score timeline & alerts | **NOT IMPLEMENTED** | No | None |

*Audit Ruling:* These components are officially planned for Phase 4 / Gate 4 (February–March 2027) per PSD §27 and ADR-002 ("No dashboard in Month 1"). Their absence is **methodologically appropriate and expected** at this research-hardening stage.

---

## 13. Test and Reproducibility Audit

### A. Test Execution Evidence
- **Execution Command:** `D:\FYP\Argus\.venv\Scripts\python.exe -m pytest`
- **Measured Result:** **331 passed, 2 warnings in 110.39s** (100% pass rate).
- **Test Distribution:**
  - `tests/audio/`: 53 tests (waveform, augmentation, noise lineage, visualization)
  - `tests/data/`: 56 tests (acquisition, manifests, audio audit, noise admission)
  - `tests/leakage/`: 22 tests (split boundaries, checksum overlap, role permissions)
  - `tests/governance/`: 20 tests (reproducibility, repository policy, data protection)
  - `tests/models/`: 89 tests (B0–B5 models, pretrained embeddings, DG, INT8 parity, edge profiling)
  - `tests/evaluation/`: 57 tests (DCASE metrics, score standardization, temporal aggregation, uncertainty)
  - `tests/test_repository_smoke.py`: 34 comprehensive historical regression tests

### B. Repository Governance Policy Check
- **Execution Command:** `D:\FYP\Argus\.venv\Scripts\python.exe scripts/check_repository.py`
- **Measured Result:** `repository policy: PASS (argus-repository-data-governance-v1; 395 tracked/untracked candidate paths checked)`.
- Verified that no binary models, unhashed datasets, credentials, or personal path strings (`C:\Users\`) exist in any tracked or configuration file.

---

## 14. Comprehensive Experiment Register

| Experiment ID | Date | Research Question | Model | Dataset / Split | Independent Variable | Evaluation Metrics (ROC-AUC / pAUC) | Reproducible? | Primary Limitation |
|---|---|---|---|---|---|---|---|---|
| `day11_synthetic_evaluation_v1` | 2026-08-24 | Does metric calculation match known answers? | Synthetic fixture | Synthetic known scores | Threshold calculation rule | ROC-AUC = 1.0, pAUC = 1.0 | Yes (Bit-for-bit) | Synthetic score fixture only |
| `day12_ocsvm_development_v1` | 2026-08-24 | Can OCSVM detect anomalies on 166 features? | B1 (RBF OCSVM) | MIMII DUE Primary v1 | $(\nu, \gamma)$ parameter grid | Selection: 0.5947 / 0.5819<br>Calibration: 0.5506 / 0.5249 | Yes (Committed seed) | Low recall (0.20 on calibration) |
| `day15_statistical_sanity_v1` | 2026-08-24 | Does simple energy baseline detect faults? | B0 (Energy & 6-stat) | MIMII DUE Primary v1 | Transparent statistics | Energy Selection: 0.5181 / 0.5439<br>6-Stat Selection: 0.6378 / 0.5702 | Yes (Committed seed) | Energy near chance (0.4858 on calibration) |
| `day16_mahalanobis_development_v1` | 2026-08-24 | Does feature covariance improve over OCSVM? | B2 (Ledoit-Wolf) | MIMII DUE Primary v1 | Shrinkage covariance | Selection: 0.6306 / 0.5482<br>Calibration: 0.5936 / 0.5073 | Yes (Committed seed) | Section 02 calibration recall = 0.0 |
| `day17_baseline_uncertainty_v1` | 2026-08-24 | Are B0/B2 differences over B1 significant? | B0, B1, B2 | MIMII DUE Primary v1 | 5,000 paired bootstraps | All 18 paired intervals cross zero | Yes (Committed seed) | Statistically inconclusive on dev data |
| `day19_autoencoder_development_v1` | 2026-08-24 | Does non-linear reconstruction beat B2? | B3 (Dense AE) | MIMII DUE Primary v1 | 50-epoch reconstruction | Selection: 0.6186 / 0.5102<br>Calibration: 0.5544 / 0.4927 | Yes (Committed seed) | No advantage over linear covariance |
| `day20_b3_failure_analysis_v1` | 2026-08-24 | Why does B3 fail on Section 02? | B3 diagnostic | MIMII DUE Primary v1 | Feature-level residuals | Section 02 misses 19/20 anomalies | Yes (Committed seed) | Broadband noise passes through AE |
| `day23_compact_cnn_development_v1` | 2026-08-25 | Can compact CNN learn section pretext? | B5 (Compact CNN) | MIMII DUE Primary v1 | 12 epochs on Day 21 cache | Selection: 0.6292 / 0.5863<br>Calibration: 0.5611 / 0.5234 | Yes (Committed seed) | Section 02 calibration recall = 0.10 |
| `day24_b5_uncertainty_failure_v1` | 2026-08-25 | Does B5 beat B1–B3 with statistical confidence?| B1, B2, B3, B5 | MIMII DUE Primary v1 | 5,000 paired bootstraps | All 18 paired intervals cross zero | Yes (Committed seed) | Statistically inconclusive on dev data |
| `day37_due_demand_b5_v1` (Aligned) | 2026-10-19 | Does DEMAND augmentation improve noise robustness?| B5 (Control vs Aug) | MIMII DUE + DEMAND | 3 seeds, discrete SNRs (+12 to -6 dB) | Clean: 0.6399 vs 0.6476 (+1.2%)<br>0 dB: 0.6054 vs 0.6313 (+4.3%)<br>-6 dB: 0.5557 vs 0.6016 (+8.3%) | Yes (Aligned replay) | Target machines strictly held out |

---

## 15. Research-Claim Verification Table

| Claim | What the Project Documents Claim | What the Evidence Actually Demonstrates | What the Evidence Does NOT Demonstrate | Needed Next Action | Confidence Level |
|---|---|---|---|---|---|
| **1. Classical baseline exists** | B1 (OCSVM) is a frozen, reproducible reference baseline. | Section-specific RBF OCSVMs were fitted on 2,700 normal recordings and evaluated on selection/calibration. | Does NOT demonstrate strong detection (calibration recall is only 0.20 with 48 false negatives). | Retain as weak classical reference. | **High** |
| **2. Autoencoder baseline exists** | B3 is a trained section autoencoder reference. | 23k-param AE was trained for 50 epochs; reconstructions and residuals are completely audited. | Does NOT demonstrate an advantage over linear Mahalanobis distance (intervals cross zero). | Retain as negative comparative evidence. | **High** |
| **3. Compact neural detector exists** | B5 is a compact 45k-param depthwise CNN anomaly detector. | B5 trains in 12 epochs, produces 128-d embeddings, and scores anomalies via Ledoit-Wolf distance. | Does NOT demonstrate superior accuracy over B2 without score standardization. | Combine B5 with section standardizer. | **High** |
| **4. Noise augmentation correctly implemented** | Deterministic SNR mixing and anti-clipping are implemented. | Mixing achieves exact requested SNR (< 1e-4 dB error) with peak ceiling ≤ 0.99 and full provenance. | Step 4 (Noise+Gain) is unit-tested but not yet trained on real B5. | Run B5 with Noise Ladder Step 4. | **High** |
| **5. Noise augmentation improves robustness** | Training with DEMAND noise improves anomaly detection under noise. | Arm 2 achieves +4.28% (0 dB) and +8.25% (-6 dB) ROC-AUC gain and prevents FPR explosion (10.56% vs 83.33%). | Does NOT provide benefit under mild noise (+12 dB / +6 dB). | Accept H1 as supported in severe noise regimes. | **High** |
| **6. Model generalises across domains** | Proposed Model P incorporates domain generalisation. | `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` are unit-tested. | **Does NOT demonstrate domain generalisation on real data** (target data remains sealed). | Run Model P on source development set. | **Low (Implemented only)** |
| **7. Temporal aggregation improves scoring** | Window-to-recording aggregation improves detection over mean. | `max` and `top_2_mean` outperform `mean` on synthetic single-window fault fixtures. | Has NOT been evaluated on real 14,700-window B5 development scores across 3 seeds. | Run 18-cell grid on Day 37 score tables. | **Medium (Synthetic only)** |
| **8. Quantisation preserves performance** | INT8 quantisation preserves ROC-AUC within 0.02. | In-memory BN-folding and per-channel INT8 quantization achieve ROC-AUC drift ≤ 0.02 on synthetic data. | Has NOT been evaluated on real test audio through an actual ONNX Runtime or TFLite engine. | Benchmark on physical ARM SBC. | **Medium (In-memory only)** |
| **9. Quantisation provides storage reduction** | INT8 quantisation reduces weight footprint by >3.5×. | Weights compress from 180.5 KiB to ~49 KiB (3.68× reduction) with full scale/bias accounting. | Does NOT account for runtime engine overhead or tensor arena buffers. | Profile static binary export size. | **High** |
| **10. System runs efficiently on edge** | Model satisfies edge constraints for Raspberry Pi. | Static parameter count, flash, RAM arena, and MACs pass the synthetic profile gate. | **Zero physical hardware measurements exist** (no Pi 4 latency or thermal testing). | Acquire Pi 4 and run hardware benchmark. | **Low (Synthetic only)** |
| **11. Complete monitoring pipeline works end-to-end** | Edge streaming, FastAPI backend, and dashboard monitor machines. | **Zero backend or dashboard code exists.** Planned for Phase 4 / Month 5. | Does NOT exist yet. | Implement Phase 4 in Feb–Mar 2027. | **No Evidence Found (Planned)** |
| **12. Defensible research contribution** | The project provides a publishable, defensible undergraduate thesis. | The rigorous negative baselines, noise degradation curves, and leakage audits are scientifically defensible. | Research cannot claim domain generalization until Gate 6 target evaluation is authorized. | Execute planned work packages. | **High** |

---

## 16. Dependency-Aware Remaining Work Breakdown

```
Phase 1: Research Hardening & Scoring Consolidation (Current)
   │
   ├── WP-1.1: Group D/E Scoring & Aggregation Ablation (Zero-retraining, Immediate)
   ├── WP-1.2: Baseline B4 Empirical Evaluation on MIMII DUE Audio
   └── WP-1.3: Noise Ladder Step 4 (Noise + Gain Variation) 3-Seed Replay
   │
Phase 2: Proposed Model P & Domain Generalisation (Month 2: Nov 2026)
   │
   ├── WP-2.1: Model P Training Driver (Balanced Sampling + Compactness Loss)
   └── WP-2.2: 3-Seed Paired Evaluation: Baseline B5 vs. Model P on Source Roles
   │
Phase 3: Embedded Compression & Hardware Benchmarking (Month 3: Dec 2026)
   │
   ├── WP-3.1: Portable ONNX FP32 & INT8 Export Engine
   └── WP-3.2: Physical ARM SBC (Raspberry Pi 4) Hardware Latency & Memory Benchmark
   │
Phase 4: Streaming & Edge Persistence Infrastructure (Month 4: Jan 2027)
   │
   ├── WP-4.1: Real-Time Audio Capture & Ring Buffer
   └── WP-4.2: Local Debounce Logic ($k$-of-$n$) & Offline SQLite Buffer
   │
Phase 5: Monitoring Service & Full System Integration (Month 5: Feb–Mar 2027)
   │
   ├── WP-5.1: FastAPI Ingestion Backend & Relational Database
   ├── WP-5.2: Lightweight Web Monitoring Dashboard
   └── WP-5.3: End-to-End System Demonstration
   │
Phase 6: Gate 6 Final Evaluation & Thesis Synthesis (April–May 2027)
   │
   ├── WP-6.1: Single Protected Final Test Run (Source & Target Test)
   └── WP-6.2: Final Thesis Figures, RTM Verification, and Defence
```

### Detailed Work Packages (Immediate Phases 1–3)

#### Work Package 1.1: Group D/E Scoring & Temporal Aggregation Ablation
- **Objective:** Evaluate the full 18-cell matrix (3 standardization modes × 6 aggregation rules) on real Day 37 B5 window scores to resolve Section 02 calibration collapse without retraining.
- **Scope:** Research (`ER-09`).
- **Current State:** Engine implemented (`src/argus/evaluation/temporal_aggregation.py`); unit-tested.
- **Dependencies:** Day 37 scores (`results/checkpoints/day37_due_demand_b5_v1/development_scores.csv`).
- **Exact Tasks:** Execute script evaluating all 18 cells across Seeds `22082026`, `22082027`, `22082028`; record CSV table and select best aggregation rule.
- **Estimated Effort:** 4 person-hours (Habib).

#### Work Package 1.2: Baseline B4 Empirical Evaluation on MIMII DUE Audio
- **Objective:** Run offline frozen embedding extraction and Ledoit-Wolf Mahalanobis scoring for Baseline B4 (YAMNet / PANNs CNN14-compact) on real development audio.
- **Scope:** Essential Research (`ER-06`).
- **Current State:** Architecture and scorer implemented (`src/argus/models/pretrained_embeddings.py`).
- **Dependencies:** Day 21 log-mel cache or raw 16kHz audio.
- **Exact Tasks:** Create `scripts/run_pretrained_baseline.py`, extract embeddings from 2,700 training normals, fit references, score selection/calibration, record `results/baselines/day39_pretrained_b4_v1/`.
- **Estimated Effort:** 8 person-hours (Habib).

#### Work Package 2.1: Proposed Model P Training Driver & 3-Seed Evaluation
- **Objective:** Integrate `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` into an executable training pipeline and evaluate against B5.
- **Scope:** Core Research Thesis Contribution (`ER-07`).
- **Current State:** Sampler and loss implemented (`src/argus/models/domain_generalization.py`); unit-tested.
- **Dependencies:** Day 21 log-mel cache and DEMAND noise pool.
- **Exact Tasks:** Create `scripts/run_model_p_experiment.py`, train across 3 paired seeds (`22082026`, `22082027`, `22082028`), evaluate on clean and noisy selection sets, report paired difference intervals.
- **Estimated Effort:** 16 person-hours (Habib).

#### Work Package 3.2: Physical ARM SBC Hardware Benchmarking
- **Objective:** Measure real inference latency, peak RAM, and thermal stability on actual low-cost edge hardware (Raspberry Pi 4 / 3B+).
- **Scope:** Essential Engineering (`ER-13`, `REQ-CST-01`).
- **Current State:** Synthetic edge profiling gate passed; physical hardware benchmarking pending.
- **Dependencies:** Hardware acquisition (Budget: PKR 25,000–35,000; Gate 4).
- **Exact Tasks:** Deploy INT8 model on Raspberry Pi 4 running Raspberry Pi OS Lite; stream audio; measure execution time per 2-second window over 1 continuous hour; log false alarms.
- **Estimated Effort:** 20 person-hours (Student 2 / Student 3).

---

## 17. Prioritised Unresolved Questions

1. **When will Baseline B4 be empirically evaluated on real MIMII DUE audio?**
   - *Why it matters:* PSD §17 requires B4 to complete the comparative baseline ladder (B0–B5).
   - *Current Evidence:* Code exists in `pretrained_embeddings.py` and passes unit tests, but no report exists in `results/`.
   - *Resolution:* Run `scripts/run_pretrained_baseline.py` on the development set.
   - *Blocker:* Blocks baseline ladder completion; does not block Model P.

2. **Does Proposed Model P improve acoustic feature compactness on real pump audio?**
   - *Why it matters:* Model P is the core proposed contribution of the FYP thesis.
   - *Current Evidence:* `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` pass synthetic unit tests.
   - *Resolution:* Train Model P on the 2,700 MIMII DUE training normals and evaluate on `model_selection_source`.
   - *Blocker:* Blocks the main research claim.

3. **Does temporal window aggregation (max / top-2) resolve transient anomaly blindness on real recordings?**
   - *Why it matters:* 10-second industrial pump faults are often brief; arithmetic mean dilutes transient spikes.
   - *Current Evidence:* `temporal_aggregation.py` is unit-tested and verified on synthetic fixtures.
   - *Resolution:* Run the 18-cell Group D×E grid on the existing Day 37 score table.
   - *Blocker:* No blocker (can be executed immediately in < 15 seconds).

4. **Will physical Raspberry Pi hardware be acquired within the approved budget?**
   - *Why it matters:* Thesis title explicitly specifies "Low-Cost Edge Machine Monitoring"; synthetic profiling is insufficient for final defence.
   - *Current Evidence:* Working envelope PKR 25,000–35,000 locked in `docs/project_specification.md` §35.
   - *Resolution:* Purchase Raspberry Pi 4 (2GB/4GB) or compatible Orange Pi / Radxa board during Gate 4.
   - *Blocker:* Blocks Phase 3 physical edge validation (December 2026).

5. **How will target-domain generalisation be demonstrated if target audio is sealed until Gate 6?**
   - *Why it matters:* Evaluating target audio early violates zero-leakage; withholding it entirely means Model P's DG efficacy is unproven until the end.
   - *Current Evidence:* ADR-003 and ADR-008 establish strict source-only development.
   - *Resolution:* Validate Model P on source-section shifts during development; execute a single authorized evaluation batch on `final_target_test` at Gate 6.
   - *Blocker:* Methodological constraint, not an error.

6. **What is the exact INT8 accuracy degradation on real MIMII DUE audio?**
   - *Why it matters:* PSD §25 requires INT8 metric drift ≤ 0.02.
   - *Current Evidence:* `quantization_parity.py` verifies ≤ 0.02 drift on synthetic data.
   - *Resolution:* Run `evaluate_fp32_int8_parity` on the actual Day 21 log-mel cache.
   - *Blocker:* Blocks Phase 3 compression closure.

7. **How will the three student team roles be distributed for university assessment?**
   - *Why it matters:* Department regulations require individual contributions and viva defense for all 3 members.
   - *Current Evidence:* `project/issues.json` flags `ARGUS-011` as `manual_supervisor_confirmation_required`.
   - *Resolution:* Assign Student 1 (Habib) to core ML/DSP; Student 2 to edge deployment/hardware benchmarking; Student 3 to FastAPI/monitoring dashboard.
   - *Blocker:* University administrative requirement.

8. **Can per-section score standardization be adopted as the default scoring pipeline?**
   - *Why it matters:* Section 02 calibration ROC-AUC collapsed below 0.5 under unstandardized scoring; IQR standardization restored it and balanced FPR to 10%.
   - *Current Evidence:* Demonstrated on Seed 22082026 in `docs/day37_review.md`.
   - *Resolution:* Update `scripts/run_due_demand_b5_experiment.py` to standardize scores before threshold fitting.
   - *Blocker:* Unblocks calibration collapse across all subsequent experiments.

9. **Does Noise Ladder Step 4 (Noise + Gain Variation) improve clean-source sensitivity?**
   - *Why it matters:* PSD §19 requires proving that noise augmentation does not harm clean-machine sensitivity.
   - *Current Evidence:* `apply_safe_gain_variation` is implemented and unit-tested; real B5 run pending.
   - *Resolution:* Run a 3-seed paired comparison of B5 with `gain_db_range=(-6.0, 6.0)`.
   - *Blocker:* Blocks Noise Ladder Step 4 closure.

10. **When should FastAPI and dashboard development begin?**
    - *Why it matters:* Product features must not divert engineering effort from research validation.
    - *Current Evidence:* ADR-002 explicitly deferred dashboard development until research gates pass.
    - *Resolution:* Begin backend/dashboard implementation strictly in February 2027 (Month 5 / Gate 4).
    - *Blocker:* Scope boundary, properly managed.

---

## 18. Immediate Recommended Next Actions

1. **Action 1 (Immediate, < 15 mins):** Execute the 18-cell Group D (standardization) × Group E (temporal aggregation) grid on the existing Day 37 B5 scores to confirm the optimal recording-level scoring rule.
2. **Action 2 (Immediate, < 2 hours):** Run Baseline B4 (`scripts/run_pretrained_baseline.py`) on the 2,700 real MIMII DUE training normals to generate the B4 benchmark report and complete the baseline ladder.
3. **Action 3 (Next Day, < 4 hours):** Construct the Model P training driver combining `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` with B5.
4. **Action 4 (This Week):** Execute the 3-seed paired Model P experiment to evaluate whether domain generalisation mechanisms improve clean and noisy anomaly detection over B5.
5. **Action 5 (Administrative):** Schedule a project supervisor meeting to confirm the three-student role division for `ARGUS-011`.

---

## 19. Evidence Inventory

Every finding in this audit is backed by the following verifiable repository files:
- **Specifications & Governance:**
  - `docs/project_specification.md` (PSD v2.1 contract)
  - `docs/requirements_traceability_matrix.md` (RTM v2.1)
  - `docs/decision_log.md` (Decisions D-001 through D-093)
  - `docs/definition_of_done.md` (Team delivery model)
  - `project/issues.json` (Issues ARGUS-001 through ARGUS-043)
- **Data Manifests & Split Receipts:**
  - `data/manifests/mimii_due_pump_acquisition.json` (Zenodo receipt)
  - `data/manifests/mimii_due_pump_audio_audit_v1.csv` (4,209 audio audit rows)
  - `data/manifests/demand_noise_audio_audit_v1.csv` (272 DEMAND audio audit rows)
  - `data/splits/mimii_due_pump_primary_v1.csv` (4,209 split assignments)
  - `data/splits/mimii_due_pump_primary_v1.leakage.json` (Leakage check receipt)
- **Baseline Reports:**
  - `results/baselines/day12_ocsvm_development_v1/report.json` (B1 OCSVM)
  - `results/baselines/day15_statistical_sanity_v1/report.json` (B0 Sanity)
  - `results/baselines/day16_mahalanobis_development_v1/report.json` (B2 Mahalanobis)
  - `results/baselines/day17_baseline_uncertainty_v1/report.json` (B0/B1/B2 Uncertainty)
  - `results/baselines/day19_autoencoder_development_v1/report.json` (B3 Autoencoder)
  - `results/baselines/day23_compact_cnn_development_v1/report.json` (B5 Compact CNN)
- **Noise Experiment Receipts:**
  - `results/checkpoints/day37_due_demand_b5_v1/report.json` (Day 37 aligned replay)
  - `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` (Degradation ladder)
- **Core Production Source Code:**
  - `src/argus/audio/due_demand_augmentation.py` (Lines 230–586)
  - `src/argus/models/compact_cnn.py` (Lines 176–228)
  - `src/argus/models/pretrained_embeddings.py` (Lines 186–469)
  - `src/argus/models/domain_generalization.py` (Lines 75–276)
  - `src/argus/evaluation/score_standardization.py` (Lines 46–202)
  - `src/argus/evaluation/temporal_aggregation.py` (Lines 64–346)
  - `src/argus/edge/quantization_parity.py` (Lines 142–426)

---

## 20. Audit Limitations and Checks Not Performed

1. **Protected Holdouts Not Accessed:** In accordance with Non-Negotiable Operating Rule 7, `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, and `final_target_test` were **not read, decoded, evaluated, or inspected**.
2. **No New Heavy Training Runs:** In accordance with Rule 3, no multi-hour training runs were launched during this audit.
3. **Physical Hardware Not Tested:** No physical Raspberry Pi 4 was connected or benchmarked; edge claims are limited to analytical and synthetic host measurements.
4. **Third-Party Codebases Not Executed:** Pretrained models (YAMNet/PANNs weights) were tested via synthetic forward passes; external PyTorch Hub network weights were not downloaded to avoid altering the locked environment.
