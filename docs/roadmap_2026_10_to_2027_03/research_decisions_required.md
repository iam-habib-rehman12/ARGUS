# Research & Architectural Decisions Required (`research_decisions_required.md`)

**Project:** Argus — Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Institution:** MUET Jamshoro  
**Date:** 20 October 2026  

Per the operating charter, the AI engineering assistant must **not** silently make governance, scope, budget, or protocol-altering scientific decisions. The following **five decisions (`D1`–`D5`)** require explicit sign-off from the three-student project team and/or the FYP supervisor.

---

## Decision Matrix Overview

| Decision ID | Title | Blocking Work Package | Deadline for Sign-Off | Recommended Option |
|---|---|---|---|---|
| **D1 (`ARGUS-011`)** | Formal assignment of Student A, B, and C to named team members | All WPs (`WP-1.2`..`WP-4.3`) | **Day 1 (20 Oct 2026)** | Assign primary + secondary owners per subsystem |
| **D2 (`ADR-001`)** | Score Standardisation Fit-Role Harmonisation (PSD §14 vs. `score_standardization.py`) | `WP-1.2` | **Day 2 (21 Oct 2026)** | **Option A:** Fit $(\mu_s, \sigma_s)$ on `model_train_source_normal` ($n=900$/sec); fit $\tau$ on `threshold_calibration_source` ($n=60$) |
| **D3 (`ADR-002`)** | Baseline B4 Pretrained Checkpoint Selection & Storage Policy | `WP-1.3` | **End of Week 2 (3 Nov 2026)** | **Option A:** Hash-pinned open-weights checkpoint in gitignored `data/pretrained/` + deterministic synthetic test fixture |
| **D4 (`ADR-003`)** | Target-Domain Evaluation & Adaptation Protocol (`reserved_target_adaptation_normal`) | `WP-2.3`, `WP-4.1` | **End of Week 8 (15 Dec 2026)** | **Option A:** Zero-shot target evaluation first, followed by 9-recording (`3/section`) mean-shift/standardiser adaptation |
| **D5 (`ADR-004`)** | Edge Hardware Procurement & Target Device Tier within PKR 50,000 Budget | `WP-3.2`, `WP-3.3` | **End of Week 6 (1 Dec 2026)** | **Option A:** Raspberry Pi 4 Model B (4 GB) or Pi Zero 2 W as primary SBC (~PKR 12,000–24,000), keeping total spend $\le$ PKR 32,000 |

---

## Detailed Decision Briefs

### Decision D1 (`ARGUS-011`): Named Student Role Allocation (Student A, B, C)
- **Context:** Issue `ARGUS-011` in `docs/project_specification.md` requires binding the three undergraduate students to defined technical ownership tracks so that viva examination defenses and weekly deliverables are individually accountable.
- **Proposed Allocation:**
  - **Student A (ML & Statistical Evaluation Lead):** Owns `src/argus/models/`, `src/argus/evaluation/`, `WP-1.2` (window score export & temporal aggregation), `WP-1.3` (Baseline B4), `WP-2.1` (Model P compactness loss), and statistical bootstrap/permutation reporting.
  - **Student B (Audio DSP, Noise Robustness & Data Governance Lead):** Owns `src/argus/audio/`, `src/argus/features/`, `src/argus/data/`, `src/argus/governance/`, `WP-2.2` (PSD §19 Noise Ladder & clean-reference covariance), and `WP-2.3` (domain shift & target adaptation).
  - **Student C (Edge Compression, Embedded Profiling & FastAPI/Dashboard Lead):** Owns `src/argus/edge/`, `WP-3.1` (INT8 parity & ONNX/TorchScript export), `WP-3.2` (physical SBC benchmarking), and `WP-3.3` (FastAPI backend, SQLite store, and monitoring dashboard).
- **Action Required:** Record the three students' full names and roll numbers against Student A, B, and C in `docs/requirements_traceability_matrix.md`.

---

### Decision D2 (`ADR-001`): Score Standardisation Fit-Role Harmonisation
- **The Conflict:**
  1. `docs/project_specification.md` §14 (line 552) states that `threshold_calibration_source` normal records ($n=60$, 20 per section) are used for threshold calibration and score standardisation.
  2. `src/argus/evaluation/score_standardization.py` enforces `ALLOWED_FIT_ROLE = "model_train_source_normal"` ($n=2,700$, 900 per section) and rejects `threshold_calibration_source`.
- **Empirical Evidence from Day 39 (`WP-1.1`):**
  - When per-section `zscore` or `iqr` parameters are fitted on `threshold_calibration_source` normal records ($n=20$ per section), out-of-sample false-positive rate (FPR) on `model_selection_source` inflates from `0.0944` (`none`) to `0.1222` (`zscore`) and `0.1111` (`iqr`) on clean audio, and up to `0.1389` at `0 dB` SNR, due to small-sample variance in estimating $\sigma_s$ and $\text{IQR}_s$ from 20 recordings.
- **Options:**
  - **Option A (Recommended — Two-Stage Split):** Fit per-section score standardiser parameters $(\mu_s, \sigma_s)$ or $(m_s, \text{IQR}_s)$ on **out-of-fold / leave-one-out `model_train_source_normal`** recordings ($n=900$ per section), and fit the scalar decision threshold $\tau$ on **`threshold_calibration_source`** normal recordings ($n=60$) after standardisation. In `WP-1.2`, report both Option A and Option B side-by-side to quantify finite-sample calibration variance.
  - **Option B:** Amend `score_standardization.py` to fit on `threshold_calibration_source` normal records ($n=20$ per section) as written in PSD §14.
- **Why Human Approval is Required:** Modifies the interpretation of PSD §14 / `score_standardization.py` contract.

---

### Decision D3 (`ADR-002`): Baseline B4 Pretrained Checkpoint Governance
- **Context:** `src/argus/models/pretrained_embeddings.py` implements `yamnet_mobilenet_v1` and `panns_cnn14_compact` topologies. Without an external pretrained weight file, `build_frozen_pretrained_encoder` falls back to `deterministic_frozen_init:seed_22082026` (random orthogonal/Kaiming weights). Evaluating a randomly initialized frozen encoder does not test the scientific hypothesis of pretrained AudioSet transfer (`ER-06`).
- **Constraint:** `configs/repository_policy.toml` strictly forbids committing `.pt`, `.pth`, `.onnx`, or `.pkl` files into Git.
- **Options:**
  - **Option A (Recommended):** Store converted open-licensed pretrained weights (Apache-2.0 YAMNet or MIT PANNs CNN14) in the gitignored `data/pretrained/` directory, pin their exact `expected_checkpoint_sha256` in a tracked TOML config (`configs/models/pretrained_b4_v1.toml`), and evaluate B4 on `day21_logmel_cache_v1`.
  - **Option B:** Evaluate both (i) deterministic random-projection frozen encoder (`B4-random-frozen`) and (ii) AudioSet-pretrained frozen encoder (`B4-audioset-frozen`) on development data to directly measure the value of AudioSet pretraining vs. inductive convolutional architecture.

---

### Decision D4 (`ADR-003`): Target-Domain Protocol & `normal_validation_source` Access
- **Context:** Up to Day 39, all experiments have used only source-domain development data (`model_train_source_normal`, `model_selection_source`, `threshold_calibration_source`). The split manifest holds out:
  - `normal_validation_source` (300 source normal recordings, 100/section),
  - `reserved_target_adaptation_normal` (9 target normal recordings, 3/section),
  - `final_source_test` (360 recordings) and `final_target_test` (600 recordings).
- **Recommended Governance Rule:**
  1. Keep `normal_validation_source` locked until **Gate 4 (Week 10)**, where it is used **once** as an untouched out-of-sample false-alarm validation gate ($\text{FAR} \le 0.10$ verification) for the frozen candidate models before final test.
  2. Keep `reserved_target_adaptation_normal` (9 recordings = 45 windows) locked until **Gate 4 (Week 9)** to test lightweight target normal adaptation (updating only section centroid $\mu_s^{\text{target}}$ or score offset using 3 target normal clips per section, with zero gradient updates) vs. strict zero-shot domain generalisation.
  3. Keep `final_source_test` and `final_target_test` locked until **Gate 6 (Week 16)** after all architectures, hyperparameters, and thresholds are frozen in a committed Git tag.

---

### Decision D5 (`ADR-004`): Physical Edge Hardware Selection within Budget (PKR 50,000 Ceiling)
- **Context:** `src/argus/edge/profiling.py` and `src/argus/edge/quantization_parity.py` verify synthetic RAM/Flash/MACs and in-memory INT8 parity on the development PC, but PSD §26 (`ER-12`) requires real physical edge benchmarking (latency per 2 s window, peak RSS RAM, and 60-minute continuous run).
- **Options:**
  - **Option A (Recommended — Low-Cost SBC Primary):** Procure or borrow one **Raspberry Pi 4 Model B (2 GB / 4 GB)** or **Raspberry Pi Zero 2 W** + microSD + USB soundcard/microphone interface (estimated PKR 18,000–28,000 in local market, or PKR 0–8,000 if borrowed from MUET CSE Embedded Systems Lab). Run ONNX Runtime / PyTorch CPU INT8/FP32 inference + FastAPI edge agent on-device.
  - **Option B (Dual-Tier SBC + MCU Profile):** Benchmark physical latency/thermal stability on Raspberry Pi (Tier-2 SBC) while reporting verified CMSIS-NN / TFLite Micro arena and MAC compliance (`<128 KiB` Flash, `<256 KiB` RAM) for Tier-1 Cortex-M microcontrollers via `src/argus/edge/profiling.py`.
