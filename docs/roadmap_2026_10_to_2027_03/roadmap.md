# Argus — Five-Month Research and Engineering Roadmap (20 October 2026 – 20 March 2027)

**Document ID:** `ARGUS-RMP-2026-10-V1`  
**Project Title:** Argus (PumpGuard Edge) — Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Institution:** Department of Computer Systems Engineering, Mehran University of Engineering & Technology (MUET), Jamshoro  
**Planning Horizon:** 20 October 2026 – 20 March 2027 (22 Weeks / 5 Months)  
**Authoritative Git Baseline:** Commit `a473eca897e53be84dc661b137e04c949a3e9673` on `main`  
**Budget Ceiling:** PKR 50,000 (Target Expenditure: **PKR 24,500 – 32,500**)  

---

## 1. Executive Decision Summary

As of **20 October 2026 (Day 39 completed)**, Argus has a cryptographically governed data pipeline (`4,209` MIMII DUE pump recordings + `102` DEMAND noise recordings), a `14,700`-window source-development log-mel cache, `304/304` passing unit/integration tests, five reproduced baselines on real development audio (`B0`, `B1`, `B2`, `B3`, `B5`), a 3-seed DEMAND noise augmentation experiment (`day37`), and a completed recording-level score standardisation ablation (`day39` / `WP-1.1`). Crucially, **zero protected holdout splits (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) have ever been accessed**.

However, **four critical gaps** separate the current repository from a complete, defensible FYP thesis and working edge prototype:
1. **Window-Level & Train-Normal Score Export (`WP-1.2`):** Day 37 exported only 5-window mean scores on selection/calibration splits (`240` recordings), blocking the 20 non-mean temporal aggregation cells (`max`, `top_k_mean`, `percentile_90`, `trimmed_mean_20`) and `model_train_source_normal` score standardisation fitting.
2. **Baseline B4 & Section `02` Calibration Inversion (`WP-1.3`):** `src/argus/models/pretrained_embeddings.py` is unit-tested on synthetic tensors but has never been run on real audio (`scripts/run_pretrained_baseline.py` does not exist), and Section `02` exhibits inverted calibration ranking (`ROC-AUC = 0.365–0.423`) under B5.
3. **Model P & Controlled Noise-Ladder Validation (`WP-2.1`–`WP-2.3`):** `src/argus/models/domain_generalization.py` (`SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss`) is implemented and unit-tested but not yet evaluated on real MIMII DUE audio; meanwhile, Day 37 showed that unconditional $p_{\text{mix}}=1.0$ noise mixing down to $-6\text{ dB}$ corrupts the Ledoit-Wolf reference covariance, requiring the controlled PSD §19 Noise Ladder with clean-only covariance fitting.
4. **Physical Edge Benchmarking & FastAPI/Dashboard Integration (`WP-3.1`–`WP-3.3`):** `src/argus/edge/profiling.py` and `src/argus/edge/quantization_parity.py` are verified on synthetic fixtures, but physical SBC benchmarking (Raspberry Pi 4 / Zero 2 W) and the FastAPI + SQLite + Dashboard monitoring service are currently `0%` implemented on real hardware.

**Executive Strategy:** Freeze all governance guards, resolve the `WP-1.2` window-score and `WP-1.3` B4 baselines in **Month 1**, execute the Model P and PSD §19 Noise Ladder ablations in **Month 2**, complete target-domain validation (`Gate 4`) and INT8 parity in **Month 3**, benchmark physical edge hardware and build the FastAPI/SQLite monitoring prototype in **Month 4**, and execute the single-shot locked Final Test (`Gate 6`) followed by thesis & viva preparation in **Month 5**.

---

## 2. Subsystem Evidence & Readiness Table (9-State Taxonomy)

| Subsystem / Requirement | Primary Code / Artifact Path | Current Evidence State (20 Oct 2026) | Target State (20 Mar 2027) | Gap / Action Required |
|---|---|---|---|---|
| **ER-01 / ER-02: Split & Leakage Governance** | `src/argus/data/split.py`, `data/splits/mimii_due_pump_primary_v1.csv` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Maintain lock until Gate 6 (Week 16). |
| **ER-03: Log-Mel Feature Cache (`198x64`)** | `src/argus/features/logmel_cache.py`, `outputs/representations/day21_logmel_cache_v1/` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Extend cache builder only for authorised Gate 4 / Gate 6 splits when unlocked. |
| **ER-04: Classical Baselines (`B0`, `B1`, `B2`)** | `src/argus/models/mahalanobis.py`, `src/argus/models/ocsvm.py` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Complete (`B1` AUC `0.6258`, `B2` AUC `0.5697`). |
| **ER-05: Conv Autoencoder Baseline (`B3`)** | `src/argus/models/autoencoder_development.py` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | Complete (`B3` AUC `0.5792` + Day 20 failure audit). |
| **ER-06: Frozen Pretrained Baseline (`B4`)** | `src/argus/models/pretrained_embeddings.py` | `UNIT_TESTED` | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | Build `scripts/run_pretrained_baseline.py` & run on `day21_logmel_cache_v1` (`WP-1.3`). |
| **ER-07: Compact CNN Baseline (`B5`)** | `src/argus/models/compact_cnn.py`, `src/argus/models/due_demand_b5.py` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` | `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE` | Export $K=5$ window scores & `model_train_source_normal` scores (`WP-1.2`). |
| **ER-08: Proposed Model P (DG + Compactness)** | `src/argus/models/domain_generalization.py` | `UNIT_TESTED` | `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE` | Wire into 3-seed real-audio training driver (`WP-2.1`). |
| **ER-09: DEMAND Noise Augmentation Ladder** | `src/argus/audio/due_demand_augmentation.py` | `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA` | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Run progressive PSD §19 Noise Ladder with clean-reference covariance (`WP-2.2`). |
| **ER-10: Score Standardisation & Aggregation** | `src/argus/evaluation/score_standardization.py`, `temporal_aggregation.py` | `REPRODUCED_FROM_FROZEN_ARTIFACTS` (Mean only) | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Complete full $3 \times 5$ window-level matrix once `BLK-001` is resolved (`WP-1.2`). |
| **ER-11: Target-Domain Adaptation (`n=3/sec`)** | `data/splits/mimii_due_pump_primary_v1.csv` (`reserved_target_adaptation_normal`) | `PLANNED` | `EVALUATED_ON_AUTHORISED_FINAL_TEST` | Implement zero-shot vs. 3-clip/section centroid adaptation (`WP-2.3`). |
| **ER-12: Edge Profiling & INT8 Quantisation** | `src/argus/edge/profiling.py`, `src/argus/edge/quantization_parity.py` | `UNIT_TESTED` | `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE` | Run parity on real B5/Model P weights (`WP-3.1`) & benchmark on Pi SBC (`WP-3.2`). |
| **ER-13 / ER-14: FastAPI + SQLite + Dashboard** | Planned under `src/argus/service/` | `PLANNED` | `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE` | Implement lightweight FastAPI endpoint, SQLite WAL log, & status UI (`WP-3.3`). |

---

## 3. Five-Month Weekly Execution Schedule (20 Oct 2026 – 20 Mar 2027)

### Team Ownership Roles (`Decision D1`)
- **Student A (ML & Statistical Evaluation Lead):** Baselines B4/B5, Model P training, score standardisation, temporal aggregation, bootstrap statistics.
- **Student B (Audio DSP, Noise Robustness & Governance Lead):** Log-Mel caches, DEMAND noise ladder, clean-reference covariance, leakage & repository policy audits.
- **Student C (Edge AI, Quantisation & FastAPI System Lead):** BN folding, INT8 parity, ONNX/TorchScript export, Raspberry Pi SBC benchmarking, FastAPI + SQLite + UI.

| Month | Week | Dates | Work Package | Primary Deliverable & Milestone | Lead / Support | Gate |
|---|---:|---|---|---|---|---|
| **M1** | **W1** | 20 Oct – 26 Oct | `WP-1.2a` | Sign off `ADR-001`; patch B5 evaluation exporter to save $K=5$ window scores + 2,700 train-normal window scores (`BLK-001`, `BLK-002`). | **A** / B | — |
| **M1** | **W2** | 27 Oct – 02 Nov | `WP-1.2b` | Execute complete $3 \times 5$ (Standardisation $\times$ Window Aggregation) ablation across 3 seeds $\times$ 5 SNRs; diagnose Section `02`. | **A** / B | **Gate 1** |
| **M1** | **W3** | 03 Nov – 09 Nov | `WP-1.3a` | Sign off `ADR-002`; build `scripts/run_pretrained_baseline.py` and config `configs/models/pretrained_b4_v1.toml`. | **A** / C | — |
| **M1** | **W4** | 10 Nov – 16 Nov | `WP-1.3b` | Execute Baseline B4 (`yamnet_mobilenet_v1` & `panns_cnn14_compact`) on `day21_logmel_cache_v1`; complete B0–B5 comparison table. | **A** / B, C | **Gate 2** |
| **M2** | **W5** | 17 Nov – 23 Nov | `WP-2.1a` | Build `scripts/run_model_p_experiment.py` integrating `SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss`. | **A** / B | — |
| **M2** | **W6** | 24 Nov – 30 Nov | `WP-2.1b` | Run 3-seed Model P clean ablation ($\lambda_c \in \{0.0, 0.02, 0.05, 0.10\}$); procure/confirm Raspberry Pi SBC (`ADR-004`). | **A** / C | — |
| **M2** | **W7** | 01 Dec – 07 Dec | `WP-2.2a` | Implement PSD §19 progressive Noise Ladder (`Step 1` clean, `Step 2` $+10\text{ dB}$, `Step 3` $[0, +15]\text{ dB}$ at $p_{\text{mix}}=0.5$, `Step 4` gain) with clean-only covariance fitting. | **B** / A | — |
| **M2** | **W8** | 08 Dec – 14 Dec | `WP-2.2b` | Execute 3-seed Noise Ladder on B5 and Model P across 5 SNR conditions; lock best noise-robust recipe (`H1`, `H4`). | **B** / A | **Gate 3** |
| **M3** | **W9** | 15 Dec – 21 Dec | `WP-2.3` | Unlock `normal_validation_source` ($n=300$) for single-shot FAR validation ($\text{FAR} \le 0.10$) and implement `reserved_target_adaptation_normal` ($n=9$) centroid adaptation (`H3`). | **B** / A | **Gate 4** |
| **M3** | **W10** | 22 Dec – 28 Dec | **BUFFER 1** | **Mid-Programme Contingency & Exam Buffer Week:** Catch up on any delayed runs, verify committed-builder replays, freeze candidate models. | **All** | — |
| **M3** | **W11** | 29 Dec – 04 Jan | `WP-3.1` | Run `evaluate_fp32_int8_parity` and `profile_candidate_architecture` on frozen real-audio B5 & Model P checkpoints across 3 seeds (`H6`). | **C** / A | — |
| **M3** | **W12** | 05 Jan – 11 Jan | `WP-3.2a` | Set up physical edge device (Raspberry Pi 4 / Zero 2 W); deploy locked Python/ONNX/TorchScript runtime and audio windowing loop. | **C** / B | — |
| **M4** | **W13** | 12 Jan – 18 Jan | `WP-3.2b` | Execute 1,000-window latency/RAM benchmark and 60-minute continuous thermal soak test on physical edge hardware (`ER-12`). | **C** / B | **Gate 5** |
| **M4** | **W14** | 19 Jan – 25 Jan | `WP-3.3a` | Implement lightweight FastAPI service (`POST /api/v1/score`, `GET /api/v1/health`, `GET /api/v1/events`) + SQLite WAL persistence. | **C** / A | — |
| **M4** | **W15** | 26 Jan – 01 Feb | `WP-3.3b` | Build operator dashboard view (waveform/log-mel plot, anomaly score gauge, threshold line, alert log) + end-to-end integration tests. | **C** / B | — |
| **M4** | **W16** | 02 Feb – 08 Feb | `WP-4.1a` | **Pre-Test Freeze & Audit:** Tag Git commit, verify zero leakage, obtain supervisor sign-off to open Final-Test Gate (`Gate 6`). | **All** | **Gate 6** |
| **M5** | **W17** | 09 Feb – 15 Feb | `WP-4.1b` | **Single-Shot Authorised Final Evaluation:** Execute frozen B1, B5, and Model P (FP32 & INT8) on `final_source_test` ($n=360$) and `final_target_test` ($n=600$) + held-out DEMAND noise; compute $\Delta_{\text{domain}}$. | **A, B** / C | — |
| **M5** | **W18** | 16 Feb – 22 Feb | `WP-4.2a` | Generate publication-grade thesis tables, ROC/pAUC curves, SNR degradation plots, and edge latency histograms from locked receipts. | **A** / B, C | — |
| **M5** | **W19** | 23 Feb – 01 Mar | `WP-4.2b` | Draft complete FYP Thesis Chapters 1–6 (Introduction, Literature, Methodology, Governance, Experimental Results, Edge System). | **All** | — |
| **M5** | **W20** | 02 Mar – 08 Mar | **BUFFER 2** | **Pre-Submission Contingency Buffer Week:** Supervisor thesis review, text revisions, reproducibility verification on clean machine. | **All** | — |
| **M5** | **W21** | 09 Mar – 15 Mar | `WP-4.3a` | Rehearse live hardware demonstration (clean pump vs. anomalous pump + injected noise on edge SBC -> FastAPI dashboard). | **C** / A, B | — |
| **M5** | **W22** | 16 Mar – 20 Mar | `WP-4.3b` | Final thesis binding, code/receipt archival verification, and MUET CSE viva defense readiness check. | **All** | **Gate 7** |

---

## 4. Critical-Path Dependency Graph

```mermaid
flowchart TD
    G0["Day 39 Baseline (Commit a473eca)<br/>B0-B3, B5, Day 37 & WP-1.1 Frozen"] --> D1["Decisions D1 & D2 (ADR-001)<br/>Team Roles & Standardiser Fit Role"]
    D1 --> WP12["WP-1.2: Export K=5 Window Scores & Train Scores<br/>Run Full 3x5 Standardisation x Temporal Ablation"]
    D1 --> WP13["WP-1.3: Baseline B4 Pretrained Encoder Runner<br/>Evaluate YAMNet / PANNs on day21_logmel_cache_v1"]
    WP12 --> G2["Gate 1 & Gate 2: Baseline & Post-Processing Freeze"]
    WP13 --> G2
    G2 --> WP21["WP-2.1: Model P Domain-Generalisation Ablation<br/>SectionBalancedBatchSampler + SectionCenterCompactnessLoss"]
    WP21 --> WP22["WP-2.2: PSD §19 Progressive Noise Ladder<br/>Clean-Reference Covariance + DEMAND Mixing"]
    WP22 --> G3["Gate 3: Candidate Architecture & Noise Policy Freeze"]
    G3 --> WP23["WP-2.3 / Gate 4: Single-Shot normal_validation_source FAR Check<br/>& 9-Clip reserved_target_adaptation_normal Protocol"]
    G3 --> WP31["WP-3.1: In-Memory BN Folding & Per-Channel INT8 Parity<br/>Verify Cosine >= 0.995 & |AUC Drift| <= 0.02"]
    WP31 --> WP32["WP-3.2 / Gate 5: Physical Edge SBC Benchmark<br/>Latency, Peak RAM & 60-Min Soak on Raspberry Pi"]
    WP32 --> WP33["WP-3.3: FastAPI Service + SQLite WAL + Operator Dashboard"]
    WP23 --> G6["Gate 6: Irreversible Pre-Test Git Tag Freeze"]
    WP33 --> G6
    G6 --> WP41["WP-4.1: Single-Shot Final Evaluation<br/>final_source_test (360) + final_target_test (600) + Held-Out Noise"]
    WP41 --> WP42["WP-4.2 & WP-4.3 / Gate 7: Thesis, Demo & Viva Defense"]
```

---

## 5. Core Research Hypotheses (`H1`–`H6`) & Experiment Mapping

Every experiment in `experiment_registry.csv` tests one or more explicit falsifiable hypotheses:

- **`H1` (Controlled Noise-Robust Training):** Training the compact section encoder on the progressive PSD §19 DEMAND noise ladder ($p_{\text{mix}}=0.5$, SNR $\in [0, +15]\text{ dB}$) while fitting `SpectralStandardizer` and Ledoit-Wolf section precision matrices $\hat{\Lambda}_s$ strictly on **unaugmented** `model_train_source_normal` embeddings improves noisy `model_selection_source` ROC-AUC at $+6\text{ dB}$ and $0\text{ dB}$ without degrading clean ROC-AUC by more than `0.01`. *(Tested in `EXP-WP2.2-NOISE-LADDER`)*
- **`H2` (Compact Inductive Bias vs. Heavy Pretrained Representations):** A task-specific normal-only section encoder (`B5` / `Model P`, `38,395` parameters, `~150 KiB` FP32 / `~42 KiB` INT8) achieves competitive source anomaly detection against `B1`–`B3` and approaches frozen AudioSet pretrained encoders (`B4`) while requiring $>10\times$ fewer MACs and Flash bytes. *(Tested in `EXP-WP1.3-PRETRAINED-B4` and `EXP-WP2.1-MODEL-P-DG`)*
- **`H3` (Domain Generalisation & Few-Shot Target Calibration):** Combining `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` (`Model P`) reduces intra-section normal embedding dispersion and, when paired with 3 normal target recordings per section (`reserved_target_adaptation_normal`), significantly reduces source-to-target domain degradation $\Delta_{\text{domain}}$ compared to unadapted `B5`. *(Tested in `EXP-WP2.1-MODEL-P-DG`, `EXP-WP2.3-TARGET-ADAPT`, and `EXP-WP4.1-FINAL-TEST`)*
- **`H4` (Clean-Reference Covariance Preservation):** The negative result observed in Day 37 (`due-b5-demand-augmented-v1` losing `0.006–0.025` ROC-AUC) was caused by fitting normal covariance references on heavily noise-corrupted embeddings ($p_{\text{mix}}=1.0$ down to $-6\text{ dB}$); isolating covariance estimation to clean normal windows restores anomaly sensitivity. *(Tested in `EXP-WP2.2-NOISE-LADDER`)*
- **`H5` (Window-Level Temporal Aggregation & Train-Normal Score Standardisation):** Aggregating $K=5$ window scores via peak-sensitive statistics (`top_k_mean` with $k=2$ or `max`) combined with per-section score standardisation fitted on `model_train_source_normal` ($n=900$/section) improves pooled threshold-dependent F1 and mitigates Section `02` dilution without inflating out-of-sample FPR. *(Tested in `EXP-WP1.2-WINDOW-ABLATION`)*
- **`H6` (Edge Compression Parity):** Analytical BatchNorm folding followed by symmetric per-output-channel INT8 weight quantisation (`src/argus/edge/quantization_parity.py`) achieves $\ge 3.0\times$ model weight compression, $\ge 0.995$ mean embedding cosine similarity, and $|\Delta\text{ROC-AUC}| \le 0.02$ with sub-500 ms inference latency per 2.0 s window on low-cost edge hardware. *(Tested in `EXP-WP3.1-INT8-PARITY` and `EXP-WP3.2-EDGE-BENCHMARK`)*

---

## 6. Mathematical Appendix (Exact Implemented Equations)

All equations below are recovered directly from the verified repository source code.

### 6.1 Per-Mel Spectral Standardisation & Section-Conditional Shrinkage Mahalanobis Scoring
From `src/argus/models/compact_cnn.py` (`fit_spectral_standardizer`, `fit_section_references`, `score_known_sections`):
- Given $N_{\text{train}}$ normal training log-mel windows $X \in \mathbb{R}^{N_{\text{train}} \times T \times M}$ ($T=198$, $M=64$) strictly from `model_train_source_normal`, the per-mel mean $\mu_m$ and population standard deviation $\sigma_m$ ($\text{ddof}=0$) are:
  $$\mu_m = \frac{1}{N_{\text{train}} T} \sum_{i=1}^{N_{\text{train}}} \sum_{t=1}^{T} X_{i,t,m}, \qquad \sigma_m = \sqrt{\frac{1}{N_{\text{train}} T} \sum_{i=1}^{N_{\text{train}}} \sum_{t=1}^{T} (X_{i,t,m} - \mu_m)^2}$$
  with zero-variance fallback $\tilde{\sigma}_m = 1$ if $\sigma_m = 0$, yielding standardised input $\tilde{X}_{i,t,m} = (X_{i,t,m} - \mu_m)/\tilde{\sigma}_m$.
- Let $z_i = f_\theta(\tilde{X}_i) \in \mathbb{R}^D$ ($D=128$) denote the pre-classifier embedding for window $i$ belonging to known pump section $s \in \{00, 01, 02\}$. For each section $s$ with normal training embeddings $\{z_i : i \in \mathcal{I}_{s,\text{train}}\}$ ($|\mathcal{I}_{s,\text{train}}| = 4{,}500$ windows $= 900$ recordings $\times 5$ windows), a Ledoit-Wolf shrinkage covariance estimator (`sklearn.covariance.LedoitWolf(assume_centered=False, store_precision=True)`) fits the empirical centroid $\hat{\mu}_s \in \mathbb{R}^D$ and shrinkage covariance $\hat{\Sigma}_s = (1 - \hat{\alpha}_s) S_s + \hat{\alpha}_s \frac{\operatorname{tr}(S_s)}{D} I_D$, storing the symmetric positive-definite precision matrix $\hat{\Lambda}_s = \hat{\Sigma}_s^{-1} \in \mathbb{R}^{D \times D}$.
- The window-level anomaly score for any test window $z$ from section $s$ is the clipped squared Mahalanobis distance:
  $$d_s^2(z) = \max\!\left(0,\; (z - \hat{\mu}_s)^\top \hat{\Lambda}_s (z - \hat{\mu}_s)\right)$$

### 6.2 Proposed Model P Domain-Generalisation Objective
Recovered verbatim from `src/argus/models/domain_generalization.py` (`SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss`):
- **Deterministic Section-Balanced Batch Construction:** In epoch $e \ge 0$, for each section class $c \in \{0, 1, 2\}$, a local PCG64 pseudo-random generator is seeded with the first 16 little-endian bytes of $\operatorname{SHA256}(\texttt{"dg\_balanced\_sampler"} \,\|\, \texttt{NUL} \,\|\, \text{seed} \,\|\, \texttt{NUL} \,\|\, e \,\|\, \texttt{NUL} \,\|\, c)$. Each mini-batch $\mathcal{B}$ of size $B = 3 m$ (default $m = \texttt{samples\_per\_section} = 16 \implies B = 48$) concatenates exactly $m$ normal training windows from section `00`, $m$ from `01`, and $m$ from `02`:
  $$|\{i \in \mathcal{B} : y_i = 0\}| = |\{i \in \mathcal{B} : y_i = 1\}| = |\{i \in \mathcal{B} : y_i = 2\}| = m$$
- **Joint Cross-Entropy and L2-Normalised Center Compactness Loss:** Let $u_i \in \mathbb{R}^3$ be the section classifier logits, $z_i \in \mathbb{R}^D$ ($D=128$) be the embedding, $y_i \in \{0,1,2\}$ be the section class index, and $C = [c_0, c_1, c_2]^\top \in \mathbb{R}^{3 \times D}$ be learnable section centers initialized on the unit sphere. When `normalize_embeddings=True` (default, with $\varepsilon = 10^{-8}$):
  $$\hat{z}_i = \frac{z_i}{\max(\|z_i\|_2, \varepsilon)}, \qquad \hat{c}_{y_i} = \frac{c_{y_i}}{\max(\|c_{y_i}\|_2, \varepsilon)}$$
  The intra-section compactness loss and total training objective (with default $\lambda_{\text{center}} = \texttt{center\_loss\_weight} = 0.05$) are:
  $$\mathcal{L}_{\text{compact}}(\mathcal{B}) = \frac{1}{B} \sum_{i=1}^{B} \left\|\hat{z}_i - \hat{c}_{y_i}\right\|_2^2, \qquad \mathcal{L}_{\text{total}}(\mathcal{B}) = \underbrace{-\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(u_{i, y_i})}{\sum_{k=0}^{2} \exp(u_{i,k})}}_{\mathcal{L}_{\text{CE}}(\mathcal{B})} + \lambda_{\text{center}}\, \mathcal{L}_{\text{compact}}(\mathcal{B})$$

### 6.3 SNR-Controlled Waveform Mixing & Anti-Clipping Gain Calibration
Recovered from `src/argus/audio/noise_augmentation.py` (`waveform_rms`, `mix_waveforms_at_snr`) and `src/argus/audio/due_demand_augmentation.py` (`apply_safe_gain_variation`):
- For a discrete mono waveform $x \in \mathbb{R}^L$ ($L = 32{,}000$ samples for 2.0 s or $160{,}000$ for 10.0 s at 16 kHz), population RMS is $\operatorname{RMS}(x) = \sqrt{\frac{1}{L}\sum_{t=1}^{L} x_t^2}$.
- Given a clean waveform $x \in [-1, 1]^L$, raw noise segment $n \in [-1, 1]^L$, and target $\text{SNR}_{\text{dB}} \in \mathbb{R}$:
  1. Zero-mean the noise: $\tilde{n} = n - \frac{1}{L}\sum_{t=1}^{L} n_t$.
  2. Compute scaling factor to achieve the exact requested RMS ratio:
     $$\alpha = \frac{\operatorname{RMS}(x)}{\operatorname{RMS}(\tilde{n}) \cdot 10^{\text{SNR}_{\text{dB}} / 20}}, \qquad n_{\text{scaled}} = \alpha \tilde{n}$$
  3. Apply a **shared post-mix anti-clipping gain** $g \le 1$ (with peak ceiling $P_{\max} = 0.99$) equally to both signal and noise so the achieved SNR is invariant to peak limiting:
     $$g = \min\!\left(1.0,\; \frac{P_{\max}}{\|x + n_{\text{scaled}}\|_\infty}\right), \qquad y = \operatorname{float32}(g x) + \operatorname{float32}(g n_{\text{scaled}})$$
     with up to 2 float32 rounding refinement iterations $g \leftarrow g \cdot (P_{\max}/\|y\|_\infty)(1 - 10^{-7})$ if float32 rounding exceeds $P_{\max}$. The achieved SNR is $\text{SNR}_{\text{achieved}} = 20 \log_{10}\!\left(\frac{\operatorname{RMS}(g x)}{\operatorname{RMS}(g n_{\text{scaled}})}\right)$, satisfying $|\text{SNR}_{\text{achieved}} - \text{SNR}_{\text{dB}}| \le 10^{-5}\text{ dB}$.

### 6.4 Recording-Level Aggregation, Standardisation & Evaluation Metrics
Recovered from `src/argus/evaluation/temporal_aggregation.py`, `score_standardization.py`, and `metrics.py`:
- **Temporal Window Aggregation ($K=5$ windows per recording):** Given sorted window scores $w_{(1)} \le w_{(2)} \le \dots \le w_{(K)}$ for recording $r$:
  $$\text{mean}(w) = \frac{1}{K}\sum_{k=1}^{K} w_k, \quad \text{max}(w) = w_{(K)}, \quad \text{top\_k\_mean}_k(w) = \frac{1}{k}\sum_{j=K-k+1}^{K} w_{(j)}$$
  $$\text{trimmed\_mean\_20}(w) = \frac{1}{K - 2\lfloor 0.2 K \rfloor}\sum_{j=\lfloor 0.2 K \rfloor + 1}^{K - \lfloor 0.2 K \rfloor} w_{(j)} \quad (\text{drops } w_{(1)}, w_{(5)} \text{ for } K=5)$$
- **Per-Section Score Standardisation:** For recording score $s_{r}$ in section $c$:
  $$z_r^{\text{zscore}} = \frac{s_r - \mu_c}{\max(\sigma_c, \varepsilon)}, \qquad z_r^{\text{iqr}} = \frac{s_r - \operatorname{median}_c}{\max(Q_{0.75,c} - Q_{0.25,c}, \varepsilon)} \quad (\varepsilon = 10^{-8})$$
- **ROC-AUC and McClish-Standardised Partial AUC (`pAUC@0.1`):** Using tie-grouped descending score thresholds and trapezoidal integration (`_trapezoidal_area`), let $A_{\text{raw}}(\alpha)$ be the area under the ROC curve over $\text{FPR} \in [0, \alpha]$ with linear endpoint interpolation at $\alpha = 0.10$. The McClish-standardised partial AUC is:
  $$\text{pAUC}_{\alpha} = \frac{1}{2}\left(1 + \frac{A_{\text{raw}}(\alpha) - \frac{1}{2}\alpha^2}{\alpha - \frac{1}{2}\alpha^2}\right) \in [0, 1]$$
- **Conservative Empirical Normal Threshold Calibration (`fit_conservative_normal_threshold`):** Given $N_{\text{cal},0} = 60$ normal calibration scores $\{s_i\}_{i=1}^{N_{\text{cal},0}}$ from `threshold_calibration_source` and target maximum false-positive rate $\alpha_{\text{cal}} = 0.10$:
  $$k_{\max} = \lfloor \alpha_{\text{cal}} N_{\text{cal},0} + 10^{-12} \rfloor = 6, \qquad \tau^* = \min\!\left\{\tau \in \mathcal{C} : \sum_{i=1}^{N_{\text{cal},0}} \mathbb{I}(s_i \ge \tau) \le k_{\max}\right\}$$
  where $\mathcal{C} = \operatorname{unique}(\{s_i\}) \cup \{\operatorname{nextafter}(\max_i s_i, +\infty)\}$.
- **Threshold-Dependent Binary Metrics (`score >= tau`):** With $TP, FP, TN, FN$:
  $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall (TPR)} = \frac{TP}{TP + FN}, \quad \text{F1} = \frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision} + \text{Recall}}, \quad \text{FAR (FPR)} = \frac{FP}{FP + TN}$$

### 6.5 Paired Stratified Recording-Level Bootstrap & Multi-Seed Uncertainty
- Let $\mathcal{D}_{\text{sel}}$ be the 120 `model_selection_source` recordings partitioned into 6 disjoint strata $\mathcal{S}_{c, y}$ ($c \in \{00, 01, 02\}$, $y \in \{0, 1\}$, $|\mathcal{S}_{c,y}| = 20$).
- For bootstrap replicate $b \in \{1, \dots, B\}$ ($B = 5{,}000$), draw $I^{(b)} = \bigcup_{c,y} I_{c,y}^{(b)}$ by sampling 20 recording indices with replacement from each stratum $\mathcal{S}_{c,y}$. For a metric $M$ and seed set $\mathcal{Q} = \{22082026, 22082027, 22082028\}$:
  $$\Delta^{(b)} = \frac{1}{|\mathcal{Q}|}\sum_{q \in \mathcal{Q}} \left(M\big(\hat{s}_{\text{cand}, q}[I^{(b)}],\, y[I^{(b)}]\big) - M\big(\hat{s}_{\text{base}, q}[I^{(b)}],\, y[I^{(b)}]\big)\right)$$
  The 95% bootstrap percentile confidence interval is $\big[Q_{0.025}(\{\Delta^{(b)}\}),\; Q_{0.975}(\{\Delta^{(b)}\})\big]$.
- **Explicit Statistical Qualification:** Because $|\mathcal{Q}| = 3$ seeds are trained on the same fixed training split, $\Delta^{(b)}$ captures **recording-sampling uncertainty conditional on the 3 fixed seeds**. All experiment reports must therefore report both per-seed trajectories $(M_{q_1}, M_{q_2}, M_{q_3})$ and the stratified recording bootstrap CI.

### 6.6 Domain Shift Degradation Metric ($\Delta_{\text{domain}}$)
For any model $m$ and threshold-free metric $M \in \{\text{ROC-AUC}, \text{pAUC}_{0.1}\}$, domain generalisation degradation between `final_source_test` and `final_target_test` under acoustic condition $e$ is defined as:
$$\Delta_{\text{domain}}(m, M, e) = M_{\text{source}}(m, e) - M_{\text{target}}(m, e), \qquad \Delta_{\text{domain}}^{\%}(m, M, e) = 100 \times \frac{M_{\text{source}}(m, e) - M_{\text{target}}(m, e)}{M_{\text{source}}(m, e)}$$
where smaller $|\Delta_{\text{domain}}|$ coupled with higher $M_{\text{target}}$ indicates superior domain generalisation.

### 6.7 Analytical BatchNorm Folding & Per-Channel INT8 Quantisation Parity
Recovered from `src/argus/edge/quantization_parity.py` (`_fuse_conv_and_bn`, `_quantize_tensor_per_channel_int8`, `evaluate_fp32_int8_parity`):
- **BatchNorm Folding:** For a frozen `Conv2d` layer with weight $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}/g \times k_H \times k_W}$ and bias $b \in \mathbb{R}^{C_{\text{out}}}$ followed by `BatchNorm2d` $(\mu_{\text{bn}}, \sigma_{\text{bn}}^2, \gamma, \beta, \varepsilon_{\text{bn}})$, the exact fused parameters computed in `float64` are:
  $$s_c = \frac{\gamma_c}{\sqrt{\sigma_{\text{bn},c}^2 + \varepsilon_{\text{bn}}}}, \qquad W_{c,:,:,:}^{\text{fused}} = s_c\, W_{c,:,:,:}, \qquad b_c^{\text{fused}} = (b_c - \mu_{\text{bn},c}) s_c + \beta_c$$
- **Symmetric Per-Output-Channel INT8 Weight Quantisation:** For each output channel $c \in \{1, \dots, C_{\text{out}}\}$:
  $$\Delta_c = \max\!\left(\frac{\max_{j} |W_{c,j}^{\text{fused}}|}{127.0},\; 10^{-8}\right), \qquad Q_{c,j} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W_{c,j}^{\text{fused}}}{\Delta_c}\right), -127, 127\right) \in \mathbb{Z}_{[-127,127]}, \qquad \widehat{W}_{c,j} = \Delta_c\, Q_{c,j}$$
- **Embedding Parity & Acceptance Bounds:** Between FP32 evaluation embeddings $Z^{\text{fp32}} \in \mathbb{R}^{N \times D}$ and INT8 embeddings $Z^{\text{int8}} \in \mathbb{R}^{N \times D}$:
  $$\overline{\cos}(Z^{\text{fp32}}, Z^{\text{int8}}) = \frac{1}{N}\sum_{i=1}^{N} \frac{\langle z_i^{\text{fp32}}, z_i^{\text{int8}} \rangle}{\max(\|z_i^{\text{fp32}}\|_2 \|z_i^{\text{int8}}\|_2, 10^{-12})} \ge 0.995$$
  $$\left|\text{ROC-AUC}_{\text{fp32}} - \text{ROC-AUC}_{\text{int8}}\right| \le 0.02, \qquad \left|\text{pAUC}_{0.1,\text{fp32}} - \text{pAUC}_{0.1,\text{int8}}\right| \le 0.02$$

---

## 7. Programme Risk Summary

The complete risk matrix is maintained in `docs/roadmap_2026_10_to_2027_03/risk_register.md`. The top four programme risks are:
1. **`RSK-01` (Section `02` Score Inversion Persists):** Mitigated via `WP-1.2` non-mean temporal aggregation, `WP-1.3` B4 pretrained representations, and `WP-2.1` compactness loss; if Section `02` remains intrinsically ambiguous under normal-only training, report per-section stratified performance transparently.
2. **`RSK-04` (Out-of-Sample FPR Inflation from Small Calibration Sample):** Mitigated via `ADR-001` (fitting section standardisers on $n=900$/section `model_train_source_normal` rather than $n=20$/section calibration normals).
3. **`RSK-05` (Edge Hardware Procurement / Budget Risk):** Mitigated by borrowing a Raspberry Pi 4 from MUET CSE lab (PKR 0) or procuring a Raspberry Pi Zero 2 W / Pi 4 within the PKR 25,000–35,000 target budget.
4. **`RSK-08` (MUET Exam Schedule Overlap):** Mitigated by two full buffer weeks (**Week 10** and **Week 20**) and 100% laptop-CPU runnable experiments ($\le 15$ min per run).

---

## 8. Resource & Budget Plan (PKR 50,000 Ceiling; Target PKR 25,000–35,000)

All compute (training B4, B5, and Model P on `14,700` cached log-mel windows) executes on the team's existing laptops in `<15 minutes` per 3-seed experiment (`PKR 0` cloud compute cost).

| Budget Line Item | Specification / Purpose | Low Estimate (PKR) | Target Estimate (PKR) | High Ceiling (PKR) | Notes / Procurement Route |
|---|---|---:|---:|---:|---|
| **1. Edge Single-Board Computer (SBC)** | Raspberry Pi Zero 2 W (with headers) **OR** Raspberry Pi 4B (2GB/4GB) | `0` *(MUET Lab Loan)* | `16,500` | `24,000` | Local Karachi/Hyderabad electronics vendor or MUET CSE Lab loan. |
| **2. Power, Storage & Thermal Kit** | 32 GB Class-10 A1 microSD (`1,800`), 5V 3A PSU (`1,500`), Aluminum Heatsink/Fan (`1,200`) | `3,000` | `4,500` | `6,000` | Required for 60-minute continuous thermal soak test (`WP-3.2`). |
| **3. Acoustic Capture Interface** | USB Mono/Stereo Audio Adapter + Electret Measurement Mic (for live demo playback/capture) | `2,000` | `3,500` | `5,500` | Used in live viva hardware demonstration (`WP-4.3`). |
| **4. Thesis Printing, Poster & Binding** | 4 Hardbound colour copies + A1 exhibition poster + spiral review drafts | `4,000` | `5,500` | `7,500` | Required for MUET CSE final evaluation. |
| **5. Contingency Reserve (10%)** | Replacement SD card, cables, adapters | `1,500` | `2,500` | `5,000` | Unallocated reserve. |
| **TOTAL PROGRAMME EXPENDITURE** | **Well below PKR 50,000 ceiling** | **PKR 10,500** | **PKR 32,500** | **PKR 48,000** | **Target band: PKR 25,000–35,000 achieved.** |

---

## 9. Formal Programme Decision Gates (`Gate 1` – `Gate 7`)

| Gate | Target Date | Entry Criteria | Quantitative Acceptance / Exit Rule | Fallback if Gate Fails |
|---|---|---|---|---|
| **Gate 1** | 02 Nov 2026 (End W2) | `WP-1.2` $3 \times 5$ window-score & standardisation matrix completed. | `development_window_scores.csv` (7,200 rows $\times$ 5 windows) & `train_normal_window_scores.csv` verified; best aggregation/standardisation pair locked. | Retain `zscore` (train-fit) + best window aggregator; document Section `02` diagnostic. |
| **Gate 2** | 16 Nov 2026 (End W4) | `WP-1.3` Baseline B4 evaluated on `day21_logmel_cache_v1`. | Complete B0–B5 baseline table with SHA-256 weight provenance (`ER-06`). | If B4 outperforms B5 on Section `02`, test B4 feature distillation or hybrid scoring in `WP-2.1`. |
| **Gate 3** | 14 Dec 2026 (End W8) | `WP-2.1` (Model P) & `WP-2.2` (Noise Ladder) 3-seed runs completed. | Frozen primary architecture (`Model P` or `B5`) + noise training recipe selected using strictly `model_selection_source`. | If `Model P` does not beat `B5`, select simpler `B5` + clean-reference noise ladder and report `Model P` ablation faithfully. |
| **Gate 4** | 21 Dec 2026 (End W9) | Single-shot access to `normal_validation_source` ($n=300$) & `reserved_target_adaptation_normal` ($n=9$). | Out-of-sample FAR on `normal_validation_source` $\le 0.10$ (within exact 95% binomial tolerance $\le 0.135$); target centroid adaptation verified. | Apply pre-registered conformal/quantile safety margin on `threshold_calibration_source` without tuning on `normal_validation_source`. |
| **Gate 5** | 18 Jan 2027 (End W13) | `WP-3.1` INT8 parity & `WP-3.2` physical edge benchmark completed. | Cosine similarity $\ge 0.995$, $|\Delta\text{AUC}| \le 0.02$, window latency $< 500\text{ ms}$, 60-min soak test passes with 0 crashes. | Fall back to BN-folded INT8 weights + FP32 activations (`quantize_activations=False`). |
| **Gate 6** | 08 Feb 2027 (End W16) | All code, weights, thresholds, and FastAPI service frozen; clean `git status`; supervisor sign-off. | Signed `FINAL_TEST_AUTHORIZATION` receipt committed; Git tag `v1.0-pre-final-test` created. | **Hard Stop:** Do not touch `final_source_test` or `final_target_test` until Gate 6 is signed. |
| **Gate 7** | 20 Mar 2027 (End W22) | `WP-4.1` final test results, thesis chapters, and live demo verified. | Complete reproducibility replay (`scripts/check_repository.py` + `pytest`) passes 100%; thesis bound. | — |

---

## 10. Immediate Two-Week Action Plan (Days 1–10: 20 Oct – 02 Nov 2026)

| Working Day | Date | Owner | Concrete Engineering / Research Task | Verification / Output Artifact |
|---:|---|---|---|---|
| **Day 1** | Tue 20 Oct | All (A/B/C) | Review Phase 0 audit (`evidence_audit.md`), sign off **Decision D1** (`ARGUS-011` student names) and **Decision D2** (`ADR-001` score standardiser fit role). | Updated `docs/requirements_traceability_matrix.md` & `ADR-001` note. |
| **Day 2** | Wed 21 Oct | Student A | Inspect `src/argus/models/due_demand_b5.py` (lines 555–615); add window-level score export (`window_0_score`..`window_4_score`) and `model_train_source_normal` Leave-One-Out / plug-in Mahalanobis window score export without altering RNG or `development_scores.csv`. | Unit test in `tests/test_due_demand_b5_window_export.py` passing. |
| **Day 3** | Thu 22 Oct | Student A & B | Execute deterministic B5 window-score export across the 3 frozen seeds (`22082026`, `22082027`, `22082028`) $\times$ 2 arms $\times$ 5 SNR conditions. | `results/checkpoints/day37_due_demand_b5_v1/development_window_scores.csv` & `train_normal_window_scores.csv`. |
| **Day 4** | Fri 23 Oct | Student B | Verify byte-level equality of `np.mean(window_scores, axis=1)` against frozen `development_scores.csv` (`max_abs_diff < 1e-12`); run `scripts/check_repository.py` and `scripts/check_leakage.py`. | Verification receipt in `results/experiments/wp1_2_window_aggregation_v1/preflight_parity.json`. |
| **Day 5** | Sat 24 Oct | Student A | Update `src/argus/evaluation/score_standardization.py` to support both `model_train_source_normal` ($n=900$/sec) and `threshold_calibration_source` ($n=20$/sec) under explicit `fit_role` governance flag per `ADR-001`. | Unit tests in `tests/test_score_standardization.py` passing. |
| **Day 6** | Mon 26 Oct | Student A | Run the complete $3 \times 5 \times 2$ (`none`/`zscore`/`iqr` $\times$ `mean`/`max`/`top_k_mean_k2`/`percentile_90`/`trimmed_mean_20` $\times$ 2 fit roles) ablation on the exported $K=5$ window scores. | `results/experiments/wp1_2_window_aggregation_v1/metrics_by_seed.csv` & `summary.csv`. |
| **Day 7** | Tue 27 Oct | Student A & B | Analyse Section `02` window-level score distributions: determine whether anomalies in Section `02` are localized in 1–2 windows (rescued by `max` / `top_k_mean`) or stationary across all 5 windows. | Diagnostic SVG plots + `results/experiments/wp1_2_window_aggregation_v1/section02_window_analysis.md`. |
| **Day 8** | Wed 28 Oct | Student C | Inspect `src/argus/edge/profiling.py` and `src/argus/edge/quantization_parity.py`; write integration test profiling the exact `CompactSectionEncoder` (`38,395` params) on `(1, 1, 198, 64)` input tensor. | `tests/test_b5_edge_profile_and_parity.py` passing. |
| **Day 9** | Thu 29 Oct | Student A & C | Draft `configs/models/pretrained_b4_v1.toml` and design `scripts/run_pretrained_baseline.py` for `WP-1.3` (`yamnet_mobilenet_v1` and `panns_cnn14_compact` on `day21_logmel_cache_v1`). | Config & runner skeleton passing `--help` and dry-run leakage checks. |
| **Day 10** | Fri 30 Oct | All (A/B/C) | Complete **Gate 1 Review**: Lock `WP-1.2` report (`experiment_report.md` + `provenance.json`), verify clean git tree, and sign off **Decision D3 (`ADR-002`)** for Week 3 B4 execution. | Gate 1 review receipt committed on `main`. |

---

## 11. Supervisor & Team Decisions Required

Full details are documented in `docs/roadmap_2026_10_to_2027_03/research_decisions_required.md`:
1. **`D1 (ARGUS-011)`:** Bind Student A, B, and C to named team members in `docs/requirements_traceability_matrix.md` *(Due: Day 1)*.
2. **`D2 (ADR-001)`:** Approve fitting `SectionScoreStandardizer` on `model_train_source_normal` ($n=900$/section) while fitting conservative threshold $\tau$ on `threshold_calibration_source` ($n=60$) *(Due: Day 2)*.
3. **`D3 (ADR-002)`:** Approve storing hash-pinned open-weights B4 pretrained checkpoints in gitignored `data/pretrained/` and evaluating both AudioSet-pretrained and deterministic random-projection frozen encoders *(Due: End of Week 2)*.
4. **`D4 (ADR-003)`:** Approve the single-shot Gate 4 protocol for `normal_validation_source` ($n=300$) and 9-recording centroid adaptation on `reserved_target_adaptation_normal` *(Due: End of Week 8)*.
5. **`D5 (ADR-004)`:** Confirm whether a Raspberry Pi 4 / 3B+ can be borrowed from the MUET CSE Embedded Systems Lab or whether to procure a Raspberry Pi Zero 2 W / Pi 4 within the PKR 32,500 target budget *(Due: End of Week 6)*.

---

## 12. Copy-Paste-Ready Task Decomposition Prompts for Next Work Packages

### Prompt 1 — `WP-1.2`: Window-Level ($K=5$) & Train-Normal Score Export + Full $3 \times 5$ Temporal Aggregation Ablation
```markdown
# TASK: WP-1.2 — Window-Level (K=5) & Train-Normal Score Export and Full 3x5 Standardisation x Temporal Aggregation Ablation

## Objective
Resolve Blockers BLK-001, BLK-002, and BLK-003 identified in Day 39 (`WP-1.1`) by:
1. Extending the B5 evaluation export contract (`src/argus/models/due_demand_b5.py`) to export individual window scores (`window_0_score`..`window_4_score`) for `model_selection_source` (120 recs), `threshold_calibration_source` (120 recs), and Leave-One-Out / plug-in `model_train_source_normal` (2,700 recs) across the 3 frozen seeds (`22082026`, `22082027`, `22082028`), 2 arms, and 5 SNR conditions, WITHOUT altering RNG state or existing `development_scores.csv`.
2. Verifying numerically that the arithmetic mean over the 5 exported window scores matches `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` within `1e-12`.
3. Executing the full 3x5 ablation (`none`, `zscore`, `iqr` x `mean`, `max`, `top_k_mean` [k=2], `percentile_90`, `trimmed_mean_20`) comparing `fit_role = model_train_source_normal` (n=900/section) vs `threshold_calibration_source` (n=20/section) in `results/experiments/wp1_2_window_aggregation_v1/`.

## Non-Negotiable Constraints
- Never access `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, or `final_target_test`.
- Never commit `.pt` or `.onnx` files or personal machine-specific paths.
- Run `python scripts/check_repository.py` and `pytest` before finishing.
```

### Prompt 2 — `WP-1.3`: Baseline B4 (Frozen Pretrained Acoustic Embeddings) on Real Development Audio
```markdown
# TASK: WP-1.3 — Baseline B4 Frozen Pretrained Embeddings Evaluation (`ER-06`)

## Objective
Complete Baseline B4 (`src/argus/models/pretrained_embeddings.py`) on the governed source development log-mel cache (`outputs/representations/day21_logmel_cache_v1/`):
1. Create `configs/models/pretrained_b4_v1.toml` and `scripts/run_pretrained_baseline.py`.
2. Evaluate `yamnet_mobilenet_v1` and `panns_cnn14_compact` using `fit_pretrained_section_references` strictly on `model_train_source_normal` (2,700 recordings) and score `model_selection_source` (120 recordings) and `threshold_calibration_source` (120 recordings) at both window level (K=5) and recording level.
3. Record parameter counts, MACs, Flash footprint, SHA-256 weight provenance, and per-section ROC-AUC/pAUC@0.1/F1/FPR in `results/baselines/wp1_3_pretrained_b4_v1/`.
```

### Prompt 3 — `WP-2.1`: Proposed Model P Domain-Generalisation & Compactness Ablation
```markdown
# TASK: WP-2.1 — Proposed Model P (`SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss`) 3-Seed Ablation

## Objective
Wire `src/argus/models/domain_generalization.py` into a deterministic 3-seed training and evaluation runner (`scripts/run_model_p_experiment.py`) on `outputs/representations/day21_logmel_cache_v1/`:
1. Compare 4 arms across seeds `22082026`, `22082027`, `22082028`:
   - `P0`: B5 Control (standard shuffle + cross-entropy only)
   - `P1`: `SectionBalancedBatchSampler` (`samples_per_section=16`, batch=48) + cross-entropy
   - `P2`: Standard shuffle + `SectionCenterCompactnessLoss` (`center_loss_weight=0.05`)
   - `P3`: `SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss` (`center_loss_weight` in `{0.02, 0.05, 0.10}`)
2. Export both K=5 window scores and recording scores; evaluate whether compacting intra-section normal embeddings resolves the Section `02` calibration inversion.
```

### Prompt 4 — `WP-2.2`: PSD §19 Progressive Noise Ladder with Clean-Reference Covariance Fitting
```markdown
# TASK: WP-2.2 — PSD §19 Progressive DEMAND Noise Ladder & Clean-Reference Covariance Isolation

## Objective
Test Hypotheses H1 and H4 by executing the controlled PSD §19 Noise Ladder (`Step 1` clean, `Step 2` +10 dB at p_mix=0.5, `Step 3` uniform [0, +15] dB at p_mix=0.5, `Step 4` uniform [0, +15] dB + safe gain variation) across 3 seeds:
1. Train the encoder with mixed clean+noisy training batches (`model_train_source_normal` + `demand_training_noise`), but fit `SpectralStandardizer` and Ledoit-Wolf section references (`fit_section_references`) strictly on CLEAN unaugmented `model_train_source_normal` windows.
2. Evaluate across `clean`, `+12 dB`, `+6 dB`, `0 dB`, and `-6 dB` on `model_selection_source` and `threshold_calibration_source`, exporting K=5 window scores to `results/experiments/wp2_2_noise_ladder_v1/`.
```

### Prompt 5 — `WP-3.1`: In-Memory BatchNorm Folding & Per-Channel INT8 Quantisation Parity
```markdown
# TASK: WP-3.1 — In-Memory FP32 vs BN-Folded vs Per-Channel INT8 Quantisation Parity (`ER-12`)

## Objective
Execute `evaluate_fp32_int8_parity` (`src/argus/edge/quantization_parity.py`) and `profile_candidate_architecture` (`src/argus/edge/profiling.py`) on the frozen 3-seed real-audio models (`B5` and `Model P`) using input shape `(1, 1, 198, 64)`:
1. Measure BN-fold maximum absolute error, INT8 mean/min embedding cosine similarity, weight compression ratio (`fp32_weight_bytes / int8_weight_bytes_with_scales`), peak activation arena RAM, MACs, and ROC-AUC / pAUC@0.1 drift on `model_selection_source`.
2. Write complete JSON/CSV/Markdown parity receipts to `results/experiments/wp3_1_int8_quantization_parity_v1/` without writing any `.pt` or `.onnx` files to disk.
```

### Prompt 6 — `WP-3.3`: Lightweight FastAPI Monitoring Service, SQLite Store & Operator Dashboard
```markdown
# TASK: WP-3.3 — Edge-to-API FastAPI Monitoring Service, SQLite Event Store & Dashboard (`ER-13`, `ER-14`)

## Objective
Implement a lightweight, deterministic monitoring service under `src/argus/service/` and `scripts/run_monitoring_service.py`:
1. FastAPI endpoints: `GET /api/v1/health`, `POST /api/v1/score` (accepts a verified 16 kHz mono WAV or 5x2.0s window payload + section ID, runs log-mel extraction + frozen encoder + Mahalanobis + score standardisation + temporal aggregation, compares against calibrated threshold `tau`, logs to SQLite WAL, and returns JSON receipt), and `GET /api/v1/events`.
2. Single-page HTML/SVG operator dashboard at `GET /dashboard` displaying waveform/log-mel spectrogram, window scores (`w_0..w_4`), aggregated score vs threshold `tau`, and recent inspection alerts (strictly reporting acoustic anomaly detection without diagnosing mechanical fault type or RUL).
3. Comprehensive `pytest` API and database integration tests.
```
