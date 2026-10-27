# Technical & Scientific Blocker Register (`blocker_register.md`)

**Project:** Argus — Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring  
**Audit Baseline:** Commit `a473eca897e53be84dc661b137e04c949a3e9673` (20 October 2026)  

---

## Summary of Active Blockers

| Blocker ID | Title | Severity | Affected Work Packages | Current Status | Resolution Target |
|---|---|---|---|---|---|
| **BLK-001** | Missing window-level ($K=5$) scores in B5 Day 23 & Day 37 artifacts | **CRITICAL** | `WP-1.2` (Temporal Aggregation Ablation) | Open | Week 1 (Days 2–4) |
| **BLK-002** | Missing `model_train_source_normal` scores in exported score tables | **HIGH** | `WP-1.2` (Compliant Score Standardisation) | Open | Week 1 (Days 2–4) |
| **BLK-003** | Governance specification conflict: PSD §14 vs. `score_standardization.py` fit role | **HIGH** | `WP-1.1`, `WP-1.2`, `WP-2.*` | Open (Requires ADR) | Week 1 (Day 1) |
| **BLK-004** | Section `02` anomaly score inversion (`ROC-AUC = 0.365–0.423` on calibration) | **HIGH** | `WP-1.2`, `WP-1.3`, `WP-2.1` | Diagnosed in Day 38/39 | Weeks 2–6 |
| **BLK-005** | Baseline B4 (`pretrained_embeddings.py`) lacks real-audio runner & weights | **HIGH** | `WP-1.3` (Baseline B4 Completion) | Open | Weeks 3–4 |
| **BLK-006** | DEMAND augmentation (`day37`) degraded B5 noisy ROC-AUC (`-0.006` to `-0.025`) | **HIGH** | `WP-2.1`, `WP-2.2` (Noise Robustness H1/H4) | Diagnosed in Day 37/39 | Weeks 5–8 |
| **BLK-007** | Model P (`domain_generalization.py`) not wired into real-audio training driver | **MEDIUM** | `WP-2.1`, `WP-2.3` (Model P Ablation H2/H3) | Open | Weeks 5–9 |
| **BLK-008** | Target-domain adaptation & evaluation roles locked until Gate 4 / Gate 6 | **GOVERNANCE** | `WP-2.3`, `WP-4.1` (Domain Shift $\Delta_{\text{domain}}$) | Enforced by Design | Weeks 9 & 16 |
| **BLK-009** | No physical edge SBC (Raspberry Pi 4 / Zero 2 W) benchmarked yet | **HIGH** | `WP-3.2` (Physical Device Profiling) | Open (Hardware Procurement) | Weeks 11–13 |
| **BLK-010** | FastAPI service, SQLite persistence, and dashboard UI are unimplemented (`0%`) | **MEDIUM** | `WP-3.3` (Edge-to-API Demo System) | Open | Weeks 14–15 |

---

## Detailed Blocker Specifications & Engineering Remediation Plans

### `BLK-001` — Missing Window-Level ($K=5$) Scores in B5 Artifacts
- **Forensic Evidence:** `src/argus/models/due_demand_b5.py` (line 582) and `src/argus/models/compact_cnn_development.py` compute `window_scores` of shape `(N_recordings, 5)` via `score_known_sections(...)`, but immediately collapse them via `np.mean(window_scores, axis=1)` before writing `development_scores.csv`.
- **Impact:** Blocks all 20 non-mean cells (`max`, `top_k_mean`, `percentile_90`, `trimmed_mean_20`) of the Temporal Aggregation Ablation (`WP-1.1` / `WP-1.2`).
- **Remediation (`WP-1.2`):** Extend the B5 evaluation export contract to write `development_window_scores.csv` (or columns `window_0_score` .. `window_4_score` alongside `recording_mean_score`) without altering the RNG state, training loop, or existing `development_scores.csv` schema.

### `BLK-002` — Missing `model_train_source_normal` Scores in Exported Artifacts
- **Forensic Evidence:** In `src/argus/models/due_demand_b5.py` (lines 560–578), Ledoit-Wolf section references (`fit_section_references`) are fitted on `train_embeddings` (`model_train_source_normal`, 13,500 windows = 2,700 recordings $\times$ 5 windows), but `score_known_sections` is only invoked on `selection_embeddings` and `calibration_embeddings`.
- **Impact:** Prevents fitting `SectionScoreStandardizer` (`src/argus/evaluation/score_standardization.py`, which requires `model_train_source_normal`) without re-running forward inference on the 2,700 training recordings. Also prevents measuring whether Leave-One-Out (LOO) vs. plug-in Ledoit-Wolf scoring on training data introduces optimistic scale shrinkage.
- **Remediation (`WP-1.2`):** During the B5 window-score export run, compute and export `train_normal_window_scores.csv` (2,700 recordings $\times$ 5 windows) so `SectionScoreStandardizer` can be fitted on `model_train_source_normal` with $n=900$ normal recordings per section (eliminating the $n=20$/section finite-sample variance observed in Day 39).

### `BLK-003` — Governance Specification Conflict: PSD §14 vs. `score_standardization.py`
- **Forensic Evidence:**
  - `docs/project_specification.md` §14 (line 552) assigns score-standardisation fitting to `threshold_calibration_source` normal records ($n=60$, 20 per section).
  - `src/argus/evaluation/score_standardization.py` (line 26) hardcodes `ALLOWED_FIT_ROLE = "model_train_source_normal"` ($n=2,700$, 900 per section) and raises `ScoreStandardizationLeakageError` if `threshold_calibration_source` is passed.
- **Empirical Finding from Day 39:** Fitting `zscore`/`iqr` on only $n=20$ normal calibration recordings per section causes out-of-sample FPR on `model_selection_source` to inflate from `0.0944` (`none`) to `0.1222` (`zscore`) and `0.1111` (`iqr`) on clean audio (and up to `0.1389` at `0 dB` SNR). Fitting section location/scale on $n=900$ `model_train_source_normal` recordings per section while keeping conservative threshold $\tau$ calibration on `threshold_calibration_source` ($n=60$) is statistically superior and preserves zero leakage.
- **Remediation:** Adopt Architecture Decision Record **ADR-001** (see `research_decisions_required.md` Decision D2) to formally harmonise PSD §14 and `score_standardization.py`, comparing both fit roles in `WP-1.2`.

### `BLK-004` — Section `02` Anomaly Score Inversion
- **Forensic Evidence:** In `results/baselines/day23_compact_cnn_development_v1/` and `results/checkpoints/day37_due_demand_b5_v1/`, Section `01` achieves `0.8375`–`0.8550` ROC-AUC on `model_selection_source`, whereas Section `02` achieves only `0.5300`–`0.5450` on `model_selection_source` and **inverts** to `0.3650`–`0.4225` on `threshold_calibration_source`.
- **Root Cause:** B5 trains a 3-class section classifier (`00`, `01`, `02`). If Section `02` normal pump recordings contain higher stationary background variability or transient valve/impeller clicks that overlap acoustic features of other sections, the pre-classifier linear layer (`128`-D) projects normal variations along high-variance directions, inflating squared Mahalanobis distance on normal calibration clips while smoothing out brief transient anomalies when averaged across 5 windows.
- **Remediation:** Test three orthogonal hypotheses in sequence:
  1. `WP-1.2`: Does `max`, `top_k_mean` ($k=2$), or `percentile_90` window aggregation rescue transient anomalies in Section `02` that were diluted by 5-window arithmetic averaging?
  2. `WP-1.3`: Does Baseline B4 (frozen pretrained YAMNet/PANNs embeddings, which do not rely on 3-section cross-entropy classification) eliminate Section `02` inversion?
  3. `WP-2.1`: Does `SectionCenterCompactnessLoss` (`src/argus/models/domain_generalization.py`) compact intra-section normal embeddings in Section `02`?

### `BLK-005` — Baseline B4 (`pretrained_embeddings.py`) Missing Real-Audio Execution
- **Forensic Evidence:** `src/argus/models/pretrained_embeddings.py` implements `FrozenPretrainedAudioEncoder` (`yamnet_mobilenet_v1` and `panns_cnn14_compact`) with deterministic fallback initialization (`deterministic_frozen_init:seed_22082026`) when `checkpoint_path=None`. However, a random/orthogonal initialized frozen CNN is a random projection, **not** a genuinely pretrained AudioSet representation, and no real-audio evaluation script has been run.
- **Remediation (`WP-1.3`):** Obtain supervisor/owner sign-off on pinning one open-licensed pretrained checkpoint (e.g., Apache-2.0 YAMNet or MIT PANNs CNN14 compact weights) outside Git in `data/pretrained/` with SHA-256 verification, build `scripts/run_pretrained_baseline.py`, and evaluate B4 on `day21_logmel_cache_v1`.

### `BLK-006` — Naive DEMAND Waveform Augmentation Degrades B5 Noisy ROC-AUC
- **Forensic Evidence:** In Day 37 (`results/checkpoints/day37_due_demand_b5_v1/report.md`), mixing DEMAND noise at 100% probability ($p_{\text{mix}}=1.0$, uniform SNR $\in [-6, +12]\text{ dB}$) reduced clean `model_selection_source` ROC-AUC from `0.6456` to `0.6396` and reduced `-6 dB` ROC-AUC from `0.5879` to `0.5629`.
- **Root Cause:** (1) `SpectralStandardizer` and `fit_section_references` were affected by unconditional heavy noise distortion ($p_{\text{mix}}=1.0$ down to $-6\text{ dB}$), broadening the normal covariance ellipsoid $\hat{\Sigma}_s$ so anomalies appear normal; (2) PSD §19 specifies a **progressive noise ladder** (Step 1: clean; Step 2: fixed $+10\text{ dB}$; Step 3: uniform $[0, +15]\text{ dB}$ with $p_{\text{mix}}=0.5$; Step 4: SNR + safe gain variation), whereas Day 37 jumped straight to unconditional $[-6, +12]\text{ dB}$ mixing without fitting normalizers/references strictly on clean normal windows.
- **Remediation (`WP-2.2`):** Execute the controlled PSD §19 Noise Ladder (`H1`/`H4`) with $p_{\text{mix}} \in \{0.3, 0.5\}$, SNR $\in [0, +15]\text{ dB}$, and **clean-only reference covariance fitting** (training the encoder with mixed clean+noisy batches so representations become noise-invariant, while fitting $\hat{\mu}_s, \hat{\Sigma}_s^{-1}$ strictly on unaugmented `model_train_source_normal` embeddings).
