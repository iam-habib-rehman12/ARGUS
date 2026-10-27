# Day 39 Experiment Report — Reproducible Recording-Level Score Standardisation and Temporal Aggregation Ablation (`WP-1.1`)

- **Experiment ID:** `day39-temporal-aggregation-and-standardization-ablation-v1`
- **Date:** 2026-10-20 (Asia/Karachi)
- **Git Baseline:** `main` @ `a473eca897e53be84dc661b137e04c949a3e9673`
- **Verdict:** **PARTIALLY BLOCKED ON INPUTS / INCONCLUSIVE ON STANDARDISATION — RETAIN UNSTANDARDISED MEAN BASELINE (`mean` + `none`)**

---

## 1. Executive Summary and Preflight Audit Findings

Before executing the 18-cell Factor A (`none`, `zscore`, `iqr`) $\times$ Factor B (`mean`, `max`, `top_2_mean`, `top_3_mean`, `percentile_80`, `trimmed_mean`) ablation grid on the 3-seed Compact CNN B5 experiment (`results/checkpoints/day37_due_demand_b5_v1/`), Phase 0–2 preflight verification identified three concrete input and governance blockers:

1. **Missing Window-Level Scores (`15 / 18` cells blocked):**
   - Although `configs/preprocessing/mimii_due_pump_waveform_v1.toml` (`duration_seconds = 2.0`, `hop_seconds = 2.0`), `configs/preprocessing/day21_logmel_cache_v1.toml` (`expected_windows_per_recording = 5`), and `outputs/representations/day21_logmel_cache_v1/lineage.csv` (`14,700` window rows = `2,940` recordings $\times$ `5` windows, `window_index` $\in \{0,1,2,3,4\}$) define five 2-second windows per 10-second recording, **`results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` stores only recording-level `mean`-aggregated scores** (`7,200` rows = `3` seeds $\times$ `2` arms $\times$ `5` SNR conditions $\times$ `240` recordings).
   - In `src/argus/models/due_demand_b5.py` (lines 808–821, 935–947), the 1,200 window-level scores per condition were immediately reduced via `aggregate_recording_scores(lineage, ..., 5)` (arithmetic `mean`) in memory and discarded before writing `development_scores.csv`.
   - Because `.pt` model checkpoints are not persisted under `configs/repository_policy.toml` (`model_state_persisted = false`), the five non-mean temporal aggregation methods (`max`, `top_2_mean`, `top_3_mean`, `percentile_80`, `trimmed_mean`) cannot be evaluated on real B5 representations without modifying `due_demand_b5.py` and re-running the 3-seed training pipeline. In strict compliance with Phase 0 rules (*"Do not silently regenerate scores or train a model"*), these 15 cells are recorded as `BLOCKED_MISSING_WINDOW_SCORES` / `BLOCKED_MISSING_WINDOW_AND_TRAIN_NORMAL_SCORES`.

2. **Missing `model_train_source_normal` Anomaly Scores (`2 / 18` canonical cells blocked):**
   - `src/argus/evaluation/score_standardization.py` (`FIT_SCORE_ROLE = "model_train_source_normal"`) and `src/argus/evaluation/temporal_aggregation.py` (`evaluate_scoring_and_aggregation_grid`) require `SectionScoreStandardizer` (`zscore` or `iqr`) to be fitted strictly on `model_train_source_normal` normal scores (`2,700` recordings / `13,500` windows).
   - However, `src/argus/models/due_demand_b5.py` never computed Mahalanobis scores (`score_known_sections`) on `lineage.training_indices` and wrote `0` rows of `model_train_source_normal` to `development_scores.csv` (which contains only `model_selection_source` [120 rows/condition] and `threshold_calibration_source` [120 rows/condition]).

3. **Specification vs. Implementation Discrepancy on Standardisation Fit Role:**
   - **PSD v2.1 §14** (`docs/project_specification.md` lines 390–391) specifies that `threshold_calibration_source` (*normal calibration*) is the *"permitted normal data used for score normalisation and threshold fitting."*
   - Conversely, **`src/argus/evaluation/score_standardization.py`** (lines 31–43) hardcodes `FIT_SCORE_ROLE = "model_train_source_normal"` and places `"threshold_calibration_source"` in `FORBIDDEN_FIT_ROLES`, raising `ScoreStandardizationLeakageError` when calibration normals are passed to `fit_section_score_standardizer()`.
   - Furthermore, the historical claim in **`docs/day37_review.md` (line 68)** that `score_standardization.py` improved Seed `22082026` Control clean selection ROC-AUC from `0.6292` to `0.6394` (`zscore`) and `0.6408` (`iqr`) was reproduced bit-for-bit during preflight **only** when fitting `zscore` and `iqr` on the 60 `threshold_calibration_source` normal recording scores (`20` normals per section)—an operation that `score_standardization.py` itself rejects.

To provide complete transparency, this experiment evaluates:
1. **Canonical Eligible Baseline Cell (`1 / 18`):** `mean` + `none` across all 3 seeds (`22082026`, `22082027`, `22082028`), both arms (`due-b5-unaugmented-v1`, `due-b5-demand-augmented-v1`), both split roles (`model_selection_source`, `threshold_calibration_source`), all 5 evaluation conditions (`clean`, `+12 dB`, `+6 dB`, `0 dB`, `-6 dB`), and all sections (`overall`, `00`, `01`, `02`).
2. **Diagnostic Calibration-Normal Standardisation Audit (`2` diagnostic cells):** `mean` + `zscore` and `mean` + `iqr` fitted on the 60 clean `threshold_calibration_source` normal recordings (`20` per section, per PSD §14), audited across all 3 seeds and 5,000 paired stratified bootstrap replicates.

---

## 2. Observed Results

### Table 1: Clean Development Selection Performance (`model_selection_source`, Pooled Overall, $n = 120$ Recordings/Seed)

| Training Arm | Aggregation | Standardisation (Fit Reference) | Seed `22082026` ROC-AUC / pAUC | Seed `22082027` ROC-AUC / pAUC | Seed `22082028` ROC-AUC / pAUC | 3-Seed Mean ROC-AUC $\pm$ SD | $\Delta$ ROC-AUC vs `mean+none` [95% Paired Bootstrap CI] | 3-Seed Mean pAUC@0.1 $\pm$ SD | 3-Seed Mean Recall | 3-Seed Mean FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| **Control (`due-b5-unaugmented-v1`)** | `mean` | `none` (Baseline) | `0.6292` / `0.5863` | `0.6347` / `0.5804` | `0.6558` / `0.5819` | `0.6399` $\pm$ `0.0141` | `0.0000` (Reference) | `0.5828` $\pm$ `0.0030` | `0.3056` | `0.0944` |
| | `mean` | `zscore` (`cal_normal` diag.) | `0.6394` / `0.5877` | `0.6444` / `0.5775` | `0.6589` / `0.5789` | `0.6476` $\pm$ `0.0101` | `+0.0077` `[-0.0082, +0.0240]` | `0.5814` $\pm$ `0.0055` | `0.3500` | `0.1222` |
| | `mean` | `iqr` (`cal_normal` diag.) | `0.6408` / `0.5906` | `0.6489` / `0.5804` | `0.6494` / `0.5833` | `0.6464` $\pm$ `0.0048` | `+0.0065` `[-0.0072, +0.0210]` | `0.5848` $\pm$ `0.0053` | `0.3389` | `0.1111` |
| **Treatment (`due-b5-demand-augmented-v1`)** | `mean` | `none` (Baseline) | `0.6589` / `0.5453` | `0.6353` / `0.5716` | `0.6486` / `0.5731` | `0.6476` $\pm$ `0.0118` | `0.0000` (Reference) | `0.5634` $\pm$ `0.0156` | `0.3278` | `0.1278` |
| | `mean` | `zscore` (`cal_normal` diag.) | `0.6628` / `0.5497` | `0.6428` / `0.5658` | `0.6475` / `0.5731` | `0.6510` $\pm$ `0.0105` | `+0.0034` `[-0.0125, +0.0207]` | `0.5629` $\pm$ `0.0119` | `0.3111` | `0.1333` |
| | `mean` | `iqr` (`cal_normal` diag.) | `0.6578` / `0.5497` | `0.6356` / `0.5716` | `0.6419` / `0.5775` | `0.6451` $\pm$ `0.0114` | `-0.0025` `[-0.0186, +0.0140]` | `0.5663` $\pm$ `0.0146` | `0.3222` | `0.1556` |

### Table 2: Per-Section Breakdown on Clean `model_selection_source` and `threshold_calibration_source` (Control Arm, 3-Seed Mean)

| Split Role | Section | Mode (`mean` +) | Mean ROC-AUC | Mean pAUC@0.1 | Mean Recall | Mean Precision | Mean F1 | Mean FPR | Mean FNR |
|---|---|---|---|---|---|---|---|---|---|
| **`model_selection_source`** | **Section 00** | `none` | `0.6517` | `0.7018` | `0.4833` | `0.8056` | `0.6042` | `0.1167` | `0.5167` |
| | | `zscore` (diag.) | `0.6517` | `0.7018` | `0.4667` | `0.8778` | `0.6083` | `0.0667` | `0.5333` |
| | | `iqr` (diag.) | `0.6517` | `0.7018` | `0.4667` | `0.8519` | `0.6006` | `0.0833` | `0.5333` |
| | **Section 01** | `none` | `0.6258` | `0.5526` | `0.1833` | `0.8056` | `0.2772` | `0.0667` | `0.8167` |
| | | `zscore` (diag.) | `0.6258` | `0.5526` | `0.3500` | `0.6460` | `0.4503` | **`0.2000`** | `0.6500` |
| | | `iqr` (diag.) | `0.6258` | `0.5526` | `0.2833` | `0.6825` | `0.3927` | `0.1333` | `0.7167` |
| | **Section 02** | `none` | `0.6542` | `0.5132` | `0.2500` | `0.7000` | `0.3657` | `0.1000` | `0.7500` |
| | | `zscore` (diag.) | `0.6542` | `0.5132` | `0.2333` | `0.6881` | `0.3463` | `0.1000` | `0.7667` |
| | | `iqr` (diag.) | `0.6542` | `0.5132` | `0.2667` | `0.6833` | `0.3784` | `0.1167` | `0.7333` |
| **`threshold_calibration_source`** | **Section 00** | `none` | `0.5342` | `0.6053` | `0.3000` | `0.6444` | `0.4092` | `0.1667` | `0.7000` |
| | | `zscore` (diag.) | `0.5342` | `0.6053` | `0.2667` | `0.7262` | `0.3898` | `0.1000` | `0.7333` |
| | | `iqr` (diag.) | `0.5342` | `0.6053` | `0.2833` | `0.7103` | `0.4042` | `0.1167` | `0.7167` |
| | **Section 01** | `none` | `0.6917` | `0.6184` | `0.1167` | `0.6667` | `0.1981` | `0.0000` | `0.8833` |
| | | `zscore` (diag.) | `0.6917` | `0.6184` | `0.3333` | `0.7640` | `0.4622` | `0.1000` | `0.6667` |
| | | `iqr` (diag.) | `0.6917` | `0.6184` | `0.2667` | `0.8690` | `0.4021` | `0.0500` | `0.7333` |
| | **Section 02** | `none` | `0.4275` | `0.4825` | `0.0333` | `0.1667` | `0.0556` | `0.1333` | `0.9667` |
| | | `zscore` (diag.) | `0.4275` | `0.4825` | `0.0333` | `0.1667` | `0.0556` | `0.1000` | `0.9667` |
| | | `iqr` (diag.) | `0.4275` | `0.4825` | `0.0333` | `0.1333` | `0.0533` | `0.1333` | `0.9667` |

---

## 3. Direct Answers to Phase 8 Interpretation Questions

1. **Does aggregation improve recording-level ranking over mean pooling?**
   - **Unproven / Blocked by Missing Window Scores:** In the existing repository state, window-level B5 anomaly scores (`window_index` $\in \{0,1,2,3,4\}$) were discarded in memory inside `src/argus/models/due_demand_b5.py` before writing `development_scores.csv`. Only `mean`-pooled recording scores exist on disk. While synthetic unit tests (`tests/evaluation/test_temporal_aggregation.py`) show that `max` and `top_2_mean` outperform `mean` on synthetic single-window spikes, **zero empirical evidence exists yet on real MIMII DUE recordings**.

2. **Does standardisation improve consistency across sections?**
   - **Partially on Section 01 recall, but at the cost of elevated Section 01 false positives and zero fix for Section 02 calibration ranking:** Because positive affine transformations are strictly monotonic within each section, within-section ROC-AUC and pAUC are mathematically invariant (`0.6517`, `0.6258`, `0.6542` on selection; `0.5342`, `0.6917`, `0.4275` on calibration). Fitting `zscore` or `iqr` on the 20 calibration normals per section raises Control Section 01 selection recall from `0.1833` to `0.3500` (`zscore`) and `0.2833` (`iqr`), but simultaneously inflates Section 01 selection FPR from `0.0667` to `0.2000` (`zscore`) and `0.1333` (`iqr`). Moreover, Section 02 calibration recall remains stuck at `0.0333` (`1/20` on one seed, `0/20` on two seeds) because Section 02 calibration anomalies have lower raw Mahalanobis distances than Section 02 calibration normals (`ROC-AUC = 0.4275 < 0.50`).

3. **Does the best method remain competitive across all three seeds?**
   - **No:** While `iqr` (fitted on calibration normals) improved pooled selection ROC-AUC on Seed `22082026` (`+0.0117`) and Seed `22082027` (`+0.0142`) for the Control arm, it **degraded** pooled selection ROC-AUC on Seed `22082028` (`-0.0064`, from `0.6558` down to `0.6494`). On the DEMAND-augmented Treatment arm, `iqr` degraded 3-seed mean ROC-AUC (`0.6476` $\rightarrow$ `0.6451`, `-0.0025`), losing on two of three seeds (`-0.0011` on `22082026` and `-0.0067` on `22082028`).

4. **Does pooled performance conceal a weak section?**
   - **Yes:** Pooled selection ROC-AUC (`~0.64–0.65`) conceals two major section-level weaknesses:
     1. On `model_selection_source`, Section 01 has substantially weaker low-FPR ranking (`pAUC@0.1 = 0.5526`) and high inter-seed variance ($\text{SD} = 0.0663$, ranging from `0.5500` on Seed `22082026` to `0.6775` on Seed `22082028`).
     2. On `threshold_calibration_source`, Section 02 suffers an inverted ranking distribution (`Mean ROC-AUC = 0.4275` on Control, `0.3825` on Treatment; `Mean Recall = 0.0333`), which no monotonic per-section score transformation can repair.

5. **Do ranking improvements translate into better operating-threshold behaviour?**
   - **No:** When both per-section moments ($\mu_s, \sigma_s$ or $m_s, \text{IQR}_s$) and the global 90th-percentile threshold $\tau$ are fitted on the same 60 `threshold_calibration_source` normal recordings (`20` per section), small-sample quantile overfitting ($n=20$ per section) causes out-of-sample `model_selection_source` overall FPR to drift upward from `0.0944` (`none`, compliant with $\le 0.10$) to `0.1222` (`zscore`) and `0.1111` (`iqr`) on Control, and from `0.1278` (`none`) to `0.1333` (`zscore`) and `0.1556` (`iqr`) on Treatment.

6. **Is any observed improvement large relative to its uncertainty?**
   - **No (Statistically Inconclusive):** Across 5,000 stratified recording-level bootstrap replicates (`draw_stratified_indices`), every 95% confidence interval for $\Delta\text{ROC-AUC}$ and $\Delta\text{pAUC@0.1}$ spans zero:
     - Control `zscore - none`: $\Delta\text{ROC-AUC} = +0.0077$ `[-0.0082, +0.0240]`, $\Delta\text{pAUC@0.1} = -0.0015$ `[-0.0297, +0.0258]`
     - Control `iqr - none`: $\Delta\text{ROC-AUC} = +0.0065$ `[-0.0072, +0.0210]`, $\Delta\text{pAUC@0.1} = +0.0019$ `[-0.0171, +0.0229]`
     - Treatment `zscore - none`: $\Delta\text{ROC-AUC} = +0.0034$ `[-0.0125, +0.0207]`, $\Delta\text{pAUC@0.1} = -0.0005$ `[-0.0273, +0.0195]`
     - Treatment `iqr - none`: $\Delta\text{ROC-AUC} = -0.0025$ `[-0.0186, +0.0140]`, $\Delta\text{pAUC@0.1} = +0.0029$ `[-0.0117, +0.0175]`

7. **Does the result justify changing the default scoring pipeline?**
   - **No:** By Pre-Declared Selection Rules 1, 3, 4, and 5 in `protocol.md`, changing the default scoring pipeline is **rejected**. The simpler unstandardised `mean` baseline (`mean` + `none`) is retained as the active frozen default.

8. **Does the result support a research claim, or merely suggest a candidate for further validation?**
   - It **refutes** the single-seed (`22082026`) optimistic interpretation in `docs/day37_review.md` (line 68) by showing that calibration-normal standardisation does not generalize across all 3 seeds or both training arms, and identifies the exact architectural prerequisite needed to test genuine window-level aggregation (`max`, `top_2_mean`, etc.) and large-sample training-normal standardisation (`n = 900` normals/section in `model_train_source_normal`).

---

## 4. Separation of Findings

- **Observed Results:**
  - Only `1 / 18` canonical grid cells (`mean` + `none`) can be computed from `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv`.
  - In the diagnostic PSD §14 calibration-normal fit (`n=20` normals/section), 3-seed mean Control selection ROC-AUC shifts from `0.6399` (`none`) to `0.6476` (`zscore`) and `0.6464` (`iqr`), while Treatment selection ROC-AUC shifts from `0.6476` (`none`) to `0.6510` (`zscore`) and `0.6451` (`iqr`).
- **Statistical Interpretation:**
  - All 3-seed paired bootstrap 95% confidence intervals cross zero. Observed shifts (`-0.0025` to `+0.0077`) are well inside sampling uncertainty and accompanied by degraded selection FPR (`0.1111`–`0.1556` vs `0.0944`).
- **Engineering Implications:**
  - Before any future experiment can legitimately evaluate `temporal_aggregation.py` or `score_standardization.py` (`FIT_SCORE_ROLE = "model_train_source_normal"`), the B5 experiment runner must be updated to persist window-level scores (`window_index` $\in \{0,1,2,3,4\}$) for `model_train_source_normal` (`13,500` windows), `model_selection_source` (`600` windows), and `threshold_calibration_source` (`600` windows), and the role-permission discrepancy between PSD §14 and `score_standardization.py` must be formally resolved via an Architecture Decision Record (ADR).
- **Unresolved Hypotheses:**
  - Hypothesis $H_{4b}$ (whether `max` or `top_2_mean` window aggregation improves detection of transient pump faults on real audio) and Hypothesis $H_{4a}$ under large-sample training-normal moments ($n=900$ per section) remain **UNVERIFIED** pending window-level score export.

---

## 5. Artifacts and Plots Note

- **Generated Plots:**
  - [`per_section_performance.svg`](file:///D:/FYP/Argus/results/experiments/day39_temporal_aggregation_v1/per_section_performance.svg) — 3-seed mean selection Recall and FPR across `overall`, Section `00`, Section `01`, and Section `02`.
  - [`seed_paired_differences.svg`](file:///D:/FYP/Argus/results/experiments/day39_temporal_aggregation_v1/seed_paired_differences.svg) — Per-seed point differences and 3-seed 95% paired stratified bootstrap confidence intervals.
- **Legitimate Omission of Window-Aggregation Plot:**
  - In accordance with Phase 7 (*"If an artifact cannot be produced legitimately, explain why rather than generating a placeholder that appears to contain results"*), a multi-aggregator (`mean` vs `max` vs `top_2_mean` vs `top_3_mean` vs `percentile_80` vs `trimmed_mean`) bar chart was intentionally **not** generated because the 5 non-mean window aggregators are blocked by missing window-level scores in `day37_due_demand_b5_v1/development_scores.csv`.
