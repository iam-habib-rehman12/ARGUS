# Day 39 Experimental Protocol — Recording-Level Score Standardisation and Temporal Aggregation Ablation (`WP-1.1`)

- **Experiment ID:** `day39-temporal-aggregation-and-standardization-ablation-v1`
- **Date:** 2026-10-20 (Asia/Karachi)
- **Protocol Family:** `source_only_domain_generalisation`
- **Base Architecture & Frozen Evidence:** Compact CNN B5 (`due-demand-b5-augmentation-v1`, Day 37 receipt `results/checkpoints/day37_due_demand_b5_v1/report.json`)
- **Governance Status:** Preflight-audited; partial execution on existing frozen recording-level receipts with explicit documentation of input and role-permission blockers for unpersisted window-level and training-normal score tensors.

---

## 1. Research Question and Hypothesis

### Primary Research Question
> **Does recording-level temporal aggregation and score standardisation improve detection performance and operating behaviour compared with the existing unstandardised mean baseline?**

### Testable Hypotheses
- **Hypothesis $H_{4a}$ (Cross-Section Score Standardisation):** Because individual pump sections (`00`, `01`, `02`) exhibit heterogeneous normal Mahalanobis distance locations and dispersions, fitting per-section affine location-scale parameters strictly on permitted normal reference data before pooling scores across sections improves pooled recording-level ROC-AUC, pAUC ($\text{FPR} \le 0.10$), and inter-section threshold calibration balance over unstandardised pooling (`none`).
- **Hypothesis $H_{4b}$ (Temporal Window Aggregation):** Because mechanical pump anomalies may manifest as short-duration transient acoustic impulses within a nominal 10.0-second recording ($K = 5$ non-overlapping 2.0-second windows), order-statistic window reductions (`max`, `top_2_mean`, `top_3_mean`, `percentile_80`, `trimmed_mean`) improve recording-level anomaly ranking over uniform arithmetic `mean` pooling.
- **Null Hypothesis $H_0$:** Neither per-section score standardisation nor alternative window-to-recording aggregation produces a consistent, statistically supported improvement over the unstandardised arithmetic `mean` baseline across the three paired random seeds (`22082026`, `22082027`, `22082028`), or required window-level / training-normal inputs are absent from frozen receipts.

---

## 2. Existing Model and Score Provenance

| Input Artifact | Repository Path | Verified SHA-256 | Role in WP-1.1 |
|---|---|---|---|
| **Project Specification (PSD v2.1)** | `docs/project_specification.md` | `08af7a7e47177fb7c6169ac804c3eae3e38b54229b7a3ebccf7b89ee2a520425` | Defines data roles (§14), scoring & calibration (§21), metrics (§23), and statistical uncertainty (§24). |
| **Primary Split Manifest** | `data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | Immutable assignment of 4,209 MIMII DUE pump WAV recordings into 7 governed split roles. |
| **Leakage Audit Receipt** | `data/splits/mimii_due_pump_primary_v1.leakage.json` | `a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5` | Confirms zero checksum, duplicate, or recording-ID overlap across roles. |
| **Day 21 Log-Mel Lineage** | `outputs/representations/day21_logmel_cache_v1/lineage.csv` | `69e8b40c99b9431712f8fc967f6849cc2a62b3de748702f2a2b9937716a1267d` | Maps 2,940 source-development recordings (`2,700` train normal, `120` selection, `120` calibration) to `14,700` fixed 2.0s windows (`window_index` $\in \{0,1,2,3,4\}$). |
| **Day 23 B5 Scores** | `results/baselines/day23_compact_cnn_development_v1/development_scores.csv` | `1c2ba5faf8b35b80b17f0a6dd5f64cb9b6716b7449e01573c804d366b069ebd9` | Single-seed (`22082026`) recording-level mean-aggregated B5 scores (`240` rows: `120` selection, `120` calibration). |
| **Day 37 Paired B5 Scores** | `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | Three-seed (`22082026`, `22082027`, `22082028`) recording-level mean-aggregated B5 scores across 2 arms and 5 SNR conditions (`7,200` rows). |

---

## 3. Experimental Factors and Mathematical Definitions

### Factor A: Per-Section Score Standardisation (`src/argus/evaluation/score_standardization.py`)
Given recording-level anomaly scores $S_i$ in machine section $s \in \{\texttt{00}, \texttt{01}, \texttt{02}\}$ and normal reference scores $\{S_{j}^{(s)}\}_{j=1}^{N_s}$ from the authorised reference split role:

1. **`none` (Unstandardised Baseline):**
   $$S_i^{\text{std}} = S_i$$
2. **`zscore` (Parametric Mean / Population Standard Deviation):**
   $$\mu_s = \frac{1}{N_s}\sum_{j=1}^{N_s} S_j^{(s)}, \qquad \sigma_s = \sqrt{\frac{1}{N_s}\sum_{j=1}^{N_s}\left(S_j^{(s)} - \mu_s\right)^2}, \qquad S_i^{\text{std}} = \frac{S_i - \mu_s}{\sigma_s + \epsilon}$$
   where `ddof=0` (`np.std(values, ddof=0)`) and $\epsilon = 10^{-8} > 0$ (`near_zero_scale` flagged when $\sigma_s < 10^{-9}$).
3. **`iqr` (Robust Median / Interquartile Range):**
   $$m_s = \operatorname{percentile}_{50}\!\left(\{S_j^{(s)}\}\right), \qquad \operatorname{IQR}_s = \operatorname{percentile}_{75}\!\left(\{S_j^{(s)}\}\right) - \operatorname{percentile}_{25}\!\left(\{S_j^{(s)}\}\right), \qquad S_i^{\text{std}} = \frac{S_i - m_s}{\operatorname{IQR}_s + \epsilon}$$
   where percentiles use NumPy linear interpolation (`np.percentile(values, [25.0, 50.0, 75.0])`) and $\epsilon = 10^{-8} > 0$.

Because $\text{scale}_s + \epsilon > 0$ strictly, both `zscore` and `iqr` are strictly increasing affine transformations within each section $s$, preserving within-section pairwise score ordering, within-section ROC-AUC, and within-section pAUC@0.1 identically to floating-point precision, while altering only cross-section pooled rankings and global threshold alignment.

### Factor B: Window-to-Recording Temporal Aggregation (`src/argus/evaluation/temporal_aggregation.py`)
Given $K = 5$ ordered two-second window anomaly scores $\{s_{i,0}, s_{i,1}, s_{i,2}, s_{i,3}, s_{i,4}\}$ for recording $i$ and descending order statistics $s_{i,(1)} \ge s_{i,(2)} \ge s_{i,(3)} \ge s_{i,(4)} \ge s_{i,(5)}$:

1. **`mean`:** $S_i = \frac{1}{K}\sum_{k=0}^{K-1} s_{i,k}$
2. **`max`:** $S_i = \max_{0 \le k < K} s_{i,k} = s_{i,(1)}$
3. **`top_2_mean`:** $S_i = \frac{1}{\min(2, K)}\sum_{r=1}^{\min(2, K)} s_{i,(r)} = \frac{s_{i,(1)} + s_{i,(2)}}{2}$
4. **`top_3_mean`:** $S_i = \frac{1}{\min(3, K)}\sum_{r=1}^{\min(3, K)} s_{i,(r)} = \frac{s_{i,(1)} + s_{i,(2)} + s_{i,(3)}}{3}$
5. **`percentile_80`:** $S_i = \operatorname{percentile}_{80}\!\left(\{s_{i,0}, \dots, s_{i,K-1}\}\right)$ (linear interpolation; for $K=5$, $0.8 \times (5-1) = 3.2 \implies 0.8\,s_{i,(2)} + 0.2\,s_{i,(1)}$)
6. **`trimmed_mean`:** For $K \ge 3$, drops the single minimum and single maximum window:
   $$S_i = \frac{1}{K - 2}\sum_{r=2}^{K-1} s_{i,(r)} = \frac{s_{i,(2)} + s_{i,(3)} + s_{i,(4)}}{3}$$

---

## 4. Preflight Audit Findings and Input / Role Blockers (Phases 0–2)

Before executing the 18-cell grid, Phase 0–2 verification identified three concrete blockers in the existing repository state:

1. **Blocker 1 — Window-Level Anomaly Scores Are Not Persisted in Frozen Receipts (`15 / 18` cells blocked):**
   - Configuration inspection (`configs/preprocessing/mimii_due_pump_waveform_v1.toml` lines 50–51 and `configs/preprocessing/day21_logmel_cache_v1.toml` line 47) confirms that each 10.0-second recording comprises $K = 5$ non-overlapping 2.0-second windows (`window_index` $\in \{0,1,2,3,4\}$).
   - However, in `src/argus/models/due_demand_b5.py` (lines 808–821 and 935–947) and `src/argus/models/compact_cnn_development.py` (line 367), the 1,200 window-level evaluation scores (`clean_window_scores_ctrl`, `clean_window_scores_aug`, `noisy_window_scores_ctrl`, `noisy_window_scores_aug`) were immediately reduced in-memory via arithmetic `mean` (`aggregate_recording_scores(lineage, ..., 5)`) before writing `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv`.
   - Every existing `development_scores.csv` in `results/` lacks a `window_index` column and stores only recording-level `mean` scores (`240` recordings per condition). Because `.pt` model checkpoints are prohibited by `configs/repository_policy.toml` (`model_state_persisted = false`), computing `max`, `top_2_mean`, `top_3_mean`, `percentile_80`, or `trimmed_mean` on real B5 embeddings is impossible without re-running 3-seed CNN training/inference (prohibited by Phase 0 Rule: *"Do not silently regenerate scores or train a model"*).

2. **Blocker 2 — `model_train_source_normal` Anomaly Scores Are Not Persisted in Frozen Receipts (`2 / 18` canonical cells blocked):**
   - `src/argus/evaluation/score_standardization.py` (`FIT_SCORE_ROLE = "model_train_source_normal"`) and `src/argus/evaluation/temporal_aggregation.py` (`evaluate_scoring_and_aggregation_grid`) require `SectionScoreStandardizer` to be fitted strictly on `model_train_source_normal` (`2,700` recordings / `13,500` windows).
   - However, `src/argus/models/due_demand_b5.py` only extracted training embeddings to fit `SectionReference` (`fit_section_references`) and never invoked `score_known_sections` on `lineage.training_indices` (`model_train_source_normal`). Consequently, `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` contains `0` rows for `model_train_source_normal` (only `model_selection_source` [120 rows/condition] and `threshold_calibration_source` [120 rows/condition] are present).

3. **Blocker 3 — Specification vs. Implementation Discrepancy on Standardisation Fit Role:**
   - **PSD v2.1 §14** (`docs/project_specification.md` lines 390–391) states: *"normal calibration (`threshold_calibration_source`): permitted normal data used for score normalisation and threshold fitting."*
   - **Implementation (`src/argus/evaluation/score_standardization.py` lines 31–43):** Hardcodes `FIT_SCORE_ROLE = "model_train_source_normal"` and places `"threshold_calibration_source"` in `FORBIDDEN_FIT_ROLES`, raising `ScoreStandardizationLeakageError` if calibration normals are passed to `fit_section_score_standardizer()`.
   - **Historical Review Discrepancy (`docs/day37_review.md` line 68):** The historical review reported that applying `score_standardization.py` (`zscore` and `iqr` fitted on `model_train_source_normal`) improved Seed `22082026` Control clean selection ROC-AUC from `0.6292` to `0.6394` (`zscore`) and `0.6408` (`iqr`). Preflight verification proved that `0.6394` and `0.6408` were actually computed by fitting `zscore` and `iqr` on the 60 `threshold_calibration_source` normal recordings (`20` per section) in `day37_due_demand_b5_v1/development_scores.csv`—an operation that raises `ScoreStandardizationLeakageError` in `score_standardization.py`.

---

## 5. Pre-Declared Selection Rule and Evaluation Separation

To evaluate the 1 eligible canonical cell (`mean` + `none`) and audit the 2 diagnostic calibration-normal standardisation cells (`mean` + `zscore`, `mean` + `iqr` fitted on `threshold_calibration_source` normals) without leakage:

1. **Strict Role Separation:**
   - `model_selection_source` (`120` recordings: `60` normal, `60` anomaly; `20` per section) is used **exclusively** for ranking evaluation and method selection.
   - `threshold_calibration_source` normal recordings (`60` normal recordings; `20` per section) are used for conservative normal-only threshold fitting (`fit_conservative_normal_threshold`, target maximum normal $\text{FPR} \le 0.10$) and, in the separately labelled PSD §14 diagnostic track, for per-section normal moment estimation. Calibration anomaly labels (`60` anomaly recordings) are **never** used to select a method, tune parameters, or pick a threshold.
   - Protected roles (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) are unconditionally excluded.
2. **Pre-Declared Candidate Acceptance & Selection Criterion:**
   A candidate scoring configuration is selected to replace the simpler `mean` + `none` baseline if and only if all five conditions hold on `model_selection_source`:
   - **Rule 1 (Data & Governance Validity):** The candidate is computed from verified, non-leaking inputs that satisfy both the PSD specification and the production code contract (`score_standardization.py` / `temporal_aggregation.py`).
   - **Rule 2 (Primary Ranking Gain):** 3-seed mean pooled `roc_auc` on clean `model_selection_source` improves over `mean` + `none`, and 3-seed mean `standardized_pauc_at_0_1` does not degrade by more than `0.005`.
   - **Rule 3 (Cross-Seed Consistency):** The candidate does not degrade pooled `roc_auc` or `standardized_pauc_at_0_1` on a majority of the 3 paired seeds (`22082026`, `22082027`, `22082028`), and the 3-seed paired stratified recording-level 95% bootstrap confidence interval (`5,000` replicates via `draw_stratified_indices`) supports a reliable improvement.
   - **Rule 4 (Section & Operating-Point Safety):** Mean selection `false_positive_rate` across sections stays within a conservative margin ($\le 0.12$) of the nominal $0.10$ calibration target without inducing section blindness.
   - **Rule 5 (Parsimony Tie-Breaker):** If improvements are within statistical noise (95% bootstrap CI spans zero) or unstable across seeds, retain the simpler unstandardised `mean` baseline (`mean` + `none`).
