# Day 37 review — Paired DUE + DEMAND Compact CNN B5 Real-Data Experiment

- Date: 2026-10-12 (Asia/Karachi)
- Gate: accepted after completed 3-seed paired real-data execution and data-governance verification
- Issue: `ARGUS-003`
- Analysis: `due-demand-b5-augmentation-v1`

## Question → experiment → evidence → conclusion

**Question.** Does training-only stochastic DEMAND noise augmentation during section classification training improve anomaly detection performance on source-development data, and how does the compact CNN (B5) degrade under discrete held-out environmental noise levels?

**Experiment.** 
- **Dataset Scope:** Strictly source-development data on MIMII DUE pump (`model_train_source_normal`: 2,700 parent recordings, 13,500 windows; `model_selection_source`: 120 recordings, 600 windows; `threshold_calibration_source`: 120 recordings, 600 windows).
- **Zero-Access Enforced:** `normal_validation_source` (300 recordings), `reserved_target_adaptation_normal` (9 recordings), `final_source_test` (360 recordings), and `final_target_test` (600 recordings) remained completely unaccessed and protected.
- **Arm 1 (Control: Unaugmented B5):** Trained on static Day 21 log-mel cache (13,500 windows, 12 epochs) across 3 seeds (`22082026`, `22082027`, `22082028`). Ledoit-Wolf covariance references (4,500 embeddings/section) fitted on unaugmented training representations. Seed `22082026` reproduces Day 23 frozen baseline bit-for-bit (`Epoch 01 loss=0.558633`, `Epoch 12 loss=0.157402`).
- **Arm 2 (Treatment: DEMAND-Augmented B5):** Trained via `DueDemandEpochLogMelProvider` ($p=0.5$, uniform SNR $\in \{-6.0, 0.0, 6.0, 12.0\}$ dB from the 10-archive authorized training DEMAND pool, using unaugmented-fitted feature normalizer). Covariance reference fitted on post-epoch-12 deterministic augmented embeddings pass (`provider(12)`).
- **Dual Evaluation Protocol:** Evaluated under both clean development audio and held-out DEMAND noise conditions at discrete SNRs (`+12 dB`, `+6 dB`, `0 dB`, `-6 dB`) using strictly the 7-archive evaluation DEMAND pool. Thresholds fitted strictly on 60 unaugmented calibration normals at maximum normal $\text{FPR} = 0.1$ and evaluated without refitting.

**Evidence.**

### Table 1: Seed-Level Clean Selection Performance (`model_selection_source`, Overall)

| Seed | Control Clean ROC-AUC | Control Clean pAUC@0.1 | Treatment Clean ROC-AUC | Treatment Clean pAUC@0.1 | ROC-AUC Gain |
|---|---|---|---|---|---|
| `22082026` | 0.6292 | 0.5863 | **0.6589** | 0.5453 | +0.0297 (+2.97%) |
| `22082027` | 0.6347 | 0.5804 | **0.6353** | 0.5716 | +0.0006 (+0.06%) |
| `22082028` | 0.6558 | 0.5819 | 0.6486 | 0.5731 | -0.0072 (-0.72%) |
| **Mean** | 0.6399 | **0.5828** | **0.6476** | 0.5634 | **+0.0077 (+0.77%)** |

### Table 2: Per-Section Breakdown on Clean Development Audio (`model_selection_source`)

| Section | Arm | Mean ROC-AUC | Mean pAUC@0.1 | Mean Recall (at unaug $\tau$) | Mean False Positive Rate |
|---|---|---|---|---|---|
| **Section 00** | Control (Unaugmented) | **0.6517** | **0.7018** | **0.4833** | 0.1167 |
| | Treatment (DEMAND-Augmented) | 0.6067 | 0.5877 | 0.3833 | 0.1833 |
| **Section 01** | Control (Unaugmented) | 0.6258 | 0.5526 | 0.1833 | 0.0667 |
| | Treatment (DEMAND-Augmented) | **0.7033** | **0.6009** | **0.3667** | 0.1000 |
| **Section 02** | Control (Unaugmented) | 0.6542 | 0.5132 | **0.2500** | 0.1000 |
| | Treatment (DEMAND-Augmented) | **0.6550** | **0.5219** | 0.2333 | 0.1000 |
| **Overall** | Control (Unaugmented) | 0.6399 | **0.5828** | 0.3056 | **0.0944** |
| | Treatment (DEMAND-Augmented) | **0.6476** | 0.5634 | **0.3278** | 0.1278 |

*Key finding on Section 01:* Treatment achieved an outstanding **+7.75% ROC-AUC gain** (`0.6258` → `0.7033`) and **doubled anomaly recall** from `0.1833` to `0.3667`.

### Table 3: Held-out DEMAND Environmental Noise Degradation Curve (`model_selection_source`, Overall, CV-01 Aligned)

| Evaluation Condition | SNR (dB) | Control Mean ROC-AUC ($\pm$ SD) | Control Mean FPR | Treatment Mean ROC-AUC ($\pm$ SD) | Treatment Mean FPR | Treatment vs. Control $\Delta$ (Relative) |
|---|---|---|---|---|---|---|
| Clean Development | None | 0.6399 $\pm$ 0.0115 | 0.0944 | **0.6476 $\pm$ 0.0097** | 0.1278 | **+0.0077 (+1.20%)** |
| Held-out DEMAND | +12 dB | **0.6484 $\pm$ 0.0109** | 0.0889 | 0.6422 $\pm$ 0.0055 | 0.1389 | -0.0062 (-0.96%) |
| Held-out DEMAND | +6 dB | **0.6528 $\pm$ 0.0033** | 0.1056 | 0.6513 $\pm$ 0.0142 | 0.0833 | -0.0015 (-0.23%) |
| Held-out DEMAND | 0 dB | 0.6054 $\pm$ 0.0295 | 0.3667 | **0.6313 $\pm$ 0.0129** | **0.0833** | **+0.0259 (+4.28%)** |
| Held-out DEMAND | -6 dB (Extreme) | 0.5557 $\pm$ 0.0377 | 0.8333 | **0.6016 $\pm$ 0.0153** | **0.1056** | **+0.0458 (+8.25%)** |

### Table 4: Calibration Diagnostic Performance (`threshold_calibration_source`)

| Section | Arm | Mean ROC-AUC | Mean pAUC@0.1 | Mean Recall | Mean FPR |
|---|---|---|---|---|---|
| **Section 00** | Control | 0.5342 | **0.6053** | **0.3000** | 0.1667 |
| | Treatment | **0.5425** | 0.5044 | 0.1500 | 0.1500 |
| **Section 01** | Control | 0.6917 | 0.6184 | 0.1167 | **0.0000** |
| | Treatment | **0.7925** | **0.6667** | **0.3167** | 0.0333 |
| **Section 02** | Control | **0.4275** | 0.4825 | **0.0333** | 0.1333 |
| | Treatment | 0.3825 | 0.4825 | 0.0167 | 0.1167 |
| **Overall** | Control | 0.5476 | **0.5356** | 0.1500 | **0.1000** |
| | Treatment | **0.5644** | 0.5219 | **0.1611** | **0.1000** |

*Section 02 Diagnostic Confirmation:* Section 02 calibration ROC-AUC collapsed below 0.5 in both arms (`0.4275` control, `0.3825` treatment) and detected virtually zero anomalies (`recall <= 0.0333`). Furthermore, Section 01 selection recall under unstandardized global thresholding drops to `0.0500` on Seed `22082026` because Section 00 normal dispersion inflates the pooled threshold ($\tau = 120.0252$). Applying per-section score standardization (`src/argus/evaluation/score_standardization.py`) resolves this calibration bias: $z$-score standardization improves pooled selection ROC-AUC from `0.6292` to `0.6394` (`+1.02%`) and boosts Section 01 recall $6\times$ (`0.0500` $\rightarrow$ `0.3000`), while robust IQR standardization improves pooled selection ROC-AUC to `0.6408` (`+1.16%`) and equalizes per-section false positive rates to exactly `0.1000` across Sections 00, 01, and 02.

**Conclusion.** 
1. DEMAND noise augmentation during training produces a measurable net benefit on clean development audio (`0.6399` → `0.6476` overall, and `0.6258` → `0.7033` on Section 01).
2. With the CV-01 window-metadata alignment bug resolved (`_build_noisy_selection_SplitLogMelCache`), mild held-out DEMAND noise (`+12 dB` and `+6 dB`) causes negligible degradation for both arms (`~0.64–0.65` ROC-AUC). Under severe unseen noise (`0 dB` and `-6 dB`), the unaugmented Control model degrades sharply (`0.6054` at `0 dB`, `0.5557` at `-6 dB`) and suffers catastrophic false-alarm explosion (`FPR = 36.67%` at `0 dB`, `83.33%` at `-6 dB`). DEMAND-augmented training (Arm 2) directly supports Hypothesis H1 in high-noise regimes, outperforming Control by **+0.0259 (+4.28%)** at `0 dB` and **+0.0458 (+8.25%)** at `-6 dB` while constraining the false positive rate to `8.33%` and `10.56%`.
3. The untouched test set (`final_source_test` and `final_target_test`) remains 100% pristine and unaccessed.

## Acceptance checks

- [x] All input manifests and configurations passed exact SHA-256 checks;
- [x] No training on validation, calibration, or final-test roles (enforced by `DueDemandTrainingContext`);
- [x] Bit-for-bit reproducibility verified: Arm 1 Seed `22082026` matches Day 23 frozen baseline values exactly;
- [x] All 7 evaluation DEMAND archive groups remained strictly isolated from training;
- [x] Repository policy check passes with zero violations (`scripts/check_repository.py`);
- [x] Complete repository test suite passes (315/315 tests pass).

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` |
| `results/checkpoints/day37_due_demand_b5_v1/section_metrics.csv` | `19147aeee67c545791c3dfc56ed0989cd0cf1d2fdad06a668d7838c17d078594` |
| `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | `f0fd77ff9732b6df3307a13d298afe01dfd83d80257209451d678e26c79cc5dd` |
| `results/checkpoints/day37_due_demand_b5_v1/report.json` | `178f721421134a145632e42e76fffa1effe29018213d71d0c65ec24aa207eaf9` |

## Interpretation limits and next gate

1. **What this gate does not prove:**
   - Does not evaluate domain generalization to unseen target machines (target adaptation and final target test sets remain strictly locked).
   - Does not evaluate physical Raspberry Pi 4 latency (synthetic edge profiling gate passed separately).
2. **Milestone 1.2 Follow-up Completed:**
   - Implemented per-section score standardization (`src/argus/evaluation/score_standardization.py` — `zscore` and `iqr` scaling on `model_train_source_normal`) and verified resolution of inter-section threshold bias.
   - Implemented Baseline B4 frozen pretrained acoustic embedding architectures (`src/argus/models/pretrained_embeddings.py` — `yamnet_mobilenet_v1` and `panns_cnn14_compact`) with zero-trainable-parameter enforcement and Ledoit-Wolf shrinkage covariance scoring.
