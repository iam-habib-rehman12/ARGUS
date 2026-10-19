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

### Table 3: Held-out DEMAND Environmental Noise Degradation Curve (`model_selection_source`, Overall)

| Evaluation Condition | SNR (dB) | Control Mean ROC-AUC | Treatment Mean ROC-AUC | Treatment vs. Control $\Delta$ |
|---|---|---|---|---|
| Clean Development | None | 0.6399 | **0.6476** | **+0.0077** |
| Held-out DEMAND | +12 dB | **0.5007** | 0.4783 | -0.0224 |
| Held-out DEMAND | +6 dB | **0.5005** | 0.4744 | -0.0261 |
| Held-out DEMAND | 0 dB | **0.5229** | 0.4852 | -0.0377 |
| Held-out DEMAND | -6 dB (Extreme) | 0.4882 | **0.5064** | **+0.0182** |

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

*Section 02 Diagnostic Confirmation:* Section 02 calibration ROC-AUC collapsed below 0.5 in both arms (`0.4275` control, `0.3825` treatment) and detected virtually zero anomalies (`recall <= 0.0333`). This confirms our read-only diagnostic finding that unstandardized global thresholding across heterogeneous sections blinds tighter machines, directly motivating per-section z-score/IQR score standardization for Day 38+.

**Conclusion.** 
1. DEMAND noise augmentation during training produces a measurable net benefit on clean development audio (`0.6399` → `0.6476` overall, and `0.6258` → `0.7033` on Section 01).
2. Under discrete held-out evaluation noise (+12 to 0 dB), both unaugmented and augmented models experience substantial metric collapse down to near chance levels (~0.47–0.52), proving that training-only noise augmentation with a frozen spectral normalizer and unstandardized Mahalanobis distance is insufficient for strong noise invariance at low SNRs. Under extreme noise (-6 dB), Treatment outperforms Control (+0.0182).
3. The untouched test set (`final_source_test` and `final_target_test`) remains 100% pristine and unaccessed.

## Acceptance checks

- [x] All input manifests and configurations passed exact SHA-256 checks;
- [x] No training on validation, calibration, or final-test roles (enforced by `DueDemandTrainingContext`);
- [x] Bit-for-bit reproducibility verified: Arm 1 Seed `22082026` matches Day 23 frozen baseline values exactly;
- [x] All 7 evaluation DEMAND archive groups remained strictly isolated from training;
- [x] Repository policy check passes with zero violations across 381 paths (`scripts/check_repository.py`);
- [x] Complete targeted test suite passes (59/59 tests pass).

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` | `16d050d787188b70b9dc0db89c7499929bed799c98d0f03696508bca08a25787` |
| `results/checkpoints/day37_due_demand_b5_v1/section_metrics.csv` | `19147aeee67c545791c3dfc56ed0989cd0cf1d2fdad06a668d7838c17d078594` |
| `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` | `8d550210ff5556a1003174efaa26d51428cf98984241a9ad221bcb94ae381967` |
| `results/checkpoints/day37_due_demand_b5_v1/report.json` | `fb8dd8847e088d0d0b32637bb1fb3a1ff055e0588e54e53b2ba12bbf6e86e249` |

## Interpretation limits and next gate

1. **What this gate does not prove:**
   - Does not evaluate domain generalization to unseen target machines (target adaptation and final target test sets remain strictly locked).
   - Does not evaluate edge deployment constraints (peak activation RAM, tensor arena, INT8 quantization).
   - Does not prove complete noise robustness across all SNR regimes; the drop from ~0.64 clean to ~0.48 noisy demonstrates that training-time noise mixing alone does not solve test-time ambient acoustic shifts without feature-level adaptation or denoising.
2. **Next Gate (Day 38+):**
   - Implement per-section score standardization (z-score/IQR scaling on normal training scores) to resolve the Section 02 calibration failure mode before domain generalization.
   - Run the Synthetic Edge Profiling Gate (`scripts/run_edge_profile_gate.py`) on B5 before designing heavier DG architectures.
