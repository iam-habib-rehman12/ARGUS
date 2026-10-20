# Day 38 review — Modular PSD Group B/C/D/E/H Building Blocks & Parity Verification

- Date: 2026-10-20 (Asia/Karachi)
- Gate: accepted after unit/integration verification across all 4 modular extensions
- Issue: `ARGUS-043`
- Analysis: `day38-modular-psd-extensions-v1`

## Question → implementation → evidence → conclusion

**Question.** How can we close the remaining algorithmic and edge-readiness gaps in the PSD v2.1 experiment matrix (Group B Step 4 Noise+Gain, Group C Domain Generalisation, Group E Temporal Window Aggregation, and Group H FP32 vs. INT8 Quantization Parity) through small, decoupled, zero-leakage modules that do not mutate frozen baseline receipts?

**Implementation.**
1. **Group E — Recording-Level Temporal Window Aggregation (`src/argus/evaluation/temporal_aggregation.py`):**
   - Implemented `reduce_window_scores`, `aggregate_windows_to_recordings`, and `evaluate_scoring_and_aggregation_grid` supporting 6 deterministic window-to-recording reduction rules (`mean`, `max`, `top_2_mean`, `top_3_mean`, `percentile_80`, `trimmed_mean`) composed with `SectionScoreStandardizer` (`none`, `zscore`, `iqr`).
   - Enforces window completeness (`0..K-1`), recording metadata consistency, and unconditional rejection of protected holdout roles (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`).
2. **Group B Step 4 — Clipping-Safe Noise + Gain Variation (`src/argus/audio/due_demand_augmentation.py`):**
   - Added `apply_safe_gain_variation` and optional `gain_db_range: tuple[float, float] | None = None` to `DueDemandTrainingDataset`.
   - Preserves 100% bit-for-bit identity when `gain_db_range is None` (default), while supporting uniform dB gain perturbation with IEEE-754 float32 peak-ceiling anti-clipping protection (`peak <= 0.99`) and full provenance tracking (`requested_gain_db`, `achieved_gain_db`, `gain_clipping_prevented`).
3. **Group C (`ER-07`) — Proposed Model P Domain-Generalisation Mechanisms (`src/argus/models/domain_generalization.py`):**
   - Implemented `SectionBalancedBatchSampler` (deterministic epoch-keyed mini-batch sampler guaranteeing exact equal counts of Sections `00`, `01`, and `02` in every batch, strictly restricted to `model_train_source_normal` normal samples).
   - Implemented `SectionCenterCompactnessLoss` (learnable normalized section centroids pulling intra-section normal embeddings together via $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{center}} \mathcal{L}_{\text{compact}}$ before Ledoit-Wolf Mahalanobis scoring).
4. **Group H (`ER-12` / `ENG-03`) — In-Memory FP32 vs. INT8 Quantization & Numerical Parity Engine (`src/argus/edge/quantization_parity.py`):**
   - Implemented `fold_batch_norm_into_conv` (exact analytical fusion of frozen `Conv2d + BatchNorm2d` pairs), `quantize_encoder_int8_in_memory` (per-output-channel symmetric `int8` weight quantization + dynamic 8-bit activation quantization), and `evaluate_fp32_int8_parity`.
   - Verifies in-memory TorchScript graph trace serialization without creating binary `.pt` or `.onnx` files on disk.

**Evidence.**
- `CompactSectionEncoder` (45,131 parameters; `180,524 B` FP32 weights) folds all 7 `BatchNorm2d` layers into preceding `Conv2d` layers with `bn_fold_max_abs_error < 1e-4` and `cosine_similarity > 0.99999`.
- Per-channel INT8 quantization compresses weight storage by **$> 3.5\times$** (`180,524 B` $\rightarrow$ `~49,000 B` including per-channel FP32 scales and biases), preserves mean embedding cosine similarity **$\ge 0.995$**, and maintains anomaly detection ROC-AUC drift well within the PSD §25 limit of **$\le 0.02$**.
- On impulsive single-window fault fixtures across heterogeneous section scales, combining `max` or `top_2_mean` temporal aggregation with `iqr` / `zscore` per-section score standardization strictly outperforms unstandardized `mean` aggregation in both ROC-AUC and thresholded recall.

**Conclusion.**
All four modular capabilities (`temporal_aggregation.py`, `apply_safe_gain_variation`, `domain_generalization.py`, and `quantization_parity.py`) are implemented, zero-leakage guarded, and verified by dedicated unit test suites (`331 / 331` total repository tests passing).

## Acceptance checks

- [x] Zero protected roles (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) accessed;
- [x] Zero binary checkpoints (`.pt`, `.onnx`, `.pkl`) written to the working tree;
- [x] Backward compatibility with all frozen Day 1–37 receipts verified (`scripts/check_repository.py` and `tests/test_repository_smoke.py` pass);
- [x] All 331 unit and integration tests pass cleanly.
