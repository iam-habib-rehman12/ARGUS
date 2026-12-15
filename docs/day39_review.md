# Day 39 review — Score standardisation and temporal aggregation ablation (WP-1.1)

- Date: 2026-10-20 (Asia/Karachi)
- Gate: **not accepted as a completed 18-cell ablation.** Partial execution: 1 of 18 canonical cells eligible, 2 diagnostic cells added. Retained outcome `mean:none`. Producing-code provenance unresolved.
- Issue: `ARGUS-043`
- Analysis: `day39-temporal-aggregation-and-standardization-ablation-v1`

## Question → experiment → evidence → conclusion

**Question.** Does per-section score standardisation, or non-mean window-to-recording aggregation, improve recording-level anomaly ranking and operating behaviour over the existing unstandardised arithmetic-mean baseline (`mean` + `none`) on the frozen B5 paired DUE/DEMAND scores?

**Experiment.** Reused only the frozen Day 37 recording-level receipts (`results/checkpoints/day37_due_demand_b5_v1/development_scores.csv`, `7,200` rows = 3 seeds × 2 arms × 5 conditions × 240 recordings), the frozen split, the Day 21 lineage, and the Day 23 single-seed scores. No training, no threshold recalibration and no protected-role access occurred.

Three input blockers were found and retained rather than worked around:

1. **Window-level scores absent (15 of 18 cells).** `due_demand_b5.py` reduced the five window scores to a recording mean in memory and discarded them; `.pt` checkpoints are prohibited by repository policy. `max`, `top_2_mean`, `top_3_mean`, `percentile_80` and `trimmed_mean` therefore cannot be evaluated on real B5 scores without retraining, which was correctly refused. Those cells are recorded as blocked.
2. **`model_train_source_normal` scores absent (2 of 18 cells).** The code standardisation contract requires fitting on `model_train_source_normal`, but that role was never scored by the B5 runner, so 0 rows exist.
3. **Specification/implementation conflict on the fit role.** PSD §14 permits `threshold_calibration_source` for score normalisation; `score_standardization.py` places it in `FORBIDDEN_FIT_ROLES`. This conflict remains an open governance question (later resolved by ADR-009, which chose training-normal only).

Only `mean` + `none` is a canonical eligible cell. Two additional cells (`zscore`, `iqr`) are reported as an explicitly labelled PSD §14 diagnostic track, fitted on 60 calibration normals (20 per section).

**Evidence.** Clean `model_selection_source`, pooled overall, n = 120 recordings per seed. Values transcribed from `experiment_report.md` §2 Table 1; this review did not recompute any metric.

| Arm | Aggregation | Standardisation | 3-seed mean ROC-AUC | Δ ROC-AUC [95% paired bootstrap CI] | 3-seed mean pAUC@0.1 | Mean recall | Mean FPR |
|---|---|---|---:|---|---:|---:|---:|
| Control | `mean` | `none` (baseline) | 0.6399 | — | 0.5828 | 0.3056 | 0.0944 |
| Control | `mean` | `zscore` (cal. normals) | 0.6476 | +0.0077 [−0.0082, +0.0240] | 0.5814 | 0.3500 | 0.1222 |
| Control | `mean` | `iqr` (cal. normals) | 0.6464 | +0.0065 [−0.0072, +0.0210] | 0.5848 | 0.3389 | 0.1111 |
| Treatment | `mean` | `none` (baseline) | 0.6476 | — | 0.5634 | 0.3278 | 0.1278 |
| Treatment | `mean` | `zscore` (cal. normals) | 0.6510 | +0.0034 [−0.0125, +0.0207] | 0.5629 | 0.3111 | 0.1333 |
| Treatment | `mean` | `iqr` (cal. normals) | 0.6451 | −0.0025 [−0.0186, +0.0140] | 0.5663 | 0.3222 | 0.1556 |

Supporting measured facts recorded in the source report:

- Every 95% paired bootstrap interval for ΔROC-AUC and ΔpAUC@0.1 spans zero (5,000 stratified recording-level replicates).
- Within-section ROC-AUC and pAUC are numerically identical across `none`/`zscore`/`iqr`, as required by the monotonicity of positive affine transforms. This is a correctness check on the implementation, not a performance result.
- `iqr` degrades pooled selection ROC-AUC on control seed `22082028` (0.6558 → 0.6494) and on treatment for two of three seeds.
- Section 02 calibration ranking is inverted in both arms (control ROC-AUC 0.4275; recall 0.0333). No monotonic transform can repair this.
- Observed selection FPR rises from 0.0944 (`none`) to 0.1222 (`zscore`) and 0.1111 (`iqr`) on control, exceeding the 0.10 calibration target out of sample.

**Conclusion.** The ablation supports retaining the simpler `mean` + `none` rule. Standardisation does not generalise across seeds or arms, every interval crosses zero, and it costs operating-point FPR headroom. The single-seed optimism recorded at `docs/day37_review.md:68` (0.6292 → 0.6394 / 0.6408) is **refuted**: those two figures were produced by fitting on the 60 calibration normals, an operation `score_standardization.py` itself rejects. That is a fit-role correction to a historical review, not a performance gain.

Non-mean aggregation on real B5 audio remains **UNVERIFIED**. Only synthetic unit tests support it. The unresolved question is recorded honestly rather than filled with a placeholder.

The untouched final partitions (`final_source_test`, `final_target_test`) and `normal_validation_source` / `reserved_target_adaptation_normal` were not accessed.

## Acceptance checks

- [ ] All input manifests and configurations passed exact SHA-256 checks in this review — **not re-verified here.** The source report and `provenance.json` record the pins; this review transcribed them without recomputation.
- [x] No training on validation, calibration, or final-test roles — asserted by the source report's scope statement and consistent with the recorded 0-row `model_train_source_normal` finding.
- [ ] Replay reproduces every artifact identity — **not performed.** No committed producing builder was located, so no replay is available to run.
- [ ] Repository policy check passes with zero violations — not executed for this review.
- [ ] Complete test suite passes — not executed for this review.
- [x] Blocked cells were retained explicitly rather than silently regenerated, imputed, or replaced with placeholders.

## Final committed-run artifact identities

Current working-copy SHA-256 at HEAD `af327da` (clean tree). These bind the bytes this review read; they are not a replay receipt.

| Artifact | SHA-256 |
|---|---|
| `results/experiments/day39_temporal_aggregation_v1/protocol.md` | `a9e1e5e0b79c707dc657bf7bc5003283ba84808021cb5541325c6e457e2dab8d` |
| `results/experiments/day39_temporal_aggregation_v1/config.toml` | `4f0a58af2f0655dbdf4e9a9b3289e9d52fa5e1ceab840fa5abd35e85fcd20f20` |
| `results/experiments/day39_temporal_aggregation_v1/experiment_report.md` | `aa591990f79dfb972b21f626ea16dbf94d30d1db20fabf2bf1bc084d19ac508d` |
| `results/experiments/day39_temporal_aggregation_v1/summary.csv` | `d52dc7cc279aa9c8958402fdd2530bbd030d7aac5677bd2e80c5efcd772e74d1` |
| `results/experiments/day39_temporal_aggregation_v1/metrics_by_seed.csv` | `2e79bd8ca8739d87b18d039f668a9ba3db4db75d8f02346e0afdfb4f73ad6a9c` |
| `results/experiments/day39_temporal_aggregation_v1/threshold_report.json` | `1489acae52e14e462a87eea09f55f16312ca6ccdfe0c6250c4f2107916932424` |
| `results/experiments/day39_temporal_aggregation_v1/provenance.json` | `f7c920547fd354e07630a8a3f8473ef64676137d020e6cef088587b03764f430` |

## Interpretation limits and next gate

**Provenance gap (directly inspected).** The result artifacts were committed in `bb6e8d7`. The report anchors `a473eca`, whose content for these work packages is `src/argus/evaluation/temporal_aggregation.py` and its tests only. No Day 39 producing script exists under `scripts/` at HEAD; the only related committed entry points are `run_b5_scoring_ablation.py` and `verify_b5_window_export.py`, which belong to a different analysis. **The Day 39 numbers cannot currently be regenerated from committed code.** This is the same class of defect as the open Day 40/B5 producing-code gap.

**What this gate does not prove.** It does not establish that non-mean aggregation is ineffective on real pump audio; it establishes that the evidence was never produced. It is not a model comparison, not a noise-robustness result, and not a target-domain finding. Section 02's inverted calibration ranking is a real observed weakness and is not explained by any result here.

**Next gate.** A separately scoped B5 run must persist window-level scores for `model_train_source_normal`, `model_selection_source` and `threshold_calibration_source` before the five non-mean aggregators can be evaluated. Any such run requires new output destinations, a committed producing builder, and preserved historical bytes. `mean:none` remains the frozen default in the interim.
