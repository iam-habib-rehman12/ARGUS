# Day 40 review — Window aggregation ablation, fit-role comparison, and B4 topology control (WP-1.2 / WP-1.3)

- Date: 2026-10-20 (Asia/Karachi)
- Gate: **partially accepted.** Window-level score export and fit-role comparison are valid measured evidence. The B4 arm is a random-weight topology control, **not** a pretrained AudioSet transfer result despite the report's labelling. Producing-code provenance unresolved.
- Issue: `ARGUS-043`
- Analysis: `day40-pretrained-b4-and-window-ablation-v1`

## Question → experiment → evidence → conclusion

**Question.** (a) Do non-mean window-to-recording aggregations beat arithmetic `mean`, and does the score-standardiser fit role change ranking, when window-level scores genuinely exist? (b) How does a frozen compact pretrained-topology encoder compare against B1–B3 and B5?

**Experiment.** Exported full window-level scores for `model_train_source_normal` (2,700 recordings, 13,500 windows per model), `model_selection_source` and `threshold_calibration_source` (240 recordings, 1,200 windows per model). Evaluated 7 aggregations × 3 standardisation modes across four models, with 5,000-replicate paired stratified bootstrap contrasts. Both fit roles were compared side by side: `model_train_source_normal` (900 normals/section) and `threshold_calibration_source` (20 normals/section).

This resolves the Day 39 blocker: window scores now exist on disk (`development_window_scores.csv`, `train_normal_window_scores.csv`).

**Evidence.**

### A. Parity with frozen baselines (PR)

The source report states the 5-window mean of the exported scores reproduces frozen Day 16 B1 with `max_abs_diff = 0` and frozen Day 19 B3 with `max_abs_diff = 5.551e-17`. This is a project-recorded reproduction claim; **this review did not recompute it.** If it holds, it is strong evidence that the export layer is correct.

### B. Window aggregation vs mean, `model_selection_source`, `none` (B1 features)

| Aggregation | ROC-AUC | pAUC@0.10 | Δ ROC-AUC vs mean [95% CI] | CI excludes 0 |
|---|---:|---:|---|---|
| `mean` (baseline) | 0.6306 | 0.5482 | — | — |
| `max` | 0.5911 | 0.5015 | −0.0394 [−0.0708, −0.0086] | yes, worse |
| `top_2_mean` | 0.6006 | 0.5132 | −0.0300 [−0.0517, −0.0081] | yes, worse |
| `top_3_mean` | 0.6161 | 0.5263 | −0.0144 [−0.0303, +0.0008] | no |
| `percentile_80` | 0.6186 | 0.5365 | — (not in source contrasts) | — |
| `percentile_90` | 0.5969 | 0.5058 | −0.0336 [−0.0597, −0.0092] | yes, worse |
| `trimmed_mean` | 0.6547 | 0.5775 | +0.0242 [−0.0028, +0.0570] | no |

The same pattern holds for B3. `trimmed_mean` is the only aggregator with a positive point estimate, and its interval still crosses zero in both models.

### C. Fit-role comparison, `model_selection_source`

| Comparison (B1 features) | Δ ROC-AUC [95% CI] | CI excludes 0 |
|---|---|---|
| `zscore` fit on train-900 vs cal-20 | +0.0006 [−0.0186, +0.0189] | no |
| `zscore` (train-900) vs `none` | +0.0058 [−0.0036, +0.0158] | no |
| `iqr` fit on train-900 vs cal-20 | +0.0019 [−0.0167, +0.0192] | no |
| `iqr` (train-900) vs `none` | +0.0028 [−0.0064, +0.0117] | no |

Larger-sample fitting does not change the conclusion. This independently corroborates the Day 39 ruling that `mean:none` should be retained, and it removes the Day 39 confound that the diagnostic cells used only 20 normals per section.

### D. B4 vs frozen baselines, `model_selection_source` (corrected CSV)

| Method | ROC-AUC | pAUC@0.10 | Sec 00 AUC | FPR | Recall |
|---|---:|---:|---:|---:|---:|
| B1 Mahalanobis | 0.6306 | 0.5482 | 0.5475 | 8.33% | 18.33% |
| B5 compact CNN | 0.6292 | 0.5863 | 0.6625 | 6.67% | 28.33% |
| B4-PANNs topology control | 0.5600 | 0.5424 | 0.4600 | 5.00% | 15.00% |
| B4-YAMNet topology control | **0.4486** | 0.5029 | **0.2850** | 8.33% | 6.67% |

YAMNet is **worse than chance** overall, with section 00 near-inverted. B4 vs B1 and B4 vs B5 contrasts exclude zero for YAMNet overall (e.g. −0.1819 [−0.2831, −0.0828]); PANNs' contrast against B1 also excludes zero (−0.0706 [−0.1364, −0.0022]).

**Conclusion.**

1. **No non-mean window aggregator beats arithmetic mean on real pump audio.** Several are significantly worse. This is a negative result that directly contradicts the synthetic expectation from Day 38 and should be stated as such.
2. **Fit role does not materially change ranking**, at either sample size.
3. **The B4 arm is mislabelled in the report.** `frozen_baseline_comparison.csv` records `method_status = day40_deterministic_frozen_init_control` and the interpretation string reads "Untrained Random-Weight Topology Baseline (Deterministic Frozen Init Control)". The report title calls it "Baseline B4 Real-Audio Evaluation" of "pretrained acoustic embedding architectures". Frozen random weights are not pretrained transfer. The report's Table 2 also still contains the pre-repair join rows, in which YAMNet and PANNs have **identical** metrics (`0.5600 / 0.5424 / 0.4600 / 0.5525 / 0.6250`) — the symptom of the join bug later fixed at `b9a99f9`. The corrected CSV is authoritative.

The genuine AudioSet-pretrained comparison was later performed separately (`docs/panns_source_comparison.md`, 2026-12-03) and also failed to show a pretraining benefit.

Protected roles remained unaccessed. No final-test evidence exists.

## Acceptance checks

- [ ] All input manifests and configurations passed exact SHA-256 checks in this review — **not re-verified.** Pins were read from the source report.
- [x] No training on validation, calibration, or final-test roles — asserted by the report's protected-holdout line and consistent with recorded scope.
- [ ] Replay reproduces every artifact identity — **not performed.** No committed producing builder located.
- [ ] Repository policy check passes with zero violations — not executed for this review.
- [ ] Complete test suite passes — not executed for this review.
- [x] The B4 join defect is recorded and the corrected artifact distinguished from the superseded report rows.

## Final committed-run artifact identities

Working-copy SHA-256 at HEAD `af327da` (clean tree). These bind reviewed bytes, not a replay.

| Artifact | SHA-256 |
|---|---|
| `results/baselines/day40_pretrained_b4_and_window_ablation_v1/report.json` | `b5d3279f1fa238537b63272206b234cfa13930b2cec07e08633fbc59f6776908` |
| `.../experiment_report.md` | `ae3ca7049f146827fca82181db964649a25d7c6e139322989c6fd74b232899e7` |
| `.../frozen_baseline_comparison.csv` (corrected) | `67024ebf4c87ce9f18fa33b0849b21fce509ebd6c4acbd3333a71b50d1ac8781` |
| `.../development_window_scores.csv` | `e16cce4bfd11e01f9e33a4fc678641571fd5b5f81235d2f24727fd0242de4755` |
| `.../train_normal_window_scores.csv` | `87c7f2abad2dfaa6feef2241d30e480e27ba02140a98bf4ba9f800dfe756be46` |
| `.../window_ablation_cells.csv` | `c145884be410d958321271dc74971df704f720bf5b08ae3f921ac9c6c799a845` |
| `.../window_ablation_bootstrap.csv` | `629e5b12535efaf0c97c9129c397fa8cf009ecde3926905e1a1c613fa5df9933` |
| `.../b4_section_metrics.csv` | `26360da9d04ca9236b6f37f82898bc80b30ce73fb3f1bf9db0ba97ffccf7b13b` |
| `.../section02_window_diagnostic.json` | `46e466a8958a222a44060ba1ded52bee0d7118e26e687fab970af0b402d57d96` |

## Interpretation limits and next gate

**Provenance gap (directly inspected).** Results were committed at `bb6e8d7`; the report anchors `a473eca`; the B4 correction is `b9a99f9`. No Day 40 producing script exists under `scripts/`, so these numbers cannot currently be regenerated from committed code.

**Unresolved parameter-count discrepancy (directly inspected).** Day 40 reports B5 at `34,019` parameters; the frozen protocol, `docs/compact_cnn_protocol.md:43`, and the Day 22/Day 23 receipts all report `45,131`. The difference is unexplained in the inspected records. No explanation is invented here.

**What this gate does not prove.** It establishes that non-mean aggregation and score standardisation do not help on this reused source panel. It does not establish anything about target-domain behaviour, final-test performance, physical hardware, or genuine pretrained transfer — the last being unavailable from this arm by construction.

**Next gate.** Any future aggregation work needs a new output destination and its own producing commit. The pretrained-transfer question requires the separately approved PANNs comparison, not this topology control. `mean:none` remains the frozen default.
