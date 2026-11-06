# Execution Record — Immediate Action (B5 Scoring Freeze)

- **Audit:** `forensic-audit-2026-10-27-v1`
- **Execution date:** 2026-10-29
- **Repository HEAD:** `9f961d2` (`Changes from Command Code`)
- **Working tree:** the train-normal export, the grid runner, and all new result artifacts are uncommitted at the time of this record.
- **Protected roles accessed:** none. Only `model_train_source_normal`, `model_selection_source`, and `threshold_calibration_source` appear in any export.

---

## 1. What was executed

| Step | Status | Evidence |
|---|---|---|
| Day 40 correction note | Done | `day40_correction_note.md` |
| ADR-009 draft (standardisation fit role) | Done, pending sign-off | `docs/decisions/ADR-009-score-standardisation-fit-role.md` |
| B5 K=5 scoring-window export | Done | `results/experiments/b5_window_export_v1/development_window_scores.csv` |
| B5 K=5 train-normal export | Done | `results/experiments/b5_window_export_v1/train_normal_window_scores.csv` |
| Parity + role verification | Done | `results/experiments/b5_window_export_v1/verification_receipt.json` |
| Pre-registered 3x5x2 grid | Done (25 distinct cells/group) | `results/experiments/b5_scoring_ablation_v1/` |
| Paired bootstrap | Done | `results/experiments/b5_scoring_ablation_v1/bootstrap.csv` |
| Decision | Done | `results/experiments/b5_scoring_ablation_v1/decision.json` |

---

## 2. Replay reproducibility

The new run wrote to a separate directory and did not overwrite the frozen Day 37 artifacts. The replay reproduces the frozen Day 37 hashes exactly:

| Artifact | New-run SHA-256 | Frozen Day 37 SHA-256 | Match |
|---|---|---|---|
| `development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | Yes |
| `section_metrics.csv` | `19147aeee67c545791c3dfc56ed0989cd0cf1d2fdad06a668d7838c17d078594` | `19147aeee67c545791c3dfc56ed0989cd0cf1d2fdad06a668d7838c17d078594` | Yes |
| `snr_degradation_metrics.csv` | `f0fd77ff9732b6df3307a13d298afe01dfd83d80257209451d678e26c79cc5dd` | `f0fd77ff9732b6df3307a13d298afe01dfd83d80257209451d678e26c79cc5dd` | Yes |

This is a strong receipt: the 3-seed paired experiment is deterministic from the committed inputs.

---

## 3. Window export verification

| Check | Result |
|---|---|
| Scoring rows | 7,200 (3 seeds x 2 arms x 5 conditions x 240 recordings) |
| Train-normal rows | 16,200 (3 seeds x 2 arms x 2,700 recordings) |
| Windows per row | 5 (`window_0_score`..`window_4_score`) |
| Max abs parity, scoring | `0.0` |
| Max abs parity, train-normal | `0.0` |
| Roles present | `model_selection_source` (3,600), `threshold_calibration_source` (3,600), `model_train_source_normal` (16,200) |
| Protected roles | none |
| Artifact SHA-256 | scoring `5273a3ce51e100687585a5a640874fa1c31ee1da5dbfcf97f60440dbf455c69c`; train-normal `b08a474c533bf355c0c3d404d2b547e25b4987ff1ea7ea7bc0019341255bbac4` |

The arithmetic mean of the five exported window scores reproduces the recording-level score exactly, so the export is consistent with the frozen `development_scores.csv`.

---

## 4. Grid result

- **Inputs:** 7,200 scoring rows and 16,200 train-normal rows.
- **Metric rows:** 6,000, all keys unique.
- **Summary rows:** 250 (2 arms x 5 conditions x 25 distinct cells).
- **Distinct cells per group:** 25 (nominal 30; `none` is fit-role invariant, so the 5 `none` cells are not duplicated).
- **Bootstrap rows:** 36 (18 top candidates x 2 metrics, 5,000 replicates).
- **Decision:** **retain `mean + none`**.
- **Passing candidates:** none.

### Why no candidate passed

| Arm | Best clean candidate | Mean selection ROC-AUC | Delta vs mean+none | Selection FPR | Paired 95% CI (per seed) |
|---|---|---:|---:|---:|---|
| Control (unaugmented) | `mean:zscore:threshold_calibration_source` | 0.6476 | +0.0077 | 0.1222 | all cross zero; best lower bound -0.0042 |
| Treatment (DEMAND-augmented) | `trimmed_mean:zscore:threshold_calibration_source` | 0.6521 | +0.0045 | 0.1278 | all cross zero; best lower bound -0.0170 |

The pre-registered rule required a 3-seed mean improvement, at least 2/3 seeds with a paired CI lower bound above zero, and selection FPR <= 0.10. The best candidates fail at least one condition: the gains are inside sampling noise and the standardised rules inflate the selection FPR above 0.10.

### Section 02

- Selection Section 02 ROC-AUC: ~0.648-0.655.
- Calibration Section 02 ROC-AUC: ~0.393-0.436.
- The value is identical across `none`, `zscore`, and `iqr` for a given aggregation, as expected because per-section positive affine transforms preserve within-section ranks.
- **Interpretation:** standardisation changes threshold placement, not the ranking. The Section 02 calibration inversion is a representation/scoring problem, not a scale problem. No aggregation or standardisation rule repairs it.

---

## 5. Tests

`343 passed, 2 warnings in 56.76s`.

This includes the 6 new B5 window-export tests. The grid runner itself is an analysis script and is not yet covered by a dedicated unit test.

---

## 6. Files created or changed

**New analysis/config:**
- `configs/experiments/b5_window_export_v1.toml`
- `configs/experiments/b5_scoring_ablation_v1.toml`
- `scripts/run_b5_scoring_ablation.py`
- `scripts/verify_b5_window_export.py`
- `tests/models/test_b5_window_export.py`
- `docs/decisions/ADR-009-score-standardisation-fit-role.md`
- `results/experiments/b5_window_export_v1/` (7 artifacts)
- `results/experiments/b5_scoring_ablation_v1/` (6 artifacts)

**Modified:**
- `src/argus/models/due_demand_b5.py` (window export only; no training/loss/RNG change)
- `configs/experiments/b5_window_export_v1.toml` (train-normal path)

**Not modified:** the frozen Day 37 directory, split, manifests, cache, or any protected-role artifact.

---

## 7. Scientific conclusion

The scoring pipeline is now frozen to **`mean + none`** with the existing conservative threshold procedure. No temporal aggregation or per-section standardisation rule beats it with uncertainty that excludes zero and an acceptable false-positive rate. This is a defensible null result and should be reported as such, not as a failed experiment.

The Section 02 calibration inversion remains the principal unexplained failure. Because standardisation cannot repair it, the next methods that can legitimately attack it are:

1. **Model P** (section-balanced sampling + center compactness), which changes the representation, not the post-hoc scaling.
2. **A representation-level diagnosis** of Section 02 (e.g., nearest-neighbour inspection, per-section embedding geometry) before another training run.

The noise ladder is also unresolved, but it is a separate confound (covariance fit on augmented vs clean embeddings) and should follow the scoring freeze.

---

## 8. Next decision

With the scoring rule frozen, the stop/go condition for Model P is met. The next experiment should be **WP-2.1: Model P, 3 seeds, B5 control vs sampler-only vs center-loss-only vs combined**, using `mean + none` for evaluation. The noise ladder should follow, not precede, because it depends on the same frozen scoring rule and currently has a covariance confound.

Do not start physical hardware, quantisation-on-real-audio, or the FastAPI/dashboard until Model P and the noise ladder have produced their frozen receipts.
