# Day 13 review — frozen baseline evaluation and error analysis

Date: 2026-08-24
Status: complete; development evidence only

## Question → experiment → evidence → conclusion

**Question:** Does the frozen handcrafted-feature One-Class SVM provide
convincing development evidence of acoustic anomaly discrimination?

**Experiment:** The committed Day 11–12 implementation at Git commit
`b70546b151264cb933da93cd817724ff1f6e8e11` was rerun in an isolated clean
worktree. The deterministic feature cache was reused only after its SHA-256
matched the recorded value. The same nine candidates were searched, the same
normal-only threshold policy was applied, and 240 recording scores were
regenerated. A separate Day 13 reporter then loaded only the curated score
table, independently recomputed the threshold and metrics, and created
section-level distributions and representative error records.

**Evidence:**

- clean run status: `clean_development_result`;
- clean run report SHA-256:
  `e2044cc300e756567b1a1cee6e18a803dac2c38580ea7ebb7421e2bfa1f23f71`;
- score CSV SHA-256:
  `4ebb1675db626ea872d3bd410286bfbcd50d98780b6066a90885b94b97a340e0`,
  identical to the pre-commit run;
- feature-cache SHA-256:
  `3cbb4a406e1776e3cbb855b1ffe16ffe6797b849327e36cbca298929ef27e8c2`;
- selected setting unchanged: `nu = 0.1`, gamma multiplier `2.0`;
- independent metric/threshold reconciliation: pass;
- target-adaptation recordings accessed: zero;
- final-source and final-target recordings, features and scores accessed: zero;
- candidate grid expanded after observing the result: no.

**Conclusion:** No effectiveness claim is supported. The baseline pipeline is
reproducible and leakage-guarded, but its development discrimination is weak.
This negative baseline is retained as the reference against which later
models must be compared.

## Development results

The two roles below are not unbiased test sets. `model_selection_source` chose
the hyperparameters. `threshold_calibration_source` fitted the normal-only
threshold, so its anomaly metrics are diagnostic rather than final evidence.

| Role / section | ROC-AUC | standardized pAUC@0.1 | FPR | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Model selection / macro sections | 0.5925 | 0.5833 | — | — | — |
| Calibration / overall | 0.5506 | 0.5249 | 0.10 | 0.20 | 0.3077 |
| Calibration / 00 | 0.5375 | 0.5789 | 0.10 | 0.35 | 0.4828 |
| Calibration / 01 | 0.7600 | 0.6447 | 0.00 | 0.05 | 0.0952 |
| Calibration / 02 | 0.4050 | 0.4737 | 0.20 | 0.20 | 0.2857 |

The fixed threshold is `0.7433749489507248`. Across the 120 calibration
recordings it gives TN `54`, FP `6`, FN `48`, and TP `12`. Accuracy is not the
headline result; it would conceal the anomaly recall of only `0.20`.

## Distribution and error analysis

The numeric distributions are in
`results/baselines/day13_ocsvm_evaluation_v1/score_distributions.csv`; the
fixed-bin visual is
`results/baselines/day13_ocsvm_evaluation_v1/score_distributions.svg`.

- Section `01` has the strongest calibration ranking (`ROC-AUC 0.76`) but only
  one of twenty anomalies crosses the global threshold. Ranking and an
  operating threshold answer different questions.
- Section `02` has ROC-AUC `0.405`. Its anomaly median score (`-1.8558`) is
  lower than its normal median (`-1.3527`), so the expected score direction is
  reversed for much of this stratum.
- Section `00` is close to chance (`ROC-AUC 0.5375`) and has a broad anomaly
  distribution; seven anomalies cross the threshold but thirteen do not.
- Error counts are section `00`: FP `2`, FN `13`; section `01`: FP `0`, FN
  `19`; section `02`: FP `4`, FN `16`.

`representative_errors.csv` records, per section, the highest-score false
positives and lowest-score false negatives. These are recording-level score
cases, not fault explanations. Their selection must not be used to expand the
grid or modify preprocessing on the same evidence roles.

## Contribution classification

- **Software application:** a runnable classical anomaly-scoring baseline.
- **Engineering contribution:** deterministic clean rerun, role-checked
  provenance, independent reconciliation, and portable evidence artifacts.
- **Research contribution:** a controlled negative development result that
  establishes a comparison point; it does not yet demonstrate the proposed
  noise-robust or domain-generalised method.
- **Publication-quality contribution:** not established. There is no final
  source/target result, multiple-seed estimate, confidence interval, or
  cross-dataset evidence.

## Acceptance checks

- Day 11–12 implementation was committed before the accepted rerun.
- Clean report, score and feature-cache hashes are pinned in configuration.
- Threshold and metrics reconcile independently within `1e-12`.
- Every score belongs to one of exactly two approved source development roles.
- Section distributions and representative errors are portable and
  deterministic.
- The weak result is retained without post-hoc search expansion.
- No protected recording, derivative or score was accessed.

## What remains unknown

- unbiased source-domain performance;
- target-domain performance and domain-generalisation gap;
- robustness to unseen noise;
- variance across seeds or alternative training samples;
- whether a compact learned representation improves on this baseline.

Those questions belong to later prospective experiments, not to Day 13
retuning.
