# Day 12 review — first One-Class SVM baseline

Date: 2026-08-24
Status: implementation and development run complete; clean-commit freeze pending

## Question → experiment → evidence → conclusion

**Question:** Can the frozen handcrafted features support a simple normal-only
source-domain anomaly-ranking baseline?

**Experiment:** Three section-specific RBF One-Class SVMs were trained from
13,500 windows belonging to 2,700 normal training recordings. A nine-candidate
global grid was selected using 120 source model-selection recordings. A
recording threshold was fitted from 60 normal calibration recordings and
diagnosed on all 120 calibration recordings. Each recording score is the mean
of five two-second window scores.

**Evidence:**

- development feature matrix: `14,700 × 166` finite values;
- recording roles: 2,700 fit, 120 model selection, 120 calibration;
- score rows: 240, evenly stratified by section and condition within each
  reporting role;
- selected setting: `nu = 0.1`, gamma multiplier `2.0`;
- source model-selection macro section ROC-AUC: `0.592500`;
- source model-selection macro standardized pAUC@0.1: `0.583333`;
- source calibration diagnostic ROC-AUC: `0.550556`;
- source calibration standardized pAUC@0.1: `0.524854`;
- normal-only threshold: `0.7433749489507248`;
- calibration confusion at that threshold: TN `54`, FP `6`, FN `48`, TP `12`;
- target metrics: not calculated;
- final source/target recordings accessed: zero.

The model-selection section ROC-AUC values are `0.5750`, `0.6250`, and
`0.5775` for sections `00`, `01`, and `02` respectively. Scikit-learn's
independent ROC-AUC implementation reproduced the section, macro, calibration,
and standardized pAUC values. Independent score-table counting reproduced 120
rows per role, 20 rows per role/section/condition, and the calibration
confusion matrix.

Two training/scoring runs from the same deterministic feature cache produced
the identical curated report SHA-256
`284c7effcec5d5161f6b47b24a37ab46cf3319869b4846548a499aedcf1e9465`
and score-table SHA-256
`4ebb1675db626ea872d3bd410286bfbcd50d98780b6066a90885b94b97a340e0`.
The deterministic feature-cache SHA-256 is
`3cbb4a406e1776e3cbb855b1ffe16ffe6797b849327e36cbca298929ef27e8c2`.

**Conclusion:** The complete classical baseline path works, is leakage-guarded,
and produces honest recording-level evidence. Its discrimination is weak to
modest, so no effectiveness claim is justified. This is exactly why a simple
baseline is run before a deep model: it establishes a reproducible reference
and reveals the difficulty of the development split.

## Acceptance and remaining limitation

The run used the current Git `HEAD` but the Day 11/12 worktree was uncommitted,
so the report correctly marks itself
`development_result_requires_clean_commit_rerun`. Day 13 must freeze the code
in Git, rerun from a clean state, generate the baseline report, and perform
error analysis. The current numbers must not be presented as final or target
performance.

Day 13 resolution: commit `b70546b151264cb933da93cd817724ff1f6e8e11`
was rerun from an isolated clean worktree. The accepted clean report SHA-256 is
`e2044cc300e756567b1a1cee6e18a803dac2c38580ea7ebb7421e2bfa1f23f71`;
the score-table hash remained unchanged. See `docs/day13_review.md` for the
independent reconciliation and error analysis.

## What was deliberately not done

- no target-adaptation or final-test access;
- no deep model, augmentation, noise study, or dashboard;
- no hyperparameter expansion after seeing the results;
- no threshold tuning on anomalous or final scores;
- no claim that low discrimination identifies a specific pump fault.
