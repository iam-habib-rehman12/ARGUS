# Model P compactness ablation — proposed source-only protocol

Habib reported that the supervisor approved one source-only Model P
ablation before the first target evaluation at PSD Gate 6. The decision
record captures what was reported. The numerical recipe and advancement
criteria below are proposals for the project team's review.
[Sequencing decision](audits/day41_baseline_and_target_sequence_v1/decision_record.json)

## Question and comparison

Can a section-center compactness term improve anomaly recall at a lower
false-positive rate while preserving clean within-section discrimination?
Day 41's clean-trained B5 reference had 36.11% recall and 15.56% observed
FPR. The same-panel B1 OCSVM had 23.33% recall and 3.33% observed FPR.
These values motivate the comparison and remain descriptive development
evidence. [Day 41 review](day41_review.md)

| Item | Control | Treatment |
|---|---|---|
| Training objective | Section cross-entropy | Section cross-entropy plus `0.05 ×` mean squared distance between L2-normalized embeddings and their learnable section centers |
| Data and optimization | Clean source normals, ordinary seeded shuffle, existing B5 optimizer, fixed 12 epochs | Same settings |
| Seeds | `22082026`, `22082027`, `22082028` | Same seeds with center initialization on a separate CPU generator |
| Scoring | Clean training references, shared cohort of clean calibration normals, five-window mean, no score standardization | Same policies, with references and threshold fitted separately for the treatment encoder |

The proposed weight is the existing compactness module's default. Each
seed's model initialization and batch order must match the control. The
centers train with the treatment objective and have no role in the deployed
scorer. Score the 120 clean `model_selection_source` recordings once per
seed and arm, reporting 18 seed × arm × section cells and 720 recording
scores. Model, normalizer and reference fitting use
`model_train_source_normal`. The threshold uses clean normals only from
`threshold_calibration_source`, under the frozen 0.10 calibration FPR rule.
The development evaluation uses only the clean panel. Its planned audio scope
sets both DEMAND pools and all four protected roles to zero opens.
[Proposed configuration](../configs/experiments/model_p_compactness_source_v1.toml)

## Proposed advancement rule

Report the paired ROC-AUC and standardized pAUC at maximum FPR 0.10, with
equal seed and section weighting. Report observed FPR, recall and confusion
counts at each arm's frozen threshold. The proposed rule advances treatment
only when mean recall is higher, mean observed FPR is at most 0.10, macro
ROC-AUC is at least the control's, macro pAUC improves, and each section's
mean pAUC is at least its control value. The observed FPR screen is a
separate requirement from the calibration FPR cap. All other complete
outcomes retain the clean B5 control at this development checkpoint. Report
all seeds and sections descriptively for this fixed panel. Physical/session
grouping remains unverified, so the current draft uses no formal population
confidence bound.

## Generated integration evidence

The committed software check at `05b61736b11754db68ced14793b6978e46bc2d25`
trained both arms for all three seeds for 12 epochs using generated clean
features. A separate instrumented check compared the initial encoder state,
the ordered minibatch inputs and section targets, including partial batches.
They were identical between arms. The treatment's centers and encoder
fingerprint changed. Both arms used the existing reference and threshold
builder, producing 36 generated recording scores.

For each seed, the generated control matched the pre-change clean-checkout
replay at `023441f412de3cdfd2a9c0103f0334eadc980c2f` in its initial model,
normalizer, fitted model, loss curve, clean reference, threshold and
recording-score hashes. The clean replay reproduced the generated report
byte for byte. Report SHA-256 is
`1b70b43aff7e62499fa5d1143545837374da07a393b772f0ca7bf7820f653ae0`.
Strict source/environment preflight and 84 focused tests passed in the clean
checkout.
[Generated report](../results/checkpoints/model_p_compactness_generated_v1/report.json)

A separate check of the existing B5 reports matched all three real clean
control states to 360 saved clean selection scores, with identical parent
membership across seeds. The real control reuse check still depends on
matching the new run's approved training and calibration features and
lineage to the saved freeze. The generated check records software evidence
and leaves the proposed advancement rule unevaluated.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/run_model_p_compactness_smoke.py
```

## Before a real fit

1. Review the fixed weight and advancement rule.
2. Reuse the three existing clean B5 controls and their saved clean scores
   only if the freeze, training and calibration membership, clean feature
   identity, trainer, scorer and selection membership match. If a binding
   differs, stop and review the comparison design before fitting.
3. Prepare the exact fit and evaluation input bindings, clean producing
   commit, attempt accounting and output paths for review. Use a generated
   full-panel shape check for resource planning. Record the separate real
   execution approval before fitting or scoring real data.

PSD Gate 6 remains the first target evaluation stage. A Gate 6 decision and
the frozen final-test configuration are required before that evaluation.

## Exact launch for review

The [Model P launcher](../scripts/launch_model_p_compactness.py) prints the
proposed run scope from source and committed receipts. The scope covers one
attempt, one open for each of four admitted artifacts, 2,700 training normals,
60 clean calibration normals, and 120 clean selection parents. The budgets
for both DEMAND audio pools and the four protected roles are zero.

The launcher checks the B5 fit and score receipts and restores the three
archived clean control bundles. The attempt verifies the rebuilt training and
calibration features, lineage, normalizer, and initial encoder against the
old fit. It trains three compactness encoders and checks the retained B5
references and thresholds. The selection reader is used after publication
and verified restoration of all three treatment states. Control scores
recomputed from the clean selection panel must match the published B5 rows.
The report contains 18 seed × arm × section cells, 720 scores, and the
descriptive advancement screen. Outputs belong under
`outputs/model_p_compactness_clean_v1/`.

Execution requires a committed approval at
`docs/audits/model_p_compactness_clean_launch_v1/approval.json` linking the
exact scope digest and reviewed commit. The approval includes explicit
acceptance of the fixed treatment weight and the advancement criteria. The
original checkout must pass strict preflight. A failed attempt retains its
debit and stops before any later stage.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/launch_model_p_compactness.py --require-committed
```
