# Day 23 review — frozen B5 source-development baseline

- Date: 2026-08-25 (Asia/Karachi)
- Gate: accepted after unchanged committed-builder replay
- Issue: `ARGUS-029`
- Experiment: `day23-compact-cnn-development-v1`

## Question → experiment → evidence → conclusion

**Question.** Does the frozen B5 compact log-mel encoder provide useful
source-development anomaly ranking and low-false-positive behaviour relative
to the frozen B1-B3 baselines?

**Experiment.** Before any B5 dataset score was viewed, Day 23 fixed the
accepted Day 22 model and the hash-pinned Day 21 cache. One 45,131-parameter
depthwise-separable encoder used all 13,500 `model_train_source_normal`
windows to fit per-mel population normalization and learn three-section
identity for exactly 12 AdamW epochs with seed 22082026. The training embeddings
then fitted one Ledoit-Wolf reference per section. Squared Mahalanobis window
scores were averaged over exactly five windows per recording.

Only `model_selection_source` and `threshold_calibration_source` were scored.
One threshold was fitted from the 60 calibration-normal recordings only. No
anomaly updated the normalizer, encoder, covariance reference or threshold.
Raw audio, normal-validation, target-adaptation, final-test and augmentation
data remained inaccessible.

**Evidence.** The run retained 240 recording scores, eight overall/section
metric rows and a descriptive B1-B3/B5 comparison.

| Method | Model-selection ROC-AUC | Model-selection pAUC@0.1 | Calibration ROC-AUC | Calibration pAUC@0.1 |
|---|---:|---:|---:|---:|
| B1 handcrafted OCSVM | 0.5947 | 0.5819 | 0.5506 | 0.5249 |
| B2 shrinkage Mahalanobis | 0.6306 | 0.5482 | 0.5936 | 0.5073 |
| B3 dense feature autoencoder | 0.6186 | 0.5102 | 0.5544 | 0.4927 |
| B5 compact CNN embedding | 0.6292 | 0.5863 | 0.5611 | 0.5234 |

The fixed threshold was `120.02521644045348`. B5 produced TN 56, FP 4,
FN 43 and TP 17 on the ranking role (FPR 0.0667, recall 0.2833, F1 0.4198).
On the calibration diagnostic it produced TN 54, FP 6, FN 54 and TP 6 (FPR
0.10, recall 0.10, F1 0.1667). Calibration section ROC-AUC was 0.5450, 0.7000
and 0.4675 for sections 00, 01 and 02. The fixed threshold detected no
calibration anomalies in sections 01 or 02.

Training completed all 12 epochs with finite gradients. Cross-entropy fell
from 0.558633 to 0.157402, and source-normal section-classification accuracy
was 0.9704. That accuracy is a pretext-task diagnostic, not anomaly accuracy.

**Conclusion.** B5 is useful but not decisive source-development evidence. Its
ranking ROC-AUC is effectively level with the strongest B2 point estimate and
its ranking pAUC is the largest observed point estimate, but calibration
ROC-AUC remains below B2 and calibration pAUC remains fractionally below B1.
Low-FPR recall is weak and section 02 remains a serious failure mode. Without
paired uncertainty or a protected evaluation, these point estimates do not
show superiority. The unchanged result is retained and B5 will not be tuned
from these scores.

## Acceptance checks

- [x] every frozen Day 21/22 and B1-B3 input passed its SHA-256 check;
- [x] only 13,500 source-normal windows fitted normalization, model and references;
- [x] every section reference used exactly 4,500 training embeddings;
- [x] the accepted architecture, optimizer, 12 epochs, seed and score stayed unchanged;
- [x] training loss, gradients, parameters, embeddings, references and scores were finite;
- [x] all 240 recording scores preserve role, section, label, parent hash and lineage;
- [x] every score averages exactly five windows;
- [x] the threshold used exactly 60 calibration-normal recordings;
- [x] overall and section metrics and the weak low-FPR result are retained;
- [x] B1-B3/B5 comparison is descriptive and selects no winner;
- [x] raw, augmentation, normal-validation, target, final and edge work remained closed;
- [x] unchanged committed-builder replay reproduces model and artifact identities;
- [x] complete tests and repository policy pass after the committed replay.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `development_scores.csv` | `1c2ba5faf8b35b80b17f0a6dd5f64cb9b6716b7449e01573c804d366b069ebd9` |
| `section_metrics.csv` | `be1216400742ef423cee6a77a3da953c9c651b7b002402ac186ae7c5a9b50ddb` |
| `frozen_baseline_comparison.csv` | `89ae9db469e0a04e0049919deba90386c0830c1cd1ca04dc11345043a5e41d66` |
| `report.json` | `18d9690a36dd382a29be8a8e03cd5633737ee060da770c4d30a5fd73753a1a0c` |

The model, loss-curve and covariance-reference fingerprints are respectively
`a5638d460cf4dad80724c15b103f408e1bec824b7e660ee22a47bc08f8909ef1`,
`2f100a6da487363d0d641c591aad56c35d6f1077ca834a5eaa51447c1005ceef`
and `a758df11cfa31ad7bc2278549e9648d5d3b970949df84a3bce9b51316009d3e6`.
No model object is committed.

The accepted report records builder commit
`2aeb564c17501a32db2de4b2501f329d8c3e34cf`, confirms that all six Day 23
builder files match that commit, and records no unexpected dirty path. The
unrelated user `LICENSE` modification remained preserved and excluded.

## Interpretation limits and next gate

Both scored roles are reused source-development data, and only one fixed seed
was run. Day 23 estimates neither target-domain generalisation nor noise
robustness, final performance, statistical superiority, fault type or edge
readiness. Its high training section accuracy cannot substitute for anomaly
metrics. Any next diagnostic or main-model experiment requires its own
prospective contract; Day 23 does not authorize architecture tuning or
protected-data access.
