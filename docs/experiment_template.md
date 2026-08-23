# Experiment record template

Copy this file into the experiment result directory. Do not fill unavailable values with guesses.

## Identity

- Experiment ID:
- Date/time and timezone:
- Owner:
- Reviewer:
- Git commit:
- Working tree clean: yes/no
- Machine-readable experiment-record path:

## Question and design

- Research question:
- Hypothesis:
- Single experimental factor:
- Control configuration:
- Minimum acceptable result:
- Stop/failure conditions:

## Dataset provenance

- Official dataset record/DOI:
- Archive name and checksum:
- Manifest path and SHA-256:
- Decoded-audio audit path and SHA-256:
- Split protocol/version:
- Split-file path and SHA-256:

## Data roles

- Named protocol (`source_only_domain_generalisation` or `source_plus_target_fewshot`):
- Canonical guarded operation:
- Exact input file-ID membership SHA-256:
- Permitted model-fitting IDs/query:
- Label rule for fitting data:
- Normalization-fitting IDs/query:
- Augmentation-source IDs/query:
- Hyperparameter-validation IDs/query:
- Threshold-fitting IDs/query:
- Evaluation IDs/query:
- Final-holdout accessed: yes/no; if yes, existing authorization/decision-record path:

## Configuration

- Experiment config path/hash:
- Preprocessing config path/hash:
- Feature config path/hash:
- Model config path/hash:
- Evaluation config path/hash:
- Random seed(s):
- Environment/lock file:

## Execution

- Command:
- Start/end time:
- Hardware:
- Cache keys:
- Warnings or failures:

## Artifacts

- Per-recording anomaly scores:
- Source-domain metrics:
- Target-domain metrics:
- pAUC:
- Threshold and fitting method:
- Precision/recall/F1/FPR:
- Confusion matrix:
- Score-distribution plot:
- Runtime/resource measurements:

## Conclusion

- What the evidence supports:
- What the evidence does not support:
- Possible confounders:
- Negative or unexpected result:
- Next experiment justified by this result:
