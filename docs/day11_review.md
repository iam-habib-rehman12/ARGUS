# Day 11 review — reusable evaluation metrics

Date: 2026-08-24
Status: complete

## Question

Can Argus calculate binary anomaly-detection metrics correctly, keep source and
target results separate, and fit an operating threshold without allowing
evaluation or final-test scores to influence it?

## Experiment

A 34-row synthetic known-answer fixture was used. Ten source-normal rows belong
only to threshold calibration. The other 24 rows form a balanced evaluation
fixture: six normal and six anomalous rows in each of the source and target
domains, with sections `00`, `01`, and `02` represented. No benchmark audio,
benchmark features, model scores, target-adaptation data, or final-test data was
loaded.

The executable conventions are frozen in
`configs/evaluation/synthetic_metrics_v1.toml`:

- label `0` means normal and label `1` means anomalous;
- larger scores mean more anomalous;
- equal scores are processed as one ROC threshold group;
- ROC-AUC uses trapezoidal integration;
- pAUC is reported as raw area and McClish/scikit-learn-compatible standardized
  area at maximum FPR `0.1`, with endpoint interpolation;
- threshold decisions use `score >= threshold`;
- undefined threshold metrics are serialized as `null` with a reason;
- the initial threshold is fitted conservatively from source-normal calibration
  scores only, without splitting a tied score group.

## Tests and checks

Ten focused tests cover perfect, reversed, tied and overlapping ROC rankings;
raw and standardized pAUC; invalid labels/scores; exact confusion-matrix
answers; undefined metrics; conservative tied-boundary threshold fitting;
rejection of wrong roles, partitions, domains and anomalous calibration rows;
separate domain/cell reporting; and deterministic synthetic-only provenance.

## Known-answer output

| Domain | ROC-AUC | Raw pAUC | Standardized pAUC | Precision | Recall | F1 | FPR | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Source | 1.000000 | 0.100000 | 1.000000 | 1.000000 | 0.500000 | 0.666667 | 0.000000 | 6 / 0 / 3 / 3 |
| Target | 0.833333 | 0.050000 | 0.736842 | 0.666667 | 0.666667 | 0.666667 | 0.333333 | 4 / 2 / 2 / 4 |

The threshold is `0.5`. Its ten normal calibration rows permit one false
positive at the declared maximum normal FPR of `0.1`; the observed count is
one. These values are deliberately designed test answers. They are **not Argus
model performance** and must never appear as a benchmark result.

The canonical report is
`data/manifests/day11_synthetic_evaluation_v1.json`, SHA-256
`70575d5cb2269f6469a6d1c62f90f036a5dc2567ab7b9d2ffe2c44c3f04eef7c`.
Two complete generations produced the same hash. An independent pairwise
ranking and confusion-count reconciliation reproduced the source and target
answers; the target standardized pAUC was also recalculated directly from the
declared McClish formula.

## Conclusion

The evaluation implementation is ready to receive future, provenance-checked
model score rows. It does not authorize final-test access. Day 12 may now build
the first One-Class SVM baseline using development roles only; hyperparameter
selection and threshold calibration must remain separate.
