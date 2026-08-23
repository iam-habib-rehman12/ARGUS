# Leakage prevention policy

## Status

Day 6 recording roles are frozen in
`data/splits/mimii_due_pump_primary_v1.csv`. The split builder already checks
recording exclusivity, manifest/audit identity, exact duplicates, role counts,
and final-role permissions. Day 7 must add reusable provenance and derivative
checks before preprocessing begins.

## Protected information paths

Final-test recordings and their labels, features, scores, or distributions must not influence:

- model parameters;
- feature selection;
- preprocessing selection;
- normalization statistics;
- augmentation content or policy;
- hyperparameters;
- early stopping;
- threshold fitting;
- choice of random seed;
- selection of which result to report.

## Required automated invariants

1. File SHA-256 values do not cross incompatible splits.
2. Stable recording IDs belong to exactly one split.
3. All windows from a recording inherit its split.
4. Configured section or machine-identity separation is respected.
5. Model-fitting rows have permitted labels and domains.
6. Normalizer provenance is a subset of the permitted training IDs.
7. Augmentation-source provenance is a subset of permitted sources.
8. Threshold provenance points to validation/calibration data, never final test.
9. Final-test IDs do not appear in training artifacts or caches.
10. Manifest, split, and preprocessing hashes accompany every experiment.

The Day 6 split contract satisfies invariants 1, 2, 4, and 5 at recording-role
creation time. Invariant 3 becomes executable when window records exist;
invariants 6 through 10 require the Day 7 provenance contract. A future test
being inapplicable today must not be recorded as passed.

## Limits of verification

Hash checks can prove exact file identity but cannot by themselves detect excerpts from the same longer recording, independently encoded duplicates, or acoustically near-identical recordings. If the dataset lacks parent-recording metadata, that uncertainty must be recorded rather than declared solved.

## Failure policy

A failed leakage invariant invalidates the affected result. The project owner must repair the pipeline and rerun the experiment; relabelling the failure as a minor software bug is not acceptable.
