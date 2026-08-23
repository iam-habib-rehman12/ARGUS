# Day 6 recording-level split and protected-data protocol

## Purpose

This protocol freezes data roles before windowing, preprocessing, feature
extraction or model training. Its primary family is strict source-only domain
generalisation: target-domain audio cannot influence the learned detector or
any development choice.

The canonical configuration is
`configs/splits/mimii_due_pump_primary_v1.toml`. A changed seed, count, role,
permission or source hash creates a different protocol version; it must never
silently replace version 1 after results are observed.

## Unit of assignment

The complete Day 4 `file_id` is the assignment unit. A future waveform window
must inherit its parent file's role. Windowing first and randomly distributing
windows is prohibited because adjacent windows from one recording would leak
recording-specific sound into multiple roles.

Day 5 observed no equal file SHA-256 values. The version-1 builder therefore
fails closed if an exact duplicate appears instead of assigning its paths
independently. Unequal hashes do not establish independent acquisition
sessions: `parent_recording_lineage` remains unknown and this limitation must
remain in thesis claims.

Sections are supplied dataset labels, not verified physical-machine identities.
Allocation is balanced within section; the protocol does not invent machine or
session identities from filename indices or attribute residue.

## Deterministic allocation

Within each registered stratum, recordings are ordered by:

```text
SHA-256(seed + NUL + file_id), then file_id
```

The seed is frozen in configuration. It must not be changed after seeing model
or final-test results.

| Supplied stratum | Allocation per stratum | Total role count |
|---|---|---:|
| Source train, each section (1,000 normal) | first 900 model fitting; next 100 normal validation | 2,700 fit; 300 normal validation |
| Source test, each section × condition (100) | first 20 model selection; next 20 threshold calibration; remaining 60 final source test | 120 selection; 120 calibration; 360 final source |
| Target train, each section (3 normal) | all reserved target-adaptation normal | 9 reserved |
| Target test, each section × condition (100) | all final target test | 600 final target |

This accounts for exactly 4,209 recordings. Source test stratification uses the
provided normal/anomaly labels once, before modelling, to freeze balanced
development, calibration and final-source groups. Target-test labels do not
affect assignment because every target-test row is final target test.

## Role permissions

| Role | Permitted purpose | Prohibited examples |
|---|---|---|
| `model_train_source_normal` | fit detector, feature transform and normalization; training augmentation input | thresholds and final reporting |
| `normal_validation_source` | normal-only early stopping and training diagnostics | gradient/model fitting and normalization fitting |
| `model_selection_source` | hyperparameters, features and model comparison using source development labels | threshold fitting and final reporting |
| `threshold_calibration_source` | threshold fitting and threshold diagnostics | model/hyperparameter selection |
| `final_source_test` | frozen source metrics only | every development or fitting operation |
| `reserved_target_adaptation_normal` | separately declared target-assisted experiment only | every strict source-only DG operation |
| `final_target_test` | frozen target metrics only | every development or fitting operation |

For a deployment-style normal-only threshold, only normal-condition rows inside
`threshold_calibration_source` may be used. A separately reported supervised
operating threshold may use both conditions in that role. Neither method may
query a final-test score or label.

## Strict DG versus target-assisted experiments

The primary `source_only_domain_generalisation` protocol prohibits the nine
reserved target-normal recordings from fitting, normalization, augmentation,
early stopping, hyperparameter selection and threshold fitting.

A later experiment may explicitly declare `source_plus_target_fewshot` and use
only `reserved_target_adaptation_normal`. That result must be labelled
target-assisted/few-shot adaptation, use a different experiment configuration,
and must not be presented as strict domain generalisation. The final target
test remains protected in both families.

## Final-test access rule

A final role may be scored only after the evaluated model configuration,
preprocessing, seed, feature/model hyperparameters and threshold method are
saved with a Git commit and experiment ID. After a final result is viewed:

- it may be reported and subjected to predeclared error analysis;
- it may not trigger a seed, threshold, preprocessing, architecture or
  hyperparameter change presented as the same confirmatory experiment; and
- a follow-up change must be declared exploratory and evaluated under a new
  frozen experiment plan.

Source and target results must always be reported separately. An aggregate may
be additional, never a replacement.

## Required provenance in later artifacts

Every preprocessing cache, experiment, score file and threshold record must
save:

- manifest path and SHA-256;
- decoded-audit path and SHA-256;
- split CSV path and SHA-256;
- exact input `file_id` values or a reproducible role query;
- Git commit and configuration hash; and
- whether any final role was accessed.

Day 7 will convert these permissions into broader leakage tests for windows,
normalization, augmentation, scores and thresholds. Day 6 itself must already
prove complete recording coverage, exclusive roles, valid role/domain/label
combinations, deterministic allocation and final-role isolation.
