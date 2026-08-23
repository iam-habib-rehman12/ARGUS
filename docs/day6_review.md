# Day 6 review — frozen recording roles

Date: 2026-08-23

Gate: train/validation/calibration/final-test protocol before windowing

Status: complete

## Question

Can every verified MIMII DUE pump recording receive one reproducible role that
supports normal-only source training, honest model and threshold selection,
separate source/target reporting, and a protected final test?

## Experiment

The configuration assigns whole recordings, never windows. Within each
declared section/condition stratum it orders stable file IDs by
`SHA-256(seed + NUL + file_id)`, with file ID as a tie-breaker. Exact expected
stratum sizes are required; missing or extra rows fail instead of being
silently rebalanced.

The builder first joins the Day 4 manifest to the Day 5 decoded-audio audit. It
requires all 4,209 records to retain their path, hash, labels, domain, section,
and supplied partition; every file must be byte-verified and readable. An
exact duplicate group or repeated audio SHA-256 fails closed.

## Evidence

| Role | Count | Access class |
|---|---:|---|
| `model_train_source_normal` | 2,700 | fit |
| `normal_validation_source` | 300 | development |
| `model_selection_source` | 120 | development |
| `threshold_calibration_source` | 120 | calibration |
| `final_source_test` | 360 | final test |
| `reserved_target_adaptation_normal` | 9 | reserved |
| `final_target_test` | 600 | final test |
| **Total** | **4,209** | |

The canonical CSV SHA-256 is
`80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`.
A second complete generation produced the identical hash.

An independent CSV reconciliation—not the builder's own summary—observed:

- 4,209 manifest, audit, and split rows;
- 4,209 unique file IDs and audio SHA-256 values;
- zero join, hash, label, domain, section, partition, or decode mismatches;
- zero source/normal/partition violations in the model-fit role;
- all 9 provided target-training recordings reserved;
- all 600 target-test recordings protected as final target test;
- 960 final-test recordings in total.

Seven focused tests cover deterministic complete assignment, configuration
shape, fit-data eligibility, final-role isolation, duplicate rejection,
missing-stratum rejection, and rejection of unsafe final-data permissions.

## Conclusion

The recording-level membership and permission contract is frozen and suitable
for the strict source-only domain-generalisation track. This is dataset and
evaluation governance, not model performance evidence. No waveform was
windowed, no feature or anomaly score was calculated, and no normalizer,
threshold, or model was fitted.

## Known limitations

- Parent-recording lineage is unknown; recording-level exclusivity cannot
  prove acquisition-session independence.
- A section is not asserted to be a verified physical pump identity.
- Unequal hashes rule out exact byte duplicates only, not re-encodings,
  excerpts, or acoustically near-identical recordings.
- Final data is procedurally protected, not cryptographically hidden. Later
  tooling must log final access and reject its use in development provenance.

## Next gate

Day 7 implements the reusable leakage/provenance suite, including parent-role
inheritance for future windows and allowed-ID checks for normalization,
augmentation, model selection, threshold fitting, caches, and experiment
records. Preprocessing remains blocked until that suite passes.
