# Versioned split definitions

This directory stores frozen split assignments and split metadata after the
Day 6 protocol is approved. Split files must be derived from a named manifest
version and must record their own SHA-256 hash.

## Current frozen split

`mimii_due_pump_primary_v1.csv` is the current 4,209-recording split, with
hash-pinned metadata and a leakage report. Its verified role counts are:

| Role | Recordings |
|---|---:|
| `model_train_source_normal` | 2,700 |
| `model_selection_source` | 120 |
| `threshold_calibration_source` | 120 |
| `normal_validation_source` | 300 |
| `reserved_target_adaptation_normal` | 9 |
| `final_source_test` | 360 |
| `final_target_test` | 600 |

The leakage audit reports 4,209 unique recording IDs and file hashes, and
record-level assignments are exclusive. Parent-recording and session lineage
remain unknown for every row: this split does **not** establish independent
sessions, verified physical-machine identities, or immunity to re-encodings
and excerpts. The recorded limitation is in
`mimii_due_pump_primary_v1.leakage.json` and
`docs/evaluation_protocol.md`.

Windows are never independently assigned to splits. Every derived window must
inherit the role of its original recording. Unknown lineage must remain
unknown; do not infer session or machine identity from filename indices or
different file hashes. Do not edit the frozen v1 assignment in place; any
revised protocol must create and review a new version before training.
