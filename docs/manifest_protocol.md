# Day 4 per-recording manifest protocol

- Protocol version: 1.0
- Effective date: 2026-08-18
- Owner: Habib
- Dataset scope: verified MIMII DUE pump development extraction only

## Purpose

Create exactly one portable evidence row for every extracted file before any
audio decoding, splitting, preprocessing, or modelling. The manifest binds a
stable path identity to a content identity and preserves uncertainty rather
than converting filename convenience into research labels.

## Minimum theory

- A **relative path** locates a file inside the frozen dataset tree.
- A **file ID** is a stable identifier derived from dataset configuration ID
  plus relative path. It remains unique even if two paths contain identical
  bytes.
- A **content SHA-256** identifies bytes. Equal hashes indicate byte-identical
  files, but do not prove why they are identical or whether they represent one
  recording session.
- A **manifest** is lineage evidence, not an experimental split and not proof
  that an audio decoder can read every file.

## Official parsing authority

The parsed core fields are supported by:

1. https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds
2. https://github.com/y-kawagu/dcase2021_task2_baseline_ae

Those sources define the development directory layout and the machine type,
section, source/target domain, train/test role, normal/anomaly label, and
training attribute text. The four-digit filename index is retained as text;
it is not interpreted as a machine ID, parent recording, session, or temporal
order.

## Canonical command

```powershell
python scripts/build_manifest.py
```

The command reads `configs/data/mimii_due_pump_manifest.toml`, reconciles the
Day 3 acquisition receipt, hashes file bytes without decoding them, and
atomically publishes:

- `data/manifests/mimii_due_pump_recordings_v1.csv`;
- `data/manifests/mimii_due_pump_recordings_v1.meta.json`.

## CSV schema

| Column | Meaning |
|---|---|
| `file_id` | SHA-256-derived stable ID from dataset config ID and relative path |
| `dataset_config_id` | Dataset configuration lineage |
| `archive_sha256` | Source archive lineage repeated on every row |
| `relative_path` | Portable path below the registered raw root |
| `raw_filename` | Original extracted filename |
| `file_size_bytes` | Filesystem byte size; not decoded audio length |
| `file_sha256` | SHA-256 of raw file bytes |
| `machine_type` | Official directory value, currently `pump` |
| `section` | Official two-character section token |
| `domain` | Official `source` or `target` token |
| `provided_partition` | Original `train`, `source_test`, or `target_test` directory |
| `task_role` | Official filename role, `train` or `test` |
| `condition_label` | Official development filename label, `normal` or `anomaly` |
| `filename_index` | Four-digit filename token with no invented semantic meaning |
| `attribute_text` | Uninterpreted training suffix or `not_provided` for test files |
| `parser_status` | Evidence that only the registered core pattern was parsed |
| `parent_recording_lineage` | Explicitly `unknown` until an official mapping exists |

## Fail-closed invariants

- The source receipt must match dataset ID, archive relative path, and archive
  SHA-256.
- Every path must be a regular file exactly three levels below the raw root.
- Machine, partition, filename role, and domain must agree.
- Only sections `00`, `01`, and `02` are accepted.
- Training rows must be labelled normal and contain raw attribute text.
- Test rows must not contain an invented training-attribute suffix.
- Row count and represented byte total must match the Day 3 receipt.
- Relative paths and stable file IDs must be unique.
- Rows must be sorted by relative path and CSV line endings fixed to LF.
- Text provenance hashes normalize UTF-8 CRLF/CR line endings to LF so a
  Windows checkout and a Linux checkout retain the same recorded identity.
- Any mismatch prevents manifest publication.

Equal content hashes are allowed. Day 4 does not assign duplicate groups or
interpret duplicate causes; that is part of the Day 5 audit.

## Scope boundary

Day 4 does not claim audio readability, sample rate, duration, channel count,
encoding, amplitude validity, clipping status, duplicate meaning, parent
recording lineage, split suitability, or model performance. Those values
remain explicitly unknown or deferred.
