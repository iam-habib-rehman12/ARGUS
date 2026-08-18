# Day 4 per-recording manifest review

- Date: 2026-08-18
- Owner: Habib
- Roadmap authority: original mentor roadmap
- Audio decoded: no
- Duplicate groups assigned: no
- Experimental split created: no
- Preprocessing performed: no
- Model training performed: no

## Objective

Convert the verified Day 3 extraction into one deterministic, portable,
content-hashed row per file while parsing only officially supported filename
semantics. A directory listing alone was not accepted as a manifest.

## Question → experiment → evidence → conclusion

**Question:** Can every extracted pump file be represented exactly once with
portable identity and archive lineage, without opening audio or inventing
machine/session semantics?

**Experiment:** Traverse the frozen extraction in sorted relative-path order,
validate every path and filename against the registered official pattern,
calculate per-file SHA-256, serialize canonical CSV, and reconcile count and
bytes with the Day 3 receipt. Repeat the complete build and compare CSV hashes.

**Evidence:** Both builds produced SHA-256
`999a2072415fe29d4e8b5f92d863f40edee93148bce2595fd5fbe74b93fb2d39`.
The CSV has `4,209` rows, `4,209` unique relative paths, `4,209` unique stable
file IDs, and represents `1,347,065,196` bytes, exactly matching the receipt.

**Conclusion:** The extraction has reached the **manifested** governance state.
It has not reached the decoded-audio **audited** state and is not ready for
split creation or modelling.

## Observed filename/path inventory

These are local manifest observations backed by official filename semantics,
not audio-decoder results.

| Provided partition | Domain | Role | Normal | Anomaly | Total |
|---|---:|---:|---:|---:|---:|
| `train` | source | train | 3,000 | 0 | 3,000 |
| `train` | target | train | 9 | 0 | 9 |
| `source_test` | source | test | 300 | 300 | 600 |
| `target_test` | target | test | 300 | 300 | 600 |
| **Total** |  |  | **3,609** | **600** | **4,209** |

Each registered section (`00`, `01`, and `02`) has `1,403` rows. This count
does not imply that sections are independent physical pumps.

## Identity decisions

- `file_id` hashes dataset configuration ID plus relative path.
- `file_sha256` hashes raw bytes without audio decoding.
- Equal content hashes are permitted and are not silently collapsed.
- `filename_index` remains a four-character filename token.
- `attribute_text` remains uninterpreted; pump serial/fluid subfields were not
  promoted into machine identities or experimental groups.
- `parent_recording_lineage` remains `unknown` on all rows.

## Automated and manual checks

| Check | Result |
|---|---|
| Focused manifest unit/failure-path tests | 12 passed before final generation |
| Full repository test suite | 53 passed after documentation/gate updates |
| Receipt row reconciliation | `4,209 = 4,209` |
| Receipt byte reconciliation | `1,347,065,196 = 1,347,065,196` |
| Unique relative paths | 4,209 |
| Unique stable file IDs | 4,209 |
| Portable-path scan | No personal absolute paths |
| Determinism rerun | Identical CSV SHA-256 |
| Excel formula QA | 18 observed/expected groups passed; no formula errors |
| Excel visual QA | Summary and both manifest column panels inspected |

## Versioned artifacts

| Artifact | Purpose |
|---|---|
| `configs/data/mimii_due_pump_manifest.toml` | Dataset, receipt, output, parser, and hash settings |
| `src/argus/data/manifest.py` | Deterministic builder and invariants |
| `scripts/build_manifest.py` | Reproducible command-line entry point |
| `tests/data/test_manifest.py` | Positive and adversarial manifest tests |
| `data/manifests/mimii_due_pump_recordings_v1.csv` | Canonical per-file rows |
| `data/manifests/mimii_due_pump_recordings_v1.meta.json` | Portable provenance, summary, and scope guards |
| `docs/manifest_protocol.md` | Method and semantic boundary |

An ignored Excel review copy exists under `outputs/day4_manifest_review/` for
human inspection. It is derived from, and is not a replacement for, the
canonical CSV.

## Exit decision

Day 4 passes when the full repository test and policy checks pass and these
artifacts are committed from a clean diff. Day 5 may decode files for the
dataset audit. Day 5 must not create an experimental split or train a model.
