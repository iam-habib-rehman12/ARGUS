# B5 two-file administrative input admission

Prepared November 18, 2026 after Habib adopted the descriptive B5 comparison.
This implementation is ready for generated verification, **not approved real
execution**. The descriptive amendment grants no new metadata access or real
training. The two previous metadata grants are spent and remain unchanged.

## Proposed exact exception

One new administrative batch attempt would open these two files, sequentially,
at most once each:

| Input | Declared canonical LF SHA-256 | Proposed administrative exception |
| --- | --- | --- |
| `D:/FYP/Argus/data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | Read the shared table's metadata, including normal-validation, target-adaptation and both final-test roles, solely for CSV shape/routing and projection. Export only source training normals, source calibration normals and source selection declarations. No protected values, records or role summaries are exported or analysed. |
| `D:/FYP/Argus/data/manifests/demand_noise_audio_audit_v1.csv` | `38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034` | Bind training and reserved evaluation archive metadata to the existing fixed archive-role source. This explicitly permits reserved evaluation-noise metadata before batch freeze; it permits no waveform access or channel suitability review. |

These are existing source declarations, not newly checked input hashes. Each
pin is verified only from that file's sole authorized read buffer. The maximum
64 MiB per input is a software capacity bound, not a sample-size adequacy rule.

The approval question must explicitly adopt both exceptions. The project's
permanent protected-role rule and the existing evaluation-noise timing rule
are why the current implementation cannot proceed to real inputs under the
descriptive choice alone. This does not request global Gate 0 acceptance or
permission to read protected machine audio.

## Implemented flow and accounting

[The pure codecs](../src/argus/governance/matched_reference_input_projection.py)
accept supplied CSV buffers, check canonical hashes/exact source schemas and
project immutable declaration packages. They perform no file I/O and confer
no access permission.

[The two-file kernel](../src/argus/governance/matched_reference_input_read.py)
requires exact absolute input paths, declared hashes, source archive binding,
provenance, grant and output destination. It exclusively reserves a new output
directory, then writes and flushes the irreversible batch debit before any
input open. Existing or partial destinations prevent another attempt, including
races and debit failures. Each file has a durable reservation journal, actual
open-attempt accounting and a separate completion journal. If the split fails,
the noise file stays unopened. Open, capacity, hash, parse, validation and output
failures spend the reserved attempt; there is no retry or refund.

Packages and audit are written exclusively. A prepared COMPLETED outcome is
flushed before atomic, non-replacing publication of the final outcome. Only
that final marker with matching package/audit hashes accepts the packages.
Incomplete artifacts remain failure evidence and cannot become training inputs.
No raw parsing exception is copied into failure reporting; only fixed stage
names and exposure counters are returned. Initial report delivery uses the
returned buffers, without reopening outputs. Later inspection, package reads
or reanalysis require their own scope and accounting.

The proposed fixed destination is
`D:/FYP/Argus/outputs/b5_matched_reference_input_admission_v1/`.
Its fixed names are `machine_inputs.json`, `noise_inputs.json`, and grant
`b5-matched-reference-input-admission-01-v1` with `.debit.json`,
`.input_01.attempt.json`, `.input_01.complete.json`, `.input_02.attempt.json`,
`.input_02.complete.json`, `.audit.json`, `.outcome.prepared.json` and
`.outcome.json`. This preparation creates none of those real destinations.

## Declaration and lineage limits

The machine package retains existing parent ID, raw-byte digest, relative path,
source role/domain/section/condition, provided partition/access and available
parent-lineage/duplicate declarations. Calibration anomalies are excluded.
Every required retained role/section/class cell remains required. Duplicate
retained IDs, byte hashes, path aliases or cross-role declared groups stop the
projection. No IDs are invented from filenames or sections.

Routing discarded roles before reading their other values limits the claimed
isolation to the retained cohorts. It does not newly verify retained-versus-
protected relationships. The exact split pin preserves declared provenance;
it does not become a fresh global contamination audit. Unknown physical/session
lineage remains unknown. The split has no sample-count or audio-header evidence.
Future authorized audio verification must establish bytes/header/sample bounds
before feature extraction or cache/window writes.

Noise packages carry the existing fixed archive roles, file/archive identity,
declared integrity/readability, paths, container/channel/sample metadata and
eligibility flags. Training-unusable candidates stop; evaluation-unusable
candidates remain ineligible under the carried-forward rule. Near-full-scale
flags remain warnings. Historical admission fields are preserved and cannot
grant new audio authority. Archive/file-byte intersections and declared machine/
noise byte intersections must be empty. Sibling channel files retain their
archive role; there is no listening, channel selection or semantic ranking.
Declared eligibility does not verify current audio bytes, physical independence
or unseen environments.

The broader machine manifest, decoded-audit table, split metadata JSON, existing
data receipts and live metadata outputs are outside this request. The current
shared loaders reopen such inputs and are not used by these codecs/kernel.
A future adapter must consume the new restricted package and its separately
authorized audio buffers. It cannot silently fall back to a shared loader.

## Review and activation boundary

[The request](../configs/evaluation/b5_matched_reference_input_admission_v1.json)
fixes the inputs, output, proposed allowance and required source inventory.
[The source admission boundary](../src/argus/governance/b5_input_admission.py)
verifies the adopted scope and source declarations without touching data or
runtime ledgers. Its real-read API unconditionally refuses before all I/O.
Edited readiness flags, another root or a copied checkout do not activate it.

```powershell
$env:PYTHONPATH = 'D:\FYP\Argus\tmp\b5-readiness-source-checkpoint\src'
& D:\FYP\Argus\.venv-recovery\Scripts\python.exe -B scripts/review_b5_input_admission.py
```

Run from the source checkpoint. The default command reviews source/configuration
and the pinned software environment only; `--execute` is rejected before
inspection. A later direct human approval must be recorded with the exact
question, answer, source request and tested checkpoint. Separately verified
activation must fix the original root and one ledger before the actual read.
The pending request remains an immutable preparation snapshot.

No audio, features, scores, model/threshold fitting, benchmark metrics or
scientific inference are performed in this metadata stage. Real driver/channel/
crop/RNG verification and complete batch approval remain subsequent work. The
adopted formal inference disposition, secondary FPR policy and fixed-model/
realized-mixture target are preserved. Gate 0 and global protocol freeze remain
pending; the real-experiment budget remains zero.

The final source/generated integration passed **509 tests** with zero failures,
errors or skips: 156 new projection/kernel/admission checks plus 353 related
governance and source-preflight regressions. Source/configuration policy and
the source-only request review are recorded in the
[measured verification](environment/b5_input_admission_preparation_v1_verification_2026_11_18.json).
The checks cover alias/role rejection, exact pin validation, unknown eligibility
flags, concurrent reservations, partial writes/fsync failures, actual open
accounting, atomic success publication and unapproved execution refusal.
They use generated temporary files and source documents only. No real metadata
destination was created and no CSV, audio, score or live runtime receipt was
opened. Legacy tests that read the real shared split remain outside this stage.

The clean committed-source preflight and final checkpoint identity are retained
in `D:/FYP/Argus/tmp/b5-input-admission-preparation-v1/committed-source-preflight.json`.
Those are software checks, not a gate/model replay or real experimental result.
