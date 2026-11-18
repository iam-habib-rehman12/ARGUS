# B5 two-file administrative input-admission source review

Prepared November 18, 2026 from source and configuration only by Codex's
source-review agent. No split, noise audit, live report, sidecar, producer
receipt, ledger, audio, feature, score or Git data blob was opened. No tests
or experiments were run by this reviewer. This is disclosed AI implementation
review, not institutional acceptance or independent scientific reproduction.

The [adopted descriptive amendment](../b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.json)
grants no new metadata access or real experiment authority. Both preceding
one-attempt metadata grants remain spent. The proposed new stage is limited
to one batch, at most one content-open of each of two exact files, sequentially,
with an irreversible reservation/debit and initial delivery from memory.

## Exact proposed inputs and permission boundaries

| Input | Declared canonical LF SHA-256 | Required new decision |
| --- | --- | --- |
| `D:/FYP/Argus/data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | One administrative shared-table read including metadata for normal-validation, target-adaptation, final-source and final-target roles, solely for CSV shape/routing followed by permitted-role projection. No protected values or role counts exported or analyzed. |
| `D:/FYP/Argus/data/manifests/demand_noise_audio_audit_v1.csv` | `38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034` | One administrative read of training and reserved evaluation-archive metadata before full-batch freeze, explicitly resolving this metadata timing exception; no waveform, listening or channel selection. |

These are source-declared pins, not hashes remeasured by this review. The
future authorized kernel must validate each pin from its sole returned buffer.
The immutable proposed output root is
`D:/FYP/Argus/outputs/b5_matched_reference_input_admission_v1/`.
This proposed grant does not include the machine manifest, machine decoded
audit, split metadata JSON, historical receipts, cache lineage or any audio.

## Minimum faithful declaration packages

The [shared split schema](../../../src/argus/data/split.py) supplies file ID,
relative path, raw-file SHA-256 declaration, section/domain, partition/task,
condition, parent-recording-lineage and exact-duplicate-group declarations,
role and access class. Retain those fields without reinterpretation for only:

- Source `model_train_source_normal` normals: partition `train`, task `train`, access `fit`.
- Source `threshold_calibration_source` normals: partition `source_test`, task `test`, access `calibration`.
- Source `model_selection_source` normal/anomaly declarations: partition `source_test`, task `test`, access `development`.

Every prescribed role/section/class cell must remain present. Calibration
anomalies and all protected roles are excluded from the package. Reject
retained file-ID, byte-digest or path aliases and declared cross-role lineage
or duplicate-group conflicts. Unknown lineage remains unknown. Since protected
values are discarded before interpretation, this projection does **not**
freshly prove retained-versus-protected identity/digest isolation.

The split has no sample bounds, size, frame/rate/channel measurements, or
verified recording/session/machine identifiers. Two-file admission is therefore
sufficient for these input declarations, not a complete waveform/window
provenance package. The future separately authorized raw-audio adapter must
verify parent bytes and headers, derive actual sample counts and fixed window
bounds, then pass lineage checks before writing any derivative. It cannot
invent a decoded-audit row or reuse the current
[audit-dependent decoder](../../../src/argus/audio/waveform.py) unchanged.

The [DEMAND audit schema](../../../src/argus/data/demand_noise_audio_audit.py)
supplies file/archive identities, member/relative paths, expected and observed
size/CRC/SHA-256, integrity/decode statuses, PCM container/channel/sample
metadata, levels, silence/endpoint/near-full-scale flags, duplicate declarations
and historical candidate/admission flags. Preserve these declarations and the
inherited archive role; omit error-detail strings from packages/reports.
Historical `admitted_for_augmentation=false` is not a new authority denial or
grant inferred by this metadata projection.

## Carried-forward noise policy

The [fixed archive source](../../../configs/data/demand_archive_roles_v1.toml)
declares 10 training and seven evaluation archive SHA-256 groups and a
seed-derived ordered partition. These are source configuration counts, not a
fresh inventory or proof of independent environments. Validate the exact
partition from source, then require the permitted audit buffer to cover it.
All sibling files inherit their archive role. Do not select channels from
model outcomes. Require empty archive and file-digest intersections, including
ineligible declarations; byte-disjoint archives do not establish session or
physical-environment independence.

Carry the [existing candidate logic](../../../src/argus/audio/mimii_demand_dataset.py):
verified integrity and successful historical decode, mono PCM16 dimensions,
and the bound 16 kHz policy. Training silence, digital-endpoint and duplicate
candidates stop the batch. The existing evaluation route excludes those
candidates; retain exclusion reasons without admitting them to the future
audio pool. A near-full-scale flag remains a warning rather than an added
exclusion. All retained level/sample fields remain historical declarations
until fresh permitted-content verification. Do not promote them to current
measured results.

## Reviewed implementation boundary and future driver limits

The pending [source guard](../../../src/argus/governance/b5_input_admission.py)
unconditionally rejects real execution before I/O. Its inspector uses only
allowlisted source/configuration, verifies the adopted descriptive record and
exact request scope, and does not inspect runtime attempts. Changed proposal
flags or a copied checkout cannot activate this pending source version.

The [read kernel](../../../src/argus/governance/matched_reference_input_read.py)
reserves a new immutable directory, writes a durable debit and per-input
journals before sequential bounded opens, stops on the first failure, sanitizes
failure delivery and returns buffers without output rereads. Only a completed
outcome with matching package/audit hashes accepts both packages. Partial
outputs must never become admitted inputs. The kernel itself authenticates
neither human permission nor producer provenance.

Do not call the historical
[archive-role loader](../../../src/argus/audio/due_demand_augmentation.py)
or DEMAND pool loader here: they hash/reopen the noise CSV and open/hash audio.
Do not run the [historical B5 orchestration](../../../src/argus/models/due_demand_b5.py),
which also reads mixed machine inputs and cache lineage. A new driver must
consume the new packages with no fallback to those sources. Later package
inspection, audio access and the complete run require their own declared scope.

The existing evaluation-noise timing rule remains intact for waveform content.
For the future separately approved run, all encoder/reference/threshold states
must be frozen before reserved evaluation-noise content is opened. Preserve
the legacy within-seed paired mixture mapping; the generated evaluator's
shared cross-seed views must not silently become the real mixture policy.

No blocking source-guard issue was found in this working implementation
review. Parent-led generated integration, final source pinning and exact staged
review remain required. The only subsequent approval question should concern
the concrete tested two-file metadata stage with the two explicit exceptions;
it must not bundle audio or real experiment authority.
