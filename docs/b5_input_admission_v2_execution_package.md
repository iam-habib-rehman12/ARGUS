# B5 input-admission v2 execution package

Habib approved this exact scope by replying **yes** on November 25, 2026.
The [approval record](audits/b5_input_admission_v2_2026_11_25/approval.json)
preserves the direct question/reply and prepared source bindings. The batch
has been invoked. Its allowance is spent and execution is sealed in both
source copies, as recorded in the
[source closure](audits/b5_input_admission_v2_2026_11_25/closure.json).
Initial delivery used returned buffers; closure reopened no metadata or runtime
outputs. The preparation below remains a historical scope snapshot.

Prepared on November 25, 2026 for Habib's review. The new metadata allowance
is pending; this package performs no real metadata or runtime-output reads.
The descriptive B5 comparison and fixed paired recipe remain adopted. The
November 19 grant, its approval, activation and closure remain sealed.

The new grant is `b5-matched-reference-input-admission-02-v2`. One sequential
batch would open these exact files at most once each, with a 64 MiB software
capacity per file:

| Input | Declared canonical LF SHA-256 | Proposed administrative exception |
| --- | --- | --- |
| `D:/FYP/Argus/data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | Shared metadata, including the four protected machine roles, solely for CSV shape/routing and projection. Retain only source training normals, source calibration normals and source selection declarations. |
| `D:/FYP/Argus/data/manifests/demand_noise_audio_audit_v1.csv` | `38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034` | Training and reserved evaluation-noise metadata, explicitly before batch freeze, under the unchanged archive-role source. |

These pins are existing source declarations. No preliminary hash, input
inventory or previous outcome read has checked them anew. Hashing, parsing
and projection use each sole authorized buffer. Protected values and role
summaries are discarded; protected machine audio remains excluded.

The destination is exclusively
`D:/FYP/Argus/outputs/b5_matched_reference_input_admission_v2/`.
Its ten names are `machine_inputs.json`, `noise_inputs.json`, and the grant ID
with `.debit.json`, `.input_01.attempt.json`, `.input_01.complete.json`,
`.input_02.attempt.json`, `.input_02.complete.json`, `.audit.json`,
`.outcome.prepared.json` and `.outcome.json`. Preparation neither creates nor
inspects that real destination. Input 1 failure stops before input 2.

[The request](../configs/evaluation/b5_matched_reference_input_admission_v2.json)
binds the exact scope and source inventory.
[The wrapper](../src/argus/governance/b5_input_admission_v2_execution.py)
requires an actual human approval record with the exact question/reply, request
hash, tested checkpoint commit, verification hash and fixed original root.
The pending [authority seal](../src/argus/governance/b5_input_admission_v2_seal.py)
has no approval digest, so real execution refuses before all source/input/
output inspection. Editing request flags or CLI arguments cannot activate it.

The seal is excluded from the request's source hashes to avoid a circular
approval/request digest. Its bytes remain included in clean source preflight.
After direct approval, only its actual decision pin is populated; source
preflight is refreshed and generated checks run from a clean committed
activation checkpoint before the original-root invocation. Executable request,
wrapper, reader and producer bytes must still match the approved preparation
commit. Changing them requires a newly reviewed request.

The wrapper consumes one immutable in-process invocation identity before
approval/source preflight. A failure after invocation spends the human allowance
even if no durable output reservation can be made. Missing runtime receipts
cannot restore it. The operator must immediately seal execution in both source
copies after the actual invocation, successful or failed, and record a source
closure addendum without reopening runtime evidence. Until that closure is
completed, the operator must not launch a second process. The kernel reserves
and flushes its debit before any metadata open. Partial receipts/packages and
failed publication never admit data or permit retry/refund.

Public failures retain typed, sanitized initial outcomes without original
cause/context. Pre-content failures report zero content opens. Kernel failures
preserve their actual v2 accounting. Initial success delivery uses returned
package/audit/outcome buffers, with no output rereads. Further package access,
analysis, or diagnosis of previous outcomes needs its own scope and accounting.

Generated tests exercise actual producer assignment/serialization, with
generated declarations and no producer dataset loaders or audio inspection.
They verify source-only review, pending refusal, approval/source tampering,
clean-source verification, exact execution bindings, invocation spending,
concurrent calls, failure stop/accounting and initial delivery.
The [preparation verification](environment/b5_input_admission_v2_preparation_2026_11_25.json)
records measured checks and the tested source checkpoint. This is software
readiness, with no diagnosis of the prior real failure and no experimental result.
The source preparation regression run passed **642 tests**, including 67 new
package checks and the 575 reader/diagnostics/governance regressions. The final
clean committed verification is recorded separately in the linked receipt.

The new metadata exception must be approved explicitly because
[AGENTS.md](../AGENTS.md) states “Never read, fit, calibrate thresholds, or
evaluate against protected data roles during development,” and the fixed
[noise-role source](../configs/data/demand_archive_roles_v1.toml) states
`evaluation_access = "final_noise_evaluation_only_after_frozen_batch"`.
This proposed batch makes only the two administrative metadata exceptions
described above. Gate 0, global protocol freeze, audio/features/scores,
model/threshold fitting and real benchmark execution remain excluded.

The approval question is preserved byte-for-byte in the request. Approval must
come directly from Habib after the completed preparation is presented; this
document, a prepared template or the instruction to prepare the package is not
approval of the protected metadata exceptions.

Default source-only review:

```powershell
$env:PYTHONPATH = 'D:/FYP/Argus/tmp/b5-readiness-source-checkpoint/src'
& D:/FYP/Argus/.venv-recovery/Scripts/python.exe -B D:/FYP/Argus/tmp/b5-readiness-source-checkpoint/scripts/read_b5_matched_reference_inputs_v2.py
```

Completion of the later authorized batch means either both packages are
admitted under a published COMPLETED outcome, or a fixed-code failure is
delivered and execution is closed. A rejection does not justify another
automated attempt. Admission still does not establish current audio bytes,
sample bounds, physical/session independence or unseen environments. The
restricted package and separately authorized audio-buffer adapter follow
successful admission.
