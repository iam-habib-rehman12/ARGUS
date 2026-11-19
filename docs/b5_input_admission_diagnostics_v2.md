# B5 input admission diagnostics v2

This source milestone adds typed rejection codes to a versioned pure codec.
Its [contract](../configs/evaluation/b5_input_admission_diagnostics_v2.json)
fixes the report fields, validation policy, frozen source pins and zero real
access allowance. The November 19 grant remains spent and its activation stays
closed. The earlier outcome identifies only a combined hash/projection stage;
these diagnostics do not establish the cause of that historical failure.

Each failing v2 validation check raises an immutable `InputAdmissionRejected`
with one `DiagnosticCode`. Classification never examines exception text.
Public boundaries replace unexpected implementation errors with
`INTERNAL_ERROR` and discard the internal exception context. The failure record
contains only schema/version identifiers, REJECTED status, the fixed code and
two false disclosure/authority flags. It carries no rows, labels, paths, IDs,
source hashes, field values, counts, buffers or original exception text.

| Code | Rejection category |
| --- | --- |
| `BUFFER_INVALID` | Supplied buffer type, emptiness or capacity |
| `PIN_INVALID` | Expected canonical metadata digest format |
| `PROVENANCE_INVALID` | Supplied provenance reference |
| `UTF8_INVALID` | UTF-8 decoding |
| `DIGEST_MISMATCH` | Canonical LF digest against its expected pin |
| `SCHEMA_MISMATCH` | Exact columns or row width |
| `CSV_MALFORMED` | Strict CSV syntax |
| `ROUTING_INVALID` | Shared machine routing role |
| `SEMANTICS_INVALID` | Retained declaration semantics |
| `IDENTITY_CONFLICT` | Retained identity, byte, path alias or group conflicts |
| `MISSING_REQUIRED_CELL` | Required retained machine cells or eligible noise role support |
| `ARCHIVE_BINDING_INVALID` | Archive assignment or inventory |
| `CROSS_DATASET_CONFLICT` | Retained machine/noise byte intersection |
| `INTERNAL_ERROR` | Unexpected error without a trusted typed classification |

The v2 codec retains the v1 validation order and acceptance rules. An accepted
buffer returns the existing `MatchedReferenceInputProjection` type and exactly
the same package and receipt bytes as v1. Protected machine rows receive only
CSV shape and routing checks before discard. Calibration anomalies are
discarded as before. Declared noise eligibility, archive isolation, unknown
flags and warning handling keep their existing behavior. Unknown physical
lineage, audio identity and sample bounds remain unverified.

The implementation adds no real reader, CLI or activation. Pure validation
accepts supplied memory buffers without performing file I/O or granting access
to obtain them. The test-only lazy batch harness labels its counters simulated
and denies real admission. Separate integration tests substitute v2 pure
codec functions into the unchanged v1 kernel in memory, using fresh generated
temporary files. They verify actual generated-file opens, durable accounting,
sequential stopping and failure without partial admission. The frozen v1
kernel continues to emit its original stage-only outcome; typed diagnostics
have not been deployed to that reader.

Run the generated checks from the source checkpoint with the pinned recovery
Python, plugins disabled, bytecode/cache writes disabled and temporary files
outside the checkpoint:

```powershell
$env:PYTHONPATH = 'D:/FYP/Argus/tmp/b5-readiness-source-checkpoint/src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:/FYP/Argus/tmp/b5-input-diagnostics-v2'
$env:TMP = $env:TEMP
& D:/FYP/Argus/.venv-recovery/Scripts/python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_matched_reference_input_diagnostics_v2.py tests/governance/test_matched_reference_input_projection_v2.py
```

Any later real attempt needs a separately prepared scope and direct approval.
This source work reopens no metadata, output or spent-grant ledger and permits
no audio, features, scores, fitting or benchmark evaluation. Gate 0 and the real
experiment allowance remain pending or zero. The next integration milestone is
a separately reviewed reader that carries these fixed codes into its retained
failure outcome while keeping the existing debit, stop and publication rules.

Measured source/generated verification passed **503 tests**: 267 new diagnostic checks and 236 related regressions, with no failures, errors or skips.
The [verification record](environment/b5_input_diagnostics_v2_verification_2026_11_19.json)
pins the tested source and environment. These are software/generated-fixture
checks; no real metadata diagnosis or experiment result is claimed.
