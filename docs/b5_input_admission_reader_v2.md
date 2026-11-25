# B5 input admission reader v2

This source milestone integrates the existing typed rejection diagnostics into
a versioned two-input kernel. The [contract](../configs/evaluation/b5_input_admission_reader_v2.json)
permits generated verification only. The implementation authenticates no access
authority and introduces no activation or CLI for real inputs.

[The new kernel](../src/argus/governance/matched_reference_input_read_v2.py)
forks the frozen v1 execution algorithm while reusing its binding/result types,
path validation and exclusive writer. It calls the v2 pure codecs directly.
The frozen v1 reader, activation, approval, closure and historical diagnostic
contract are unchanged. The spent November 19 allowance cannot be reused.

The directory reservation and fsynced batch debit precede all content opens.
Each input has a durable attempt journal before its sole bounded read. Failure
of input 1 stops before input 2. Completion journals and partial packages confer
no admission. A prepared COMPLETED outcome must be fsynced and atomically linked
without replacement to the final outcome path before success is returned.
Failed writes, partial receipts and publication races preserve reservation and
cannot permit retry or refund.

Failure outcomes use schema 2 and contract `b5-input-admission-reader-v2`.
Their nested `diagnostic` record uses the existing six-field diagnostics v2
schema and an exact typed code. The surrounding fixed fields preserve exposure
accounting, grant identity, stage and artifact-name accounting. Neither layer
includes source rows, labels, paths, hashes, buffers or exception text.
Unexpected and unclassified binding/filesystem failures use `INTERNAL_ERROR`;
this code does not identify their underlying cause. Capacity failures use
`BUFFER_INVALID`. Public exceptions are raised outside their internal handlers
so they retain no original cause or context. Pre-reservation rejection has no
durable outcome; an eventual human execution wrapper must account for invoked
allowances even if reservation cannot be persisted.

Accepted machine/noise packages and projection receipts preserve v1 bytes.
Success outcomes add the new schema/contract identifiers and keep package/audit
hashes and accounting. Initial delivery uses returned buffers. Only generated
test assertions reopen generated evidence; the execution kernel performs no
input or output rereads. A new final outcome still does not authenticate a
real grant or establish physical independence, current audio bytes or sample
bounds.

Generated verification covers every typed code at both projection boundaries,
actual v2 codec rejection, protected sentinel discard, LF/CRLF parity, bounded
content failures, debit and journal ordering, partial writes, fsync failures,
publication races, concurrent reservations and unconditional real-entry-point
refusal. The measured result and tested source/environment pins are recorded
in [the verification record](environment/b5_input_reader_v2_verification_2026_11_25.json).
The final run passed **575 tests**: 72 new reader checks and 503 related
regressions, with zero failures, errors or skips. These are software checks,
with no real metadata diagnosis or experiment result.

Run the focused generated checks from `D:/FYP/Argus`:

```powershell
$env:PYTHONPATH = 'D:/FYP/Argus/src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:/FYP/Argus/tmp/b5-input-reader-v2'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& D:/FYP/Argus/.venv-recovery/Scripts/python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_matched_reference_input_read_v2.py
```

The current source work is reviewable without touching the previous runtime
inputs, outcomes or spent-grant ledgers. The original checkout has prior
uncommitted work; this milestone's unit regressions do not claim clean gate
verification or a committed-builder replay. Gate 0 and real experiment budgets
remain pending or zero. The next empirical prerequisite is a concrete, separately
reviewed metadata scope and execution wrapper for this version. The restricted
package/authorized-buffer adapter remains subsequent implementation work.
