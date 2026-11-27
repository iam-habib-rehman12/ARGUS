# B5 v3 input-admission readiness

The next empirical milestone is the adopted descriptive clean versus
noise-augmented B5 comparison. The November 25 v2 metadata batch stopped after
one input-open attempt and its allowance is spent. The producer-path fix has
passed a generated manifest-to-reader test. The recorded closure does not
identify which validation check stopped the real v2 batch.

- [Adopted descriptive protocol](audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.md)
- [V2 closure](audits/b5_input_admission_v2_2026_11_25/closure.json)
- [V3 path fix and generated verification](b5_machine_path_fix_v3.md)

## Decision requested

Approve or decline one new, metadata-only B5 v3 batch for the
[exact prepared request](../configs/evaluation/b5_matched_reference_input_admission_v3.json).
Approval would cover these two administrative exceptions only.

| Sequential input | Exact file and scope |
| --- | --- |
| 1 | `data/splits/mimii_due_pump_primary_v1.csv`. Allow the shared CSV's protected-role rows solely for CSV structure and role routing. Export source training normals, source calibration normals and source selection declarations only. Discard protected rows without inspecting their remaining field semantics or exporting their values or summaries. |
| 2 | `data/manifests/demand_noise_audio_audit_v1.csv`. Allow training and reserved evaluation-noise **metadata** before batch freeze under the fixed archive assignment. The existing access rule for evaluation-noise audio still applies. |

Each input has a 64 MiB bound and one content-open attempt. The request
records the expected canonical LF SHA-256 for each input. After validated
approval and clean-source verification, the wrapper would write an exclusive
invocation receipt at `outputs/b5_matched_reference_input_admission_v3.invocation.json`.
The kernel would then reserve `outputs/b5_matched_reference_input_admission_v3/`
and durably debit the batch before opening either file. Check each hash from the same buffer
used for projection. Stop on the first failure and retain the fixed
diagnostic. There is no retry, refund, preliminary metadata hash read or
reopening of spent runtime receipts. Deliver the initial result from the
returned buffers. Both projected packages require a published COMPLETED
outcome with matching hashes.

## Go/no-go criterion

**GO for source review and generated verification. NO-GO for real metadata
execution until the two exceptions are explicitly approved.** The prepared
wrapper requires an approval record tied to the exact request SHA-256 and its
reviewed commit, a matching source approval digest, and a clean producing
checkout at the original root. The current approval digest is empty, so the
execution command refuses before inspecting any paths. No prior allowance
carries over.

A completed batch would admit metadata declarations only. Before running B5,
bind source training, calibration and selection audio to the admitted parent
identities, byte hashes and sample bounds. Bind the permitted noise pools and
paired mixtures, freeze the run configuration, and obtain the separate
audio/run disposition. Keep the protected final partitions sealed. On a
successful run, publish the complete fixed-panel ROC-AUC, pAUC and observed
false-positive-rate results, with the descriptive claim limits already adopted.

From the repository root with the pinned recovery environment:

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/review_b5_input_admission_v3.py --require-committed
$env:PYTHONPATH = 'src'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/governance/test_b5_input_admission_v3_request.py tests/governance/test_matched_reference_machine_paths_v3.py
```
