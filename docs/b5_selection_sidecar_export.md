# Creating the missing selection-metadata file

Prepared on **2026-11-18**. The project already has a split table at
`data/splits/mimii_due_pump_primary_v1.csv`. Its existence was checked without
opening its contents. The missing sidecar is a smaller JSON file containing
only the records assigned to `model_selection_source`.

The technical source has now been identified; the project owner does not need
to locate an external producer. A source-pinned exporter is implemented and
tested with generated tables. **Actual administrative export is not yet
authorized.**

## The one decision needed

Allow one administrative metadata read attempt of that exact shared split
CSV to create the selection-only sidecar. Reading/hash-checking the CSV
necessarily reads its protected-role metadata before filtering. This is a
new, one-file exception to the current protected-role read and mixed-role
filtering restrictions. It is not supplied by the already approved
selection-only sidecar-read scope.

If authorized, the tool would:

1. Debit one separate administrative attempt before opening the shared CSV.
   Failed opens, hash/schema failures and write failures spend it; no retries.
2. Hash and project the same byte buffer. Match the historical canonical
   LF SHA-256 declaration from `docs/day6_review.md`:
   `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`.
   This pin has not been reverified against current table contents.
3. Export only existing source-selection declarations to
   `outputs/b5_selection_sidecar_producer_v1/selection_metadata.json`, with a
   producer receipt. Exclude protected rows, their values and role summaries
   from the outputs. Keep unknown recording/session/machine/group identities
   as nulls, rather than inferring them from filenames.
4. Leave the split unchanged. Open no audio, noise, feature cache or score
   table; run no training, threshold fitting, evaluation or uncertainty
   calculation. The separate approved sidecar-read attempt remains unused.

The exception concerns administrative metadata only. It would not authorize
protected recordings as development inputs, final-test performance inspection,
global Gate 0 acceptance or institutional sign-off. Any actual receipt must
acknowledge the protected metadata exposure; filtering cannot retroactively
make that shared-table read a selection-only read.

## Implemented and reviewable

[The pure export codec](../src/argus/governance/selection_sidecar_export.py)
uses the frozen split-column schema, validates the canonical source digest,
and projects only selected parents into the approved JSON schema. It follows
no evidence/audio paths and creates no rows from expected configuration counts.
It records raw/canonical metadata digests, the selected-parent count and the
sidecar digest. These do not verify audio bytes or independent sampling units.

[The one-attempt export kernel](../src/argus/governance/selection_sidecar_production.py)
creates an exclusive durable debit before one bounded input-open. Existing
outputs/debits reject retries and replacement; failures retain the spent
attempt. Its low-level binding does not authenticate authority. The public
entry checks the dormant proposal and refuses actual execution before any
shared-table read or debit. Editing proposal flags is not an approval.

The shared-buffer capacity is 64 MiB, a software bound rather than a cohort
size rule. The exported JSON uses the existing 16 MiB parser capacity. No
independence, adequate sample size or robustness result is claimed.

The [source-bound proposal](../configs/evaluation/b5_selection_sidecar_export_v1.json)
states exactly which protected-metadata exception is requested and keeps its
current administrative allowance at zero. The original
[one-attempt sidecar-read approval](audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json)
remains unchanged and unused. A later explicit human decision must be recorded
as a separate administrative scope, without changing the old approval into a
broader data grant.

## Current review command

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/review_selection_sidecar_export.py
```

This reviews source/configuration only and accepts no real export/input
options. It does not open the declared CSV. The exporter tests use generated
CSV bytes/files only; their sample identities and counts are software witnesses.
The final run passed **216 tests** with zero failures, errors or skips in
**29.37 seconds**, including **66 new exporter/controller tests** and 150
reader, approval, contract and source-preflight regression tests. The source-only
preflight verified **97 bindings**; source-only policy and preservation checks
passed. No real shared-table content was read and no actual grant was spent.

The [measured verification receipt](environment/b5_selection_sidecar_export_v1_verification_2026_11_18.json)
retains the exact command, JUnit/review hashes, source/test bindings and original
reader evidence. The checkout remains a working-copy source snapshot, not
clean committed gate verification or a committed-builder replay.
