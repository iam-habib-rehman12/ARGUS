# Selection-only metadata export result

Completed on **2026-11-18** under the project owner's explicit reply,
**“Allow one metadata-only export (Recommended)”**. The approved administrative
attempt succeeded and produced **120 source-selection parent records**.
The historical source digest matched the exact bytes read. No source table
or output file was reopened to verify this result.

The [approval](audits/b5_sidecar_export_2026_11_18_v1/approval.json) remains
separate from the [Nov 15 sidecar-read scope](audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json).
The [original exporter plan](b5_selection_sidecar_export.md) is preserved as
the approved proposal snapshot; this document records the later outcome.

## Produced files and accounting

| Item | Observed result |
| --- | --- |
| Input | `data/splits/mimii_due_pump_primary_v1.csv` |
| Source bytes read | 1,625,873 |
| Source raw and canonical LF SHA-256 | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` |
| Output | `outputs/b5_selection_sidecar_producer_v1/selection_metadata.json` |
| Selected parent records | 120 |
| Sidecar bytes | 61,673 |
| Sidecar SHA-256 | `c1b1e11aa893c59471809965b7473c08c1963d4288e520f6d79ed7adc0daf9ba` |
| Administrative attempt spent | 1 of 1; no refund or retry |
| Separate sidecar-read attempt spent | 0 of 1 |

The output directory contains the exclusive debit, selection sidecar,
producer receipt and outcome. The [execution audit](audits/b5_sidecar_export_2026_11_18_v1/execution.json)
records the source/environment snapshot, approval binding, producer identity,
provenance reference, hashes, count and accounting. The producer is the
Argus fixed-source administrative selection-sidecar exporter v1, bound to
approval `b5-administrative-selection-sidecar-export-01` and approval SHA-256
`96b97df79fb2fcb5db12d1352c50173f28913070962d9f09dd3516a7d6c83a2a`.

## Access and research limits

**Protected-role metadata was read and administratively processed**, as
explicitly permitted for this one shared CSV. Only existing
`model_selection_source` rows in the source domain were exported; protected
rows, values and role summaries were not forwarded. The split was unchanged.
Audio, noise, feature caches and scores were not opened. No training,
calibration, inference, evaluation or uncertainty estimate was performed.

Recording, session, machine and proposed sampling-unit identities remain
null. File IDs are retained as declarations; they do not prove independent
recordings or verified audio lineage. No grouping was inferred, and neither
Gate 0 acceptance nor institutional approval is claimed.

## Verification and next dependency

**268 generated/source-only tests passed**, with zero failures, errors or
skips in **33.78 seconds**. The source/environment preflight verified
**100 bindings** in recovery Python 3.12.10. The
[activation verification](environment/b5_selection_sidecar_activation_v1_verification_2026_11_18.json)
records the exact test command, JUnit digest, test-source hashes and output
absence before execution. Generated tests verify debit-before-open,
single-buffer export, failed-attempt retention, fixed approval/path bindings
and concurrent-call rejection without a competing final audit.

The checkout is a dirty working-copy source snapshot. This was administrative
metadata processing and software verification, not gate verification or a
committed-builder replay. No commit or push was performed.

The missing sidecar and producer are now available. The next dependency is a
separate admission binding from this completed export to the existing
sidecar-read scope. Its one read remains unused; the exporter did not perform
the subsequent metadata review. The unknown grouping identities still require
research evidence before any independence or resampling claim.
