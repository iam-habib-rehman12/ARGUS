# B5 selection-metadata access request

Prepared on **2026-11-15** after the generated metadata boundary. This is a
concrete proposal for the next research stage. **No access is authorized by
this document.** The current real-data query allowance remains zero.

## Decision requested

Authorize one attempt to read one existing, approved selection-only metadata
sidecar and produce one private structural report. This would establish what
parent/recording/session/machine declarations and section/class support are
known before deciding the uncertainty method. It would not compute outcomes.

The exact input and its responsible producer/provenance have been requested
from the project owner and remain unset. Codex has not searched real metadata
to discover a suitable file. If no selection-only sidecar exists, stop here
and scope its safe production separately; opening a mixed-role manifest and
filtering it after reading is outside this request.

| Proposed item | Scope to approve |
|---|---|
| Purpose | Record source-selection structural support, unknown lineage and contradictions |
| Input | One named existing JSON sidecar; exact path and responsible producer still required |
| Machine scope | Only `model_selection_source`, source domain, sections 00/01/02, normal/anomaly |
| Accountable researcher | Habib, as project technical lead, proposed for confirmation |
| Operator | Codex under the accountable researcher's instruction, proposed for confirmation |
| Query allowance | One attempted metadata content-open; no retries or second reads |
| Report destination | Proposed new private directory `outputs/b5_selection_metadata_stage_01_v1/`; no directory is created now |
| Research/execution scope | Structural metadata report only; subsequent stages remain pending |

## Exact permitted fields

The proposed top-level sidecar fields are `schema_version`, `parents`, and
`provenance_refs`. Each parent may contain only:

```text
parent_id, role, domain, section, label,
recording_id, session_id, machine_id, proposed_unit_id,
evidence_refs, relations
```

Each relation may contain only `other_parent_id`, `kind`, and `evidence_ref`.
The declared kinds are alias, overlapping excerpt, related channel, or temporal
dependence. Identity and evidence references remain opaque; no referenced file,
URL, audio path or evidence document is followed. Unknown lineage/group values
must be explicit nulls. Unknown evidence remains explicit; no names or groups
are inferred from filename conventions.

Only the exact named sidecar is proposed for content access. Training and
calibration metadata, all four protected roles, noise metadata, waveforms,
windows/caches, model outputs and historical score tables are outside the
allowlist. Scores, embeddings, thresholds, predictions and outcome summaries
cannot be hidden in additional fields. The producer must attest to the
sidecar's role/domain and field restriction before the reader opens it.
That attestation is a precondition, not proof supplied by this draft.

## Proposed query and stopping rules

1. Verify source/software and attributable access prerequisites without
   opening the sidecar. An incomplete authorization, unspecified input or
   unsupported producer guarantee stops before data access and uses no query.
2. Reserve and debit the single query durably immediately before attempting
   the sidecar content-open. Opening failure, partial read, parse failure or
   validation failure spends that attempt. No refund or automatic retry.
3. Open only the approved sidecar once. Hash and strictly parse the same byte
   buffer; do not reread the file for its digest or a revised report. Reject
   duplicate JSON keys, non-finite values and fields outside the allowlist.
4. Stop on unexpected roles/domains, unclear provenance, conflicting source
   bindings, malformed identities or forbidden content. Record the failure
   and debit; do not repair the input by further reads. A later attempt needs
   a separate decision.
5. Produce one immutable structural report in the approved new destination;
   refuse replacement of an existing report. One initial delivery and review
   by the named researcher is included in the proposed purpose and debit,
   using the same in-memory report without another content-open. Subsequent
   Codex inspection or reanalysis of real metadata/saved report content needs
   explicitly recorded additional accounting and scope.

The proposed one-attempt allowance is **not yet adopted**. Historical
selection exposure remains unknown, rather than reset to zero. Broader run,
score, calibration, retry and inference budgets remain unresolved.

## Output and evidence limits

The report would retain the actual sidecar-byte SHA-256, attributable access
and producer/source bindings, the attempted-query receipt, six section/class
parent counts, declared unit support, unassigned/unknown lineage and
contradictions. The report would preserve dependencies across sections/classes
and avoid treating windows, seeds or views as independent recording units.

The sidecar hash would verify only the bytes read. It would not verify audio
bytes, the truth/completeness of declarations or independent sampling units.
This first real scope proposes no feasibility probability, bootstrap draws,
confidence interval, performance metric, model fitting, threshold fitting or
scientific acceptance decision. The existing generated arithmetic/validator
must not be repurposed by renaming real identities to `synthetic:`. Generated
software size limits are not real-data sample-size criteria.

## What must be supplied or decided

Only the three metadata-stage decisions are requested now:

| Contract decision | Information/disposition required |
|---|---|
| `metadata_access_stages` | Exact sidecar, producer and safe role/field-filter provenance; accountable reader/operator, attributable authority and permitted purpose/destination |
| `query_budget_and_retry_rules` | Adopt or amend the proposed one-attempt rule, including failure debit and prior-exposure handling |
| `gate0_dispositions` | Attributable disposition identifying which D1/D2 qualifications apply to this metadata stage and whether it may proceed under this limited scope |

The last item concerns this stage's prerequisites. It does not require us to
claim a global Gate 0 pass, waive historical reproduction or read protected
roles. D3 source-repair authorization is already recorded and is not being
requested again. The already selected uncertainty direction, adopted recipe,
metrics and margins need not be revisited for this metadata decision.

An approval belongs in a subsequent attributable scoped record. Preserve the
blocked v1 contract and historical records as their original snapshots. The
real reader and its accounting still need implementation and generated
verification under the approved scope before the single real attempt. No
file-content access follows automatically from a JSON flag or this proposal.

## Source and preparation verification

The source-backed request record is
[b5_metadata_access_request_v1.json](audits/b5_metadata_access_request_2026_11_15_v1/request_draft.json).
It separates proposed defaults from missing facts and leaves every access
flag false. Its source hashes are declarations about documentation/code bytes,
not metadata or audio. Preparation changes documentation only.

The request follows the current
[uncertainty/admission contract](b5_uncertainty_admission_contract.md), whose
metadata stage is blocked, and the
[D4/D5 adopted-choice record](audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json),
which retains a zero real-data allowance. The existing
[generated metadata boundary](b5_generated_metadata_boundary.md) supplies
software witnesses only. All prior measured verification receipts and the
blocked contract remain byte-identical during this preparation.

The [preparation verification](environment/b5_metadata_access_request_v1_preparation_2026_11_15.json)
records source-hash, request-structure, link and preservation checks. No model
tests were rerun for this documentation-only change. The preceding **484-test**
result remains historical software evidence; it is not a test run for this
request, gate acceptance or metadata access.
