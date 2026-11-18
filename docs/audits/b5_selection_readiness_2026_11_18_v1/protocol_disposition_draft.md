# B5 experiment-readiness disposition and staged execution proposal

Prepared on **2026-11-18** by Codex from source, configuration and documentation,
then finalized from the authorized root operator's completion message.
**This remains an unadopted review proposal. It grants no new metadata access, audio
access, training, evaluation, commit or protocol freeze.** Habib is the
accountable project researcher; Codex is the implementation/operator assistant.
AI self-review is disclosed. Institutional acceptance and independent
reproduction are not asserted.

The objective is to make the already selected clean-versus-augmented B5
comparison executable with an honest claim. The
[project review](../../project_next_step_review_2026_11_18.md) explains why this
comes before additional model factors or product implementation.

## Current adopted choices

The authoritative choice record is the
[November 11 decision](../d4_d5_followthrough_2026_11_11_v1/decision_record.json),
including its explicit FPR and uncertainty-target fields. Older prose that
lists those two decisions as unresolved is superseded on those items.

| Item | Adopted choice to carry forward |
| --- | --- |
| Comparison | Fresh prospective two-arm B5 comparison; original DUE training versus DEMAND-augmented training. |
| Training | Same bound architecture, optimizer and feature policy; paired seeds 22082026, 22082027 and 22082028; 12 fixed epochs; augmentation probability 0.5 and uniform discrete training SNRs -6/0/6/12 dB. |
| References | Each encoder's own embeddings of the same clean training-window cohort; separately fitted section references; shared clean-training input normalization. |
| Scoring/calibration | Exactly five ordered windows per recording, `mean:none`; separate arm/seed thresholds from clean source calibration normals, empirical maximum normal FPR 0.1; no SNR-specific refitting. |
| Evaluation panel | Clean, +12, +6, 0 and -6 dB; both ROC-AUC and McClish-standardized pAUC at maximum FPR 0.1; every required section/cell retained. |
| Estimand | Separate treatment-minus-control endpoint deltas with equal fixed weights over the prescribed seeds, noisy conditions and sections; no pooling of section score arrays or renormalization after missing cells. |
| Formal benefit/harm criteria | Each noisy endpoint's adopted lower uncertainty bound must exceed zero; each clean section/endpoint lower bound, after averaging fixed seeds, must be at least zero. |
| FPR | Reported secondary measure per seed, condition and section; no additional experiment pass/fail guard or operational FPR guarantee. |
| Uncertainty target | Fixed trained models and realized mixtures; no future-training-seed or future-environment variability claim. The exact method remains unadopted. |

These decisions do not authorize running the historical
`due_demand_b5_augmentation_v1.toml`. Its enabled flags, mixed-input loaders,
old destination and unmatched treatment-reference branch are historical
behavior, not this prospective execution route.

## Completed structural metadata stage

The authorized root operator successfully completed the approved selection-sidecar
read and its initial reporting stage. The sole read attempt is now spent;
completion supplies no retry or additional inspection allowance.

The [private readiness decision](D:/FYP/Argus/outputs/b5_selection_metadata_stage_01_v1/readiness_decision.md)
contains the actual six section/class support cells, declaration and group
inventory, lineage unknowns, relationship findings, access accounting and
readiness conclusion. Its actual metadata values remain in that approved
private destination. This source proposal records the stage's completion and
research choices rather than reproducing or reanalysing those values.

The [export result](../../b5_selection_sidecar_export_result.md) remains the
historical producer handoff; its export-time read accounting is superseded by
the completed read's private record. The draft author did not reopen a split,
sidecar, producer receipt, live report, outcome, ledger or execution audit.
Structural parsing does not itself establish the truth or completeness of
declared relationships or independent sampling units.

## Proposed disposition when independent-unit evidence remains unavailable

**Recommended amendment for responsible adoption:** permit a descriptive
comparison on the exact frozen source-development panel, while retaining the
already adopted endpoints, recipe, pairing, references, scoring, weighting and
secondary FPR reporting. Identify every observation as a recording-level
declaration and preserve unknown physical/session relationships.

Under this amendment, compute the finite-panel endpoint values and paired
deltas, all section/condition/seed results, and the fixed weighted summaries.
Report the clean section deltas and observed false-positive rates directly.
Declare **formal inferential success not evaluated**: do not compute bootstrap
bounds, p-values, significance labels, confidence-based pass/fail, or population
generalization claims without supported independent units and an adopted method.
No bootstrap replicate count, statistical RNG, confidence level or replacement
margin is introduced by this descriptive amendment.

This proposed amendment does not silently replace the existing zero-margin
lower-bound criteria with point-estimate criteria. Until explicitly adopted,
those criteria remain the recorded rules and remain unevaluated. A positive
observed delta is a descriptive finding; a negative or inconclusive result
must be reported in full. The comparison cannot demonstrate unseen-target
performance, real factory noise robustness, machine/session independence,
fault diagnosis or physical-edge readiness.

If responsible review instead retains inferential pass/fail as a requirement
for this first run, the next prerequisite is independently permitted evidence
of the relevant recording/session and reused-noise-parent dependence. A new
parser, unique file IDs or a nominally large bootstrap count cannot supply
that evidence. The proposed whole-unit method and complete claim family must
then be reviewed against the actual support and a coverage-validation plan.
Do not infer group assignments from filenames or section labels.

## Proposed minimal source-input admission

The selection sidecar establishes structural declarations, not the complete
training/calibration/audio admission package. Its approved field allowlist
does not contain the training/calibration memberships or the audio paths and
raw-byte digests needed by a real driver. The spent administrative export
grant cannot be reused for this purpose.

Propose a **new, separately approved administrative metadata batch** that opens
each of the following two exact CSV files at most once. Debit the batch before
either content-open; failures spend it; no retries, preliminary content hashes,
alternative inputs or replacement outputs. This proposed allowance is one
batch attempt with at most two explicitly disclosed file-open attempts, not
an existing grant and not a model-experiment query allowance.

| Proposed input | Declared source pin and administrative scope |
| --- | --- |
| `D:/FYP/Argus/data/splits/mimii_due_pump_primary_v1.csv` | Canonical LF SHA-256 `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`, declared in source and matched during the preceding export. Current contents must be checked from this new authorized buffer. The new exception must explicitly allow the shared table's protected-role metadata to be read before projection. Export only existing source training normals, source calibration normals and source selection rows. No protected rows, values or role summaries, no role reassignment. |
| `D:/FYP/Argus/data/manifests/demand_noise_audio_audit_v1.csv` | Canonical source pin `38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034`, declared by source configuration and not reverified here. This contains metadata for the fixed training and reserved evaluation archive pools. Permit only administrative binding to the existing archive-role configuration; no audio, listening, channel suitability judgment or outcomes. |

Proposed new immutable destination:
`D:/FYP/Argus/outputs/b5_matched_reference_input_admission_v1/`.
Its role-filtered machine-input and noise-input packages, audit, debit and
failure outcomes must have fixed paths and exclusive creation. Missing required
bindings, existing output artifacts, pin/schema drift, duplicate memberships or unsafe paths
must stop before further content access. Hash and validate each supplied
buffer once, then project from memory. Return the admission summary from
memory; any subsequent input/report content inspection needs its own recorded
scope and accounting. Actual counts are derived only during approved admission.

For machine rows, retain parent/file identity, declared raw digest and relative
path, role, source domain, section, condition and available lineage/duplicate
declarations. Preserve unknown lineage. Protected audio remains excluded even
under the proposed shared-metadata exception. Normal-validation, target
adaptation and both final-test roles are never eligible for this source run.
Calibration anomalies are excluded from the proposed minimal package.

For noise, retain file/archive digests, declared path, channel/container/sample
metadata, existing integrity/readability and level flags, and the inherited
fixed archive role. The
[archive-role source](../../../configs/data/demand_archive_roles_v1.toml)
declares ten training and seven evaluation archive groups by SHA-256. These
are source-config counts, not newly audited groups or independent environments.
Require empty training/evaluation archive and file-digest intersections. All
sibling channels retain their archive role. The eligibility rule must carry
forward the existing integrity/readability, silence/endpoint exclusion and
near-full-scale-warning policy; do not choose candidates after model outcomes.
Fresh permitted-content verification must establish the bytes actually used.

This two-file proposal deliberately does not open the mixed machine manifest,
decoded-audit table, split metadata JSON or existing data receipts. A future
real adapter must consume the newly admitted, role-filtered package rather
than silently falling back to a loader that opens those other files. If the
adapter genuinely requires additional evidence, disclose and separately scope
the exact input before content access; do not expand this two-file grant.

## Explicit noise staging proposal

The source records document project-owner authorization for private DEMAND
use and prohibit redistribution. This does not automatically resolve the
evaluation-pool timing rule `after_full_final_batch_freeze_only`.

Propose the following attributable interpretation for this new comparison:

1. Permit the exact administrative noise-metadata binding above before outcome
   access. This explicitly covers reserved evaluation-archive metadata before
   the batch freeze; it permits no evaluation-noise waveform content.
2. Freeze the complete recipe, machine memberships, noise archive assignments,
   eligibility/channel/crop/RNG policy, paired mixture mapping, scoring,
   reporting, claim scope, destination and query budget. Use all eligible
   candidates under the carried-forward rule rather than outcome-guided choice.
3. Permit training-noise content only for the treatment's source-normal
   training under the reviewed driver. Freeze the trained encoder/reference/
   threshold state for all prescribed arm/seed combinations before opening
   reserved evaluation-noise content for this complete evaluation batch.
4. Open evaluation-noise content only for the fixed source-selection stress
   panel; verify hash/sample/role identity and immutable mixtures, then score
   both arms using the same realized input for each seed/condition/parent.
   Carry forward the legacy within-seed pairing and prospective mixture RNG
   mapping; do not inherit the generated evaluator's cross-seed shared-view
   policy inadvertently. No additional model/threshold selection is permitted.

This is an experiment-specific stage proposal, not permission to open any
protected machine role. It does not reclassify an archive holdout as a verified
unseen environment or establish physical/session independence between noise
pools. The exact channel/crop/RNG implementation must be reviewed and bound
before content execution; this draft does not invent a new realization policy.

## Proposed complete experiment budget and failure rule

After the research amendment and permitted source admission are accepted,
review and implement one real-data adapter and runner with generated
verification. Commit/release and real execution remain separate attributable
actions. Bind a clean producing checkout, relevant transitive sources,
environment, configuration, admitted inputs, immutable destination and ledger
before starting a real experiment.

The proposed eventual execution grant is **one complete batch attempt** for the
adopted two arms, three seeds and five conditions. Its internal planned scope
is six encoder fits, six own-clean-reference fits, six normal-only threshold
fits, and thirty arm/seed/condition selection-score panels. Each panel retains
all three prescribed sections and both endpoints. These are planned operations,
not independent samples, previously executed experiments or an approved budget.
The batch includes one initial report generated from its in-memory results.
No exploratory seed, architecture, SNR, aggregation, threshold, candidate
selection or repeated analysis is added.

Debit the complete run before the first approved real-content operation.
Maintain append-only substage receipts for attempted input verification,
training, reference/calibration fitting, scoring and report generation, with
actual content-open counts and the predetermined driver loop. Repeated reads
inside an authorized loop must be declared and recorded; calling them part of
one batch does not hide their exposure. Do not promise a per-audio-file
one-open implementation until it is implemented and verified. Failure spends
the batch, preserves partial evidence, and prevents resume/retry or replacement
under that same grant. A later attempt requires a separately reviewable scope.
Historical selection exposure remains unknown rather than reset to zero.

Stop on absent authority/bindings; pin or lineage mismatch; protected role;
duplicate or overlapping machine/noise memberships; unequal arm inputs;
non-finite values; missing required section/class support; forbidden refitting;
changed frozen state; or exhausted ledger. Undefined secondary metrics retain
their reason and are not replaced with zero. Any undefined required ranking
cell stops the planned complete comparison; do not drop cells or reweight.

## Decision requested after the completed readiness report

After reviewing the private readiness decision, the recommended researcher
choice is to **adopt the descriptive fixed-development-panel amendment**.
This means retaining the prescribed recipe, endpoints, pairing, weighting and
secondary FPR reporting, and reporting observed panel metrics and paired deltas
with formal lower-bound success criteria unevaluated. It does not make the
descriptive result a formal pass/fail replacement.

The alternative is to retain inferential pass/fail and defer the real comparison
until independently permitted lineage/dependence evidence and an exact method
support it. No additional source access follows from choosing that alternative.
Neither research choice is adopted by this draft.

**This one researcher decision requests no input-admission, audio or experiment
execution permission.** The earlier two-file administrative admission proposal
remains planned and unapproved; its concrete guarded implementation and
verification are not supplied by this draft. Prepare and verify that exact
admission scope before requesting separate approval. That later approval must
explicitly disposition early evaluation-noise metadata and the four-role
shared-machine-metadata exception for the fixed split table.

An approval of that preparatory stage does not authorize audio or a real run.
Once the real adapter, fixed source/environment checkpoint and final input
bindings are reviewable, seek separate approval of the exact complete
experiment batch. Preserve the previous grants, blocked v1 uncertainty contract,
adopted November choices, historical results and applicable Gate 0/reproduction
qualifications. No retrospective approval, global gate passage or institutional
signature is inferred from a project-owner choice.

## Source basis

- [November 11 adopted decision](../d4_d5_followthrough_2026_11_11_v1/decision_record.json).
- [Existing uncertainty/admission proposal](../../b5_uncertainty_admission_contract.md).
- [Staged protocol draft](../d4_protocol_preparation_2026_11_09_v1/protocol_draft.md).
- [Current project review](../../project_next_step_review_2026_11_18.md).
- [Source-selection export result](../../b5_selection_sidecar_export_result.md).
- [Development-role policy](../../../configs/leakage/mimii_due_pump_development_v2.toml).
- [Legacy recipe and declared source pins](../../../configs/experiments/due_demand_b5_augmentation_v1.toml), used as recipe/source evidence, not an enabled runner.
- [Fixed noise archive assignments](../../../configs/data/demand_archive_roles_v1.toml).
- [Noise-source authorization/limitations](../../noise_source_registry.md).
- [Dataset-source lineage limitations](../../source_registry.md).

The draft author performed no public web investigation, live or saved metadata
inspection, model test, experiment, noise listening, source-data hash
verification or protected-role content access. Its completion update uses the
authorized operator's message; the actual metadata evidence remains private.
