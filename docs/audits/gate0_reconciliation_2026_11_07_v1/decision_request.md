# Gate 0 reconciliation decision request

- Request ID: `gate0-reconciliation-2026-11-07-v1`
- Date: 2026-11-07
- Status: **PENDING SUPERVISOR/TEAM REVIEW — NOT APPROVED**
- Gate 0: **NOT DECLARED PASSED**
- Snapshot HEAD: `679c7ba3274e8b3bd2b3cc8a1e4a52203efe53c1`
- Scope: documentation and metadata reconciliation only; no data execution, repair, replay, commit or change to historical evidence.

## 1. The one decision requested

**Record one supervisor/team disposition of the gate framework, preservation-compatible acceptance criteria and bounded follow-up scope.** The recommended disposition is to keep experimental execution blocked, resolve the governance conflicts and authorise only specifically named contract/reporting repairs after review. Preparing this request is not that authorisation.

The review outcome belongs in a new, attributable decision record referencing this request and its evidence receipt. `decision_record.json` is an unapproved template, not an executable permission mechanism or a signature. No reviewer identity, approval date or institutional authority has been inferred.

## 2. Question → procedure → evidence → conclusion

**Question.** What must be reconciled before a baseline-integrity gate can permit another research experiment without relabelling preserved history as compliant reproduction?

**Procedure.** Inspect the existing audit, PSD scope gates, reviewed Gate 0–7 definitions and ADR-009. Check current Git status and hash identities of the earlier audit's 14 source/config/document parents and four deliverables. Check the three previously dirty receipt-safety paths against committed HEAD bytes. No experiment was run.

**Evidence.** DI = directly inspected; RV = independently checked in the stated scope; PR = project-reported; U = unresolved; P = proposal requiring approval.

| Evidence | State and limitation |
|---|---|
| Current checkout | RV: clean at preparation start, HEAD `679c7ba3274e8b3bd2b3cc8a1e4a52203efe53c1`. New review files will change the working-tree status; this is not gate verification. |
| Earlier audit identities | RV: all 14 recorded parent hashes and all four recorded deliverable hashes still match. This binds earlier findings to unchanged inspected bytes, not a new experiment or test-suite run. |
| Receipt-safety changes | RV: correction note, B5 verifier and its tests are present at current HEAD; local and committed SHA-256 bytes match. The earlier audit's dirty-tree description remains correct for its older snapshot, not the present one. |
| ADR-009 | DI: repository records Approved Option A, approval date 2026-11-06 and retained `mean:none`. External signatures are not authenticated by reading this record. No change to this ADR is proposed. |
| Scoring/verifier defects | Earlier RV: AUD-001 and AUD-002 synthetic counterexamples. Relevant source hashes are unchanged; no fix or fresh probe is claimed here. |
| Tests | Earlier RV: 21 allowlisted synthetic/code-only tests passed, one deselected. No new tests, full suite, neural reproduction or clean-tree gate acceptance were run for this package. |
| Historical reproduction | U: Day 40/B5 producing-code identity remains unresolved. Present-day tracking and preventive guards do not repair historical provenance. |

**Conclusion.** A stale uncommitted-files blocker is resolved at this snapshot. The authority, historical-acceptance, scoring/verifier, reporting and experimental-authorisation blockers are not thereby resolved. Gate 0 cannot be declared passed by this package.

Evidence locations: `../project_status_2026_11_07_v1/audit.md` §§2, 5, 6, 8, 10; `../project_status_2026_11_07_v1/audit_receipt.json`; `../../project_specification.md` §§33, 38; `../agent_audit_2026-11-06_v1/gate_definitions.md`; `../../decisions/ADR-009-score-standardisation-fit-role.md` Decision, Consequences and Approval. Exact document hashes and validation scope belong in `evidence_receipt.json`.

## 3. Proposed authority and crosswalk — decision D1

P: retain the PSD's scope-control gates as the base framework, subject to explicitly recorded superseding decisions such as ADR-009. Treat the reviewed Gate 0–7 document as a proposed detailed research/engineering checklist unless the supervisor/team expressly adopts it. Use namespaced IDs `PSD-G1`–`PSD-G6` and `REV-G0`–`REV-G7`; never equate gates merely because their numbers match.

`gate_crosswalk.csv` maps all six PSD gates and eight reviewed gates without declaring passage. In particular:

- PSD-G2 requires a first separate source/target evaluation before advanced DG; development invariants seal the available protected target roles. **Defer advanced DG** until the supervisor records how this prerequisite is satisfied or formally qualifies its development-only scope. A wording change cannot unseal protected data or demonstrate target generalisation.
- PSD-G4 is a purchasing gate, not REV-G4 INT8 parity. Physical profiling or a report does not authorise a purchase.
- PSD-G5 stretch restrictions remain independently applicable; the reviewed sequence does not remove them.
- PSD-G6 and REV-G6/7 concern separate prospective final-test preparation/execution. This reconciliation grants no final-test access.
- Reviewed quantitative criteria, fallback model choices and sign-off roles remain proposed until reconciled. They must not be selected retrospectively to make observed results pass.

Required recorded disposition: governing documents, crosswalk adoption/refinement, named authorised reviewer roles, and each specific prerequisite qualification. Until then D1 is pending.

## 4. Preservation-compatible acceptance — decision D2

P: accept historical outputs only at their demonstrated maturity, retaining original bytes and attaching separately identified amendments. Do not substitute a later commit into an old producing receipt, rename calibration-fit history as train-fit execution, or turn a corrected table into model reproduction.

| Item | Proposed acceptance boundary |
|---|---|
| B4 comparison repair | Distinct method-aware corrected rows and their amendment may count as a table repair; not pretrained transfer or replay. |
| Random-frozen disclosure | Use method IDs and explicit random-frozen labels in current reporting; preserve frozen mislabelled outputs with a versioned explanatory cross-reference rather than rewriting them. |
| Day 40/B5 provenance | Keep historical reproduction OPEN unless a lawful unchanged replay is actually demonstrated. Later committed prevention and receipt safety are separate accomplishments. |
| Historical calibration-fit processing | Preserve as historical development evidence; ADR-009 forbids any new calibration-fit standardiser processing, including diagnostic replay. |
| Parameter/reporting conflicts | Produce an approved variant-bound erratum and correct prospective generators only within a separately authorised repair scope. The unchanged configured B5 count is 45,131 by the earlier analytical check, not hardware measurement. PANNs count binding remains unresolved. |
| Gate test acceptance | Replace stale minimum-test-count claims only by an approved, explicit coverage/command/snapshot contract. Never change assertions merely to obtain a green result. Full-suite safety and status remain unmeasured. |

Approval of this boundary would qualify evidence, not close a reproduction defect. If the existing gate still requires unavailable/forbidden historical replay, the gate remains blocked unless an attributable, explicit scope qualification is recorded. No principal final-result independent-reproduction requirement is waived by this proposal.

## 5. Bounded repair contract — decision D3

P: authorise source-only repairs of AUD-001/AUD-002 and approved reporting errata, with synthetic tests and no archived-score processing. This is a requested scope, not current authorisation. Existing source/config/results stay unchanged during preparation of this package.

### AUD-001: scoring decision

Affected source: `scripts/run_b5_scoring_ablation.py`, decision branch cited in audit §6, AUD-001. The repair must preserve candidate, arm, fit-role and distinct-seed identity; use the complete preregistered three-seed evidence for each arm; reject duplicate or missing identities; require strictly positive full three-seed mean AUC delta, positive paired CI lower bounds in at least two distinct seeds, and FPR ≤ 0.10 for every required seed. Shortlisted rows cannot stand in for the full candidate evidence. Arm-pooled observations cannot count as independent seeds. No replacement of `mean:none` follows from fixing the branch.

Required synthetic regression witnesses include the previously reproduced one-seed/two-arm false acceptance and three-seed deltas `+0.1, +0.1, -0.8` with mean `-0.2`. Also cover incomplete/duplicate seeds, absent full-grid evidence, non-finite values, one FPR failure and a valid complete same-arm case. These are toy values, never experiment metrics. If arm-combination semantics are not specified, fail closed and return for review rather than invent pooling.

### AUD-002: window verifier

Affected source: `scripts/verify_b5_window_export.py`; existing synthetic tests: `tests/models/test_b5_window_export.py`. Reject non-finite values in compared window/recording/reference quantities before arithmetic or parity reporting. Reconcile role, label, section and recording identity between every relevant window and recording row; reject missing, duplicate or inconsistent identities. Failure must not overwrite historical receipts. Cover NaN, both infinities, metadata mismatch, key/count mismatch and valid finite parity with synthetic fixtures. Neither the earlier witness nor this proposed repair establishes archived-score corruption.

### Repair stop/go

- Go only after a recorded D3 scope names approved files, required tests, reviewer and explicit commit permission, if a commit is intended.
- No fitting, training, data-cache/window derivation, archived-score reprocessing, threshold recalibration, historical replay or experiment execution is included.
- Preserve existing work; use a new output directory for new receipts. Scope exclusions and adverse results stay visible.
- After repair, run the approved dataset-free tests and policy checks; test result counts alone do not constitute a gate pass.

## 6. Protocol preparation and query budget — decisions D4/D5

D4 requests a yes/no decision on whether a **new prospective matched-reference B5 protocol may be prepared after the approved integrity repairs**. Preparation is not execution permission. It must specify unchanged `mean:none`, permitted development roles, verified parent lineage/hashes/sample bounds, both arms' references fitted on their own clean training-normal embeddings under the same reference-fitting policy, full comparison units/seeds, uncertainty, fixed selection-query/multiplicity limits, permitted threshold diagnostics and a new immutable receipt destination.

D5 must bind the environmental-noise admission authority and exact parent-safe split/protocol scope, and establish a fixed development-query ledger before any permitted-data execution. The contradictory older/later noise-admission statements remain unresolved; unauthorised historical use has not been proven. Previously generated metric rows are not a fresh independent selection set or a known count of independent queries.

**Current authorised data-query budget from this package: zero.** No SNR sweeps, new candidates, downloads, diagnostic standardiser fits or Model P variants are permitted by preparing or reviewing it. Any later execution needs its own named approval, frozen protocol, hash closure, eligible clean checkout and stop/go criteria. Threshold fitting, when separately authorised, is normal-only on `threshold_calibration_source`; that role must never fit score standardisation. Standardisers, if separately authorised, fit normal `model_train_source_normal` only.

The four protected roles remain unread during development: `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`.

## 7. Reviewer disposition and acceptance record

`acceptance_matrix.csv` records each prerequisite, evidence provenance, proposed acceptance and unresolved owner/decision dependency. Its states are not institutional sign-off.

| Decision | Required recorded content | Current state |
|---|---|---|
| D1 | Governing gate authority, namespaced crosswalk and prerequisite qualifications | Pending |
| D2 | Preservation-compatible historical acceptance and unresolved-replay disposition | Pending |
| D3 | Exact synthetic contract/reporting repair scope, tests, reviewer and separate commit permission | Pending |
| D4 | Protocol preparation permitted/withheld; no execution grant | Pending |
| D5 | Noise-authority binding, query ledger/budget and next prospective execution stop/go | Pending |

Reviewer identity, role/authority, date, approval evidence reference, document hashes, exceptions and authorised actions must be recorded. A supervisor/team may approve bounded preparation while leaving Gate 0 unpassed; neither state implies experimental permission. If review is withheld or conflicts persist, retain the descriptive pipeline/evidence and keep dependent experiments blocked.

## 8. Checks and interpretation limits

- [x] Prior audit's 14 parent and four output SHA-256 identities revalidated.
- [x] Three formerly dirty receipt-safety files checked against current committed bytes.
- [x] Clean preparation-start snapshot observed; no gate/replay acceptance inferred.
- [ ] Supervisor/team authority and D1–D5 disposition recorded.
- [ ] Approved source repairs implemented and tested.
- [ ] Current complete-suite safety/status established under an approved contract.
- [ ] Historical model reproduction demonstrated.
- [ ] New experiment separately authorised.

Document/CSV/JSON structural checks, parent-preservation checks and policy results will be recorded in `evidence_receipt.json`; they apply only to this review package. No audio, materialised cache/checkpoint, split/manifest rows, score-table rows or protected outputs were opened. No data derivative was generated, so this is documentation-parent binding, not `development_cache_write` acceptance. No metrics, external signatures or hardware evidence were fabricated.

**One next instruction: have the authorised supervisor/team record D1–D5 against this package; keep experiment execution blocked.**
