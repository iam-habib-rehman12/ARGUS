# B5 D4/D5 uncertainty and data-admission review

**Review draft — not a scientific freeze or execution authorization.**

Prepared on 2026-11-14 following the request to work on the next B5 step.
The user selected **“Simultaneous bounds proposal (Recommended)”** in the
current conversation. The question explicitly limited that selection to the
proposal to prepare; it did not adopt a statistical method or permit data
access. Codex prepared the implementation and this self-review. Institutional
authority, independent reproduction and real-data independence are not claimed.

The machine-readable draft is
[`b5_uncertainty_admission_contract_v1.json`](../configs/evaluation/b5_uncertainty_admission_contract_v1.json).
It pins `AGENTS.md`, the adopted 2026-11-11 D4/D5 decision, and the staged
protocol draft by SHA-256. It copies the prior adopted choices without altering
their source record. The new review validator rejects drift in those choices.

## What is already adopted

- A fresh paired B5 comparison with the existing architecture, feature policy,
  three seeds, 12 epochs, augmentation probability 0.5 and training SNRs
  -6/0/6/12 dB.
- Each encoder's own reference on the same clean training windows;
  `mean:none` recording scoring; clean normal-only calibration at empirical
  maximum FPR 0.1, reused unchanged across conditions.
- Co-primary ROC-AUC and McClish-standardized pAUC at maximum FPR 0.1.
- Separate treatment-minus-control endpoint deltas with equal fixed weights
  over seeds, noisy conditions and sections. Every required cell must remain
  visible; section score arrays cannot be pooled or missing cells renormalized.
- Each noisy endpoint's lower bound must be strictly above zero. Each clean
  section/endpoint lower bound, after averaging fixed seeds, must be at least
  zero. FPR remains secondary and does not add a pass/fail guard.
- Uncertainty concerns the fixed trained models and realized mixtures.
  Future training-seed and environment variability are outside that target.

The new simultaneous-bound **proposal direction** is recorded separately from
these adopted choices. All numerical and methodological details below remain
proposals for responsible research review.

## Proposed uncertainty procedure

| Item | Concrete proposal for review |
|---|---|
| Claim family | Eight lower bounds: two noisy endpoint deltas, and two endpoints for each of clean sections 00/01/02 |
| Nominal family coverage | 95% simultaneous one-sided lower coverage |
| Multiplicity | Bonferroni allocation over the eight lower bounds |
| Marginal lower tail | `(1 - 0.95) / 8 = 0.00625`; this corresponds to a nominal 99.375% one-sided marginal lower bound |
| Method | Paired whole-independent-unit percentile bootstrap |
| Sampling unit | A supported independent recording/session group; unit evidence must be established at an authorized metadata stage |
| Drawing | Sample whole units globally with replacement, carrying all their parents and section/class labels together |
| Pairing | A single draw multiplicity applies to each parent's complete arm/seed/condition score vector |
| Fixed state | No retraining, reference refitting, calibration refitting or fresh noise draw during resampling |
| Numerical proposal | 20,000 replicates; RNG seed 20261114; NumPy linear quantile interpolation |
| Sparse replicate rule | Stop inference if any required section/class cell is undefined; do not drop cells, discard draws or retry until valid |
| Unknown grouping | Keep inference blocked until the responsible design decision and supporting dependence evidence exist |

These values are not adopted defaults. The 20,000-replicate proposal places
roughly 125 ordered bootstrap outcomes in each proposed lower tail; that is
design arithmetic, not a Monte Carlo precision guarantee. Coverage evaluation
and its simulation plan still need review once the unit/dependence design is
settled. Percentile bootstrap bounds are approximate. Bonferroni addresses the
claim family only if the marginal bounds are valid; it does not repair unknown
dependence, insufficient groups or biased input selection.

Whole units may contain multiple classes or span sections. Splitting a session
to enforce section/class strata would destroy that grouping. The global-draw
proposal preserves such groups, then calculates the same fixed equal-section
estimand from each resampled cohort. A missing required class causes the entire
inferential computation to stop under the proposed sparse rule. Responsible
review may need to amend this design before a scientific freeze; observed
scores must not drive that amendment.

The original recording-level bootstrap helper is not substituted for this
procedure. Windows, repeated seed scores and repeated noise views are not
independent experimental samples. Known session identities do not by themselves
prove independence between sessions, and unknown lineage cannot be promoted to
verified independence by assigning unique strings.

## Decisions and evidence required

Every item below remains `pending` in the draft. The current implementation
cannot turn a populated JSON approval field into authentic authority.

| Decision | Review answer and supporting evidence needed |
|---|---|
| Sampling unit and dependence | Actual known/unknown recording, session and machine lineage; aliases/excerpts; why proposed units can support the stated conditional inference |
| Method and coverage | Adopt/amend/reject the proposed approximate percentile bounds and nominal family coverage; define the coverage-validation plan |
| Replicates, RNG and sparse rule | Adopt/amend/reject count, RNG, interpolation and whole-analysis stop behavior; assess feasibility for the pre-outcome cohort structure |
| Claim family and multiplicity | Adopt/amend/reject the complete eight-bound family; specify any additional claims and their treatment |
| Metadata access stages | Identify exactly which metadata may be inspected, by whom, at which stage and under which controlling authority; protected machine roles remain excluded |
| Evaluation-noise content stage | Resolve `after_full_final_batch_freeze_only` in the controlling admission record and define the permitted binding stage |
| Mixture pairing and realization | Decide the real-run mixture mapping and RNG/crop/channel policy; within-seed/condition arm inputs must match |
| Query budget and retries | Define run/scoring/inspection/reanalysis query units, failures and retry debits, prior-exposure handling and an attributable allowance |
| Input lineage/hash closure | Specify the authorized-stage evidence for parents, split membership, byte hashes, sample bounds and disjoint noise pools; complete it after permitted content verification |
| Producing commit and execution | Review the implementation, bind a clean committed checkout/configuration/environment and provide separate attributable execution authority |
| Gate 0 dispositions | Resolve applicable outstanding governance and historical-reproduction dispositions; this implementation does not pass or waive them |

The real-run mixture mapping deserves an explicit decision. The generated
evaluator shares one realized view across seeds, whereas the legacy protocol
describes within-seed pairing and does not adopt sharing across all seeds.
The generated choice is not transferred automatically into the real experiment.
The resampling prototype preserves complete vectors under either mapping;
real-data adapter and validation changes would still require a reviewed scope.

## Staged admission without circular preflight

| Stage | Purpose and required boundary |
|---|---|
| 1. Authorized metadata preflight | Resolve permitted grouping/count/source metadata and dependence evidence without reading protected machine content or generating outcomes. Access and query rules must already exist. |
| 2. Scientific freeze | Fix method, claim family, parameters, sparse behavior, estimand and real mixture design before outcome access. Metadata needed for this stage must have been permitted separately. |
| 3. Permitted content binding | At the approved noise/content stage, verify bytes, parent lineage, sample bounds, manifests and mixtures under the frozen design. Record new bindings without changing scientific choices. |
| 4. Authorized execution | Require the completed closure, query reservation, applicable dispositions, clean producing commit, verified environment and separate execution authority. |

Content hashes cannot be required as a pretext for opening content before its
approved stage. Conversely, a scientific freeze cannot substitute for content
verification or execution permission. The meaning of a frozen “final batch”
does not grant development access to `final_source_test` or `final_target_test`.
All four permanently protected machine roles remain excluded.

The metadata stage is currently blocked, the protocol is unfrozen and the
real-data query budget remains zero. The validator reports these blockers
without opening a recording/noise manifest, audit table or audio file.

## Implemented mechanics and scope

`b5_contract.py` checks the draft schema, source hashes, unchanged adoption,
eight-claim family, explicit proposal status and pending decision inventory.
It rejects duplicate JSON keys, non-finite constants, activation flags and
self-declared approvals. Every stage remains unauthorized. Its execution
guard also rejects a caller-supplied dictionary claiming readiness.

The generated noisy-selection driver includes this validated review assessment
in its receipt before fixture creation. A malformed draft stops the driver.
A valid blocked research draft still permits the existing generated software
checks; it never enables a real-data driver.

`paired_recording_resampling.py` provides generated-only panel and draw
mechanics. Panels retain parent IDs/hashes, source selection roles, section/
class metadata, known synthetic lineage, groups and a
`parent x seed x condition x arm` score array. Whole-unit multiplicities preserve
all paired axes. Snapshots are copied, hash-bound and read-only; unknown or
split groups and protected roles reject before score-value access.

The kernel checks sampled class coverage without discarding or redrawing an
invalid replicate. It calculates no confidence intervals and evaluates no
scientific acceptance rule. Synthetic unit names and identifier-byte hashes
are software witnesses, not evidence of real recording independence or
byte-verified machine audio. The requested next uncertainty implementation
must follow responsible adoption of a complete method and its admissible data
design.

## Reproduction and review outcome

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/review_b5_uncertainty_contract.py
```

Exit code 0 means the draft is structurally valid; the report still says
`VALID_DRAFT_BLOCKED`. The CLI has no execute, dataset or manifest option.
The current draft cannot be advanced by changing flags or pending entries.
Reviewed decisions should be recorded with their evidence in a subsequent
version under an explicitly scoped implementation.

The concrete next research review is to adopt, amend or reject the proposal
and settle the decision/evidence table, beginning with permitted metadata
access and unit/dependence support. No additional model architecture, SNR,
threshold or scoring-rule search is introduced.

The subsequent [metadata and resampling feasibility packet](b5_metadata_and_resampling_review.md)
details that first scope and demonstrates the sparse-rule design risk with
generated unit-support maps. It leaves this contract and all its decisions
unchanged. The verification below is the original source snapshot, preceding
the additional feasibility module and CLI.

The focused generated-only verification passed **378 tests** with no failures,
errors or skips in **214.883 seconds** (JUnit duration). This includes 40 new
contract/resampling tests and 338 prior regression tests. The source-only
preflight verified 82 current source/configuration bindings and the pinned
recovery environment. Draft assessment remained `VALID_DRAFT_BLOCKED`, with
all eleven decisions pending and every real-data stage unauthorized.

The measured verification receipt is
[`b5_contract_v1_verification_2026_11_14.json`](environment/b5_contract_v1_verification_2026_11_14.json).
It binds the JUnit output, current sources, new tests and unchanged earlier
software receipts. These are working-tree software checks, not gate verification
or a committed-builder replay: the checkout remains dirty. No confidence
interval, real-data experiment or scientific acceptance was calculated.
Historical decision records, results and earlier software receipts are preserved.
