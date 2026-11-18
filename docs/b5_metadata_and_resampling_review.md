# B5 metadata scope and resampling feasibility review

Prepared on **2026-11-14** as the next step after the simultaneous-bounds
proposal. **Review preparation and generated software only.** The original
uncertainty contract remains unadopted, all eleven decisions remain pending,
Gate 0 remains unpassed and the real-data query budget is zero. Codex prepared
this packet and its software checks; independent research review is not claimed.

The next decision needs more than a choice of bootstrap settings. The proposed
stop-on-any-missing-cell rule can make the entire calculation abort even when
the original cohort contains every class. Whether this matters for Argus cannot
be determined until permitted metadata and unit/dependence evidence exist.
No real recording metadata, noise metadata, waveform or score was inspected.

## Concrete proposal for the metadata stage

This is a proposed scope for responsible review, not a new permission.
The controlling [staged protocol](audits/d4_protocol_preparation_2026_11_09_v1/protocol_draft.md)
and [uncertainty contract](b5_uncertainty_admission_contract.md) require separate
access rules, query accounting and applicable governance dispositions before
metadata access. Reading labels or counts is itself access and must be included
in that scope.

| Item | Proposed boundary to resolve before access |
|---|---|
| Purpose | Establish parent/session/machine dependence and section/class support for the fixed proposed source-development cohort, without computing outcomes |
| Machine role | Only the proposed `model_selection_source` source cohort for this uncertainty-design review; fitting/calibration metadata is outside this first request |
| Input | Exact named, role-filtered metadata sidecar with documented provenance and a fixed field allowlist; path, producer and controlling authority remain unset |
| Reader and authority | Named accountable researcher or authorized operator, permitted purpose, governing access record and expiry/stopping conditions; all unset |
| Permitted fields to review | Opaque parent identity; declared role/domain; section and class label; known/unknown machine/session/recording lineage; aliases/excerpts/channels; documented temporal relation or bounds; provenance/evidence references |
| Counts | Parent and proposed-unit counts by section/class; counts and group assignments remain unknown until permitted inspection |
| Hash declarations | Existing metadata digest fields may be declarations if explicitly permitted; reading audio to verify them belongs to the later permitted content stage |
| Noise metadata | Separate decision under `noise_content_access_stage` and the controlling `after_full_final_batch_freeze_only` restriction; this first machine-side request grants no noise access |
| Output | Minimal immutable provenance/support report with unknowns, contradictions, queries and source bindings; destination and access authority remain unset |
| Query accounting | Define a metadata query, bounded allowance, failed/partial reads, retries and prior exposure before access; current allowance stays zero and historical selection exposure stays unknown |

All four protected roles remain excluded: `normal_validation_source`,
`reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`.
A mixed-role manifest is not made safe by promising to filter its rows after
opening it. The future reader needs an approved role-filtered input and
enforcement before content access. Preparing this packet does not authorize
anyone to create that sidecar by reading protected data. A future adapter needs
its own reviewed implementation and verification scope.

The proposed sidecar's own byte hash can be established during an authorized
metadata read. That hash proves the metadata bytes used, not the underlying
audio, the truth of its declarations or independence between units. Do not
open content early to satisfy a later-stage hash requirement.

## Evidence needed to decide the sampling unit

| Question | Required evidence or explicit unknown |
|---|---|
| Are parents distinct original recordings? | Document aliases, overlapping excerpts, repeated encodings, related channels and parent provenance; different filenames/hashes are insufficient |
| Which parents share a recording session or physical machine? | Supported identities and known temporal relationships; never infer independence from a unique generated ID or filename convention |
| Which sessions may remain dependent? | Research justification for the proposed sampling population and independence assumptions, including repeated physical machines and collection conditions |
| Do candidate units span sections or classes? | Full unit-to-parent and unit-to-section/class support; do not split a known dependent unit to force strata |
| Does every required cell have original support? | Counts for normal/anomaly in sections 00/01/02; no omitted cells or weight renormalization |
| Can whole-unit draws lose cells? | Support sets for each required cell, including their overlap; counts alone do not determine the joint missing-cell probability |
| What remains unknown or contradictory? | Explicit null/unknown values, provenance conflicts and missing evidence; keep inference blocked until responsible disposition |
| How is reused noise treated? | Later-stage supported parent/session/mixture relationships and the adopted conditional uncertainty target; the fixed-mixture target does not automatically justify all machine/session dependence assumptions |

The retained estimand still averages the same fixed seeds, noisy conditions
and sections with equal weights. Windows, repeated model seeds and noise views
do not increase the number of independent recording/session units. Feasible
draws are necessary for this proposed calculation, but neither a sufficient
sample size nor evidence of valid confidence coverage.

## Generated check of the proposed sparse rule

`generated_resampling_feasibility.py` accepts only a small, explicitly generated
unit-to-cell support map. It accepts no scores, file paths, real metadata or
confidence-interval parameters. Each replicate draws **N whole units uniformly
with replacement N times**, matching the existing generated resampling kernel.
All parents and paired arm/seed/condition vectors in a unit retain one weight.

For required cells `c`, let `A_c` mean that a replicate contains no unit
supporting that cell. For a subset `S` of the six cells:

```text
P(all A_c for c in S) = ((N - units supporting any cell in S) / N)^N
p = P(any required cell absent), obtained by inclusion-exclusion over S
P(any of B draws invalid) = 1 - (1 - p)^B
```

The single-draw probability and each marginal probability are computed as exact
rationals, avoiding cancellation from summing overlapping absence events in
floating arithmetic. The batch formula uses a stable floating approximation;
it can round to one. Exact event-probability bounds `p <= P(batch abort) <=
min(1, B*p)` are also reported. These are mathematical bounds on drawing
events, **not statistical confidence bounds or coverage validation**.
The probability concerns the sampling mechanism over possible draws; a fixed
RNG seed selects one realization. This tool simulates no replicates and does
not change or evaluate the proposed seed.

The hard-coded preview uses the draft's proposed **20,000** replicate count:

| Generated design | Units | Probability a single draw loses any required cell | Probability any of 20,000 draws is invalid |
|---|---:|---:|---:|
| Every unit contains all six section/class cells | 2 | 0 | 0 |
| One normal-only unit and one anomaly-only unit, both spanning all sections | 2 | 0.5 | Approximately 100%; exactly `1 - 2^-20000` |
| Two distinct units per section/class cell | 12 | Approximately 0.5621843194 | Approximately 100% |
| One all-cell unit plus two units supporting complementary sets of three cells | 3 | `2/27`, approximately 0.0740740741 | Approximately 100% |
| One original required cell absent from every unit | 2 | 1 | Exactly 100% |

These are generated design examples, not Argus cohort counts or measured
research results. Even the zero-loss example has only two synthetic units;
it does not establish statistical adequacy or independence. The software limit
of 2..64 generated units and 1..1,000,000 replicates bounds this preview's
scope and arithmetic. It sets no real-data sample-size criterion.

The findings support reviewing the sparse rule before outcome access. They do
not adopt a probability tolerance, redraw rule, class stratification, replacement
method or altered estimand. The existing kernel still aborts on the first
undefined required cell without dropping or redrawing anything. Responsible
review may retain, amend or reject the procedure once the permitted structural
evidence exists; observed model scores must not drive those choices.

## Review worksheet and next handoff

Every answer below is currently **unset**. The source contract's decision fields
stay pending; populating this worksheet would not authenticate authority.

| Item to record | Current state |
|---|---|
| Metadata authority, named reader and exactly permitted input/fields | Unset |
| Query definition, bounded allowance, failures/retries and prior-exposure treatment | Unset; real-data allowance 0 |
| Applicable Gate 0 dispositions for the metadata stage | Pending; no waiver |
| Known/unknown lineage, complete support map and independence justification | Unknown; no metadata read |
| Sparse-rule feasibility for that supported structure and acceptable handling | Unknown; examples are generated only |
| Method/coverage validation plan, eight-claim family and numerical adoption | Pending; simultaneous-bounds direction only was selected |
| Noise access stage, real mixture mapping and eventual content closure | Pending |
| Clean producing commit, environment closure and separate execution authority | Pending |

The immediate human review is to settle the first three rows so that the
permitted metadata stage can become concrete. Scientific choices can then be
resolved using authorized structural evidence before any outcome access.
There is no real-data reader or executable scientific protocol in this packet.

The subsequent [generated metadata boundary](b5_generated_metadata_boundary.md)
implements that proposed schema and support checks with hard-coded fixtures.
It preserves unknowns and contradictory groups without inspecting real
metadata or resolving this packet's pending decisions.

## Reproduction and verification

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/preview_b5_resampling_feasibility.py
```

The CLI reads only source/configuration documents and Git metadata before
creating its five hard-coded support maps. It rejects dataset/manifest input
options. It includes the validated blocked draft and source-only preflight in
its output. Malformed source bindings stop the preview.

The **74 relevant tests passed** with no failures, errors or skips in
**23.18 seconds**, including **25 new feasibility tests** and 49 relevant
regression tests. The source-only preflight verified **84 bindings** and the
pinned recovery environment. The [verification receipt](environment/b5_metadata_review_v1_verification_2026_11_14.json)
binds this source snapshot, test output, generated design report and preserved
earlier receipts. Tests of the existing resampling kernel used generated score
panels and random draws; the new feasibility preview itself used neither.

They check exact probabilities against exhaustive draws, overlapping cells,
tiny probabilities, missing original cells, order invariance, invalid input
rejection and source-only CLI boundaries.

Earlier verification receipts and the original uncertainty/adoption records
are preserved as historical snapshots. The current source inventory has two
additional bindings (this module and its CLI). This dirty-checkout software
verification does not perform gate verification or committed-builder replay.
