# DEMAND candidate admission review protocol

> Historical Day 29 prerequisite protocol. The project owner later authorized
> controlled private DEMAND use for the primary MIMII DUE study, superseding
> its source-use hold. The Day 29 receipt and code remain immutable historical
> evidence; current DUE experiment requirements are in
> `docs/due_demand_experiment_plan.md`. No redistribution is authorized.

## Question

Do the accepted source-governance and waveform-audit evidence, plus explicit
human reviews, justify considering any DEMAND candidate for training-only
noise augmentation?

## Current decision boundary

This is a **prerequisite review**, not an admission or experiment. Its builder
checks pinned Day 26/28 receipt identities, accepted audit status, all 272
candidate rows, and each archive's 16 `chNN.wav` files. It groups sibling
channel files by their archive identity. This grouping prevents channels from
one archive being treated as independent examples; it does not prove that
each archive is one independent recording session.

The builder never opens waveform samples, chooses a channel, assigns a data
role, or admits, mixes, augments or redistributes audio. Every input row must
remain `candidate_unreviewed` and `admitted_for_augmentation=false`.

## Admission prerequisites

All of these are currently required before a separate admission decision:

1. Day 28 identity/readability audit accepted and candidate inventory exact.
2. The official licence conflict is resolved by an authorized human decision;
   the project must not infer legal meaning from the record or API field.
3. Supervisor/source-use authorization and redistribution constraints are
   documented. Authorization to use internally does not imply redistribution.
4. A documented human semantic review establishes that the candidate audio is
   suitable for the proposed augmentation purpose. Channel selection must be
   prospective and recorded before model results are viewed.
5. Recording-session lineage and cross-dataset evaluation overlap are
   verified or bounded by a conservative isolation rule.
6. A new experiment protocol freezes source groups, channel policy, segment
   sampling, mixing, SNR schedule, seeds and metrics before model training.

The admission-review code intentionally reads human decisions as `false` until
evidence is added through a reviewed configuration change. A clean technical
audit alone cannot pass these human/legal gates.

## Current finding

Day 28 verifies 272/272 files, grouped as 17 archive identities with 16
channels per archive. All are readable and byte-verified. The official source
receipt still records disagreement between the record prose licence and API
licence metadata. Semantic suitability, session lineage, supervisor use
authorization and overlap with pump evaluation recordings remain unverified.
Therefore the current decision is `withheld_pending_manual_review`; zero
files are admitted.

## Reproduction

```powershell
python scripts/review_demand_noise_admission.py
python -m unittest tests.data.test_noise_admission -v
```

Acceptance requires unchanged candidate/source receipt hashes, exact candidate
coverage, 16 distinct channel IDs per archive, zero assigned/admitted rows,
deterministic output, and a committed-builder replay. Passing this review
never itself grants admission; update the protocol and decision log only after
the manual blockers have auditable evidence.
