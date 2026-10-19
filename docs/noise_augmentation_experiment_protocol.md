# Controlled noise-augmentation experiment protocol (prospective)

## Research question

Does training-only SNR-controlled additive noise improve anomaly ranking or
robustness under separately defined noisy evaluation conditions when the
model, features, train/validation/test split, seeds and evaluation procedure
are otherwise unchanged?

## Gate status

The Day 30 pipeline was exercised on deterministic generated waveforms only.
At that time DEMAND had no assigned experiment role and no dataset comparison
was run. On 2026-10-04 the project owner authorized controlled private use;
the active DUE-specific protocol is now `docs/due_demand_experiment_plan.md`.
No dataset training, model score, threshold or performance result is produced
by the Day 30 evidence.

Day 31 adds a composition-only check: generated waveforms pass through the
frozen SNR transform, frozen Day 9 log-mel extraction, and the unchanged B5
trainer/scorer in paired clean-versus-augmented synthetic runs. It confirms
software wiring and finite outputs only. It is not a dataset comparison,
does not calculate ROC-AUC/pAUC, and cannot establish that augmentation helps.
The original split membership is not loaded or modified; its pinned identity is
checked by the Day 30 configuration contract.

## Frozen experiment comparison

| Item | Clean-training condition | Augmented-training condition |
|---|---|---|
| Model | B5 compact CNN, unchanged | Same B5 configuration |
| Features | frozen Day 9 log-mel | Same frozen Day 9 log-mel |
| Split | `mimii_due_pump_primary_v1` | Exact same split/hash |
| Fit role | source-normal training only | Same parents/role only |
| Optimizer/epochs/seed | frozen Day 23 settings | Exactly the same |
| Validation | clean, deterministic | clean, deterministic |
| Primary test | untouched | untouched; never overwritten |
| Difference | no augmentation | configured SNR augmentation on train only |

Any later SNR/probability selection must use only permitted development roles;
the primary final test cannot tune source, SNR, probability, thresholds,
architecture or seed. The Day 30 values `p=0.5` and `[-6, 0, 6, 12] dB` are
software-test candidates, not approved final settings.

## Noise and provenance contract

Every augmentable sample is generated after split assignment and must inherit
one parent recording, one exact split role and its parent lineage. Training
augmentation accepts only `model_train_source_normal`. Augmented children
remain in that role and may not be copied into validation or test. Validation
is clean by default. Derived noisy evaluation conditions receive separate
condition and artifact IDs; the original clean test files/arrays remain
unchanged. Train/evaluation noise banks have distinct role labels and seeds.

Required provenance per child: parent recording ID and SHA-256, parent
lineage, split role, window ID/bounds, noise source ID/type/seed/SHA-256,
requested and achieved SNR, augmentation probability/draw, noise segment
bounds, keyed transform seed, epoch/view and derived waveform SHA-256. Configuration and experiment
IDs are retained alongside the rows.

## Leakage and evaluation gates before a real run

**Current interpretation:** item 3 below records the Day 34 stop condition.
ADR-008 supersedes that stop for the existing DUE split: an experiment may
proceed with file/recording-level separation while parent-session lineage is
unknown, provided this is stated as a limitation and no session-independence
claim is made. The split itself is not altered. Any detected cross-role
parent/session overlap remains a stop condition.

1. Revalidate the immutable split hash and recording-role membership.
2. Check machine/session identity, exact/near-duplicate recording identity,
   and parent recording lineage before generating any derivatives.
3. Do not treat unknown lineage as known or section IDs as verified physical
   machine IDs. The current leakage receipt passes recording-ID and exact-byte
   uniqueness but explicitly says parent recording lineage is unknown and
   cannot be proven disjoint. This uncertainty must remain in claims and
   reports; cross-role overlap discovered later stops the experiment.
4. Confirm every augmented child inherits its original parent's split role;
   verify no recording/session/byte identity crosses train/validation/test.
5. Verify validation is clean and deterministic and verify the primary test
   bytes are unchanged; build noisy test conditions only as separate derived
   artifacts.
6. Recalculate achieved SNR from the retained clean/noise components and
   require the frozen tolerance.
7. Evaluate ROC-AUC and standardized pAUC (plus source/target/domain reports
   where the protocol permits). Report threshold metrics, including FPR and
   confusion counts, separately from ranking metrics.
8. Report false alarms/hour only after defining contiguous monitoring
   exposure and an alarm-event/cooldown policy. Do not substitute clip-level
   false positives for events/hour without an explicit operational definition.

## Interpretation boundary

Generated white noise verifies data-flow, determinism, SNR arithmetic,
provenance and role protections only. Independent Gaussian draws are not
unseen acoustic domains. Only licensed, identity-checked, prospectively split
real noise sources can support experiments against a natural-noise condition.
Neither the Day 30 nor Day 31 synthetic pipeline report makes an improvement,
robustness, domain-generalisation, fault-diagnosis or edge-performance claim.

## Historical DCASE 2020 secondary pipeline note — 2026-10-03

The project owner superseded the earlier DEMAND use-stop and authorized its
use for controlled MIMII pump experiments. The separate DCASE 2020 scanner
preserves its official train/test folders and per-filename machine IDs. That
implementation remains secondary and is not the active experiment path. The
MIMII DUE split remains the primary, immutable split under ADR-008.

The Day 35 code and its fixture tests document the DCASE 2020 branch in
`docs/mimii_demand_pipeline.md`; they do not establish DUE compatibility or
real-data performance. The active experiment requirements are in
`docs/due_demand_experiment_plan.md`. DUE recordings are also not
noise-free, and the SNR means original DUE waveform versus added DEMAND
component. As of 2026-10-04, archive groups and a first experiment schedule
are prospectively pinned in the DUE plan/config: 10 training versus 7 held-out
archive groups, paired seeds 22082026-22082028, probability 0.5, and SNRs
{0, 6, 12} dB. These are not results or a claim of optimal settings; no real
augmentation run has occurred. The final-only noise groups must remain unused
until the evaluation batch is frozen.
