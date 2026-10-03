# Day 29 review — DEMAND admission prerequisites and isolation groups

## Outcome

Day 29 did **not** admit any DEMAND audio. The fail-closed review verified the
pinned Day 26 official-source receipt and accepted Day 28 candidate CSV and
receipt. It checked all 272 candidate rows and found 17 archive identities,
each with the 16 distinct `ch01.wav` through `ch16.wav` channel files. These
archive groups are conservative provenance clusters; shared session lineage
is not independently verified.

The machine review returned `withheld_pending_manual_review`. The unresolved
gates are the official licence conflict, supervisor/source-use authorization,
human semantic audio review, recording-session lineage, and cross-dataset
evaluation-overlap clearance. All candidate rows remain
`candidate_unreviewed` and `admitted_for_augmentation=false`.

The official Zenodo record describes DEMAND as 16-channel environmental-noise
recordings, says this version provides 15 recordings, and states CC BY-SA 3.0;
the reviewed official API receipt separately recorded a `cc-by-4.0` licence
identifier and 17 current 16 kHz archive objects. These source statements are
preserved rather than reconciled by inference. See the [official record](https://zenodo.org/records/1227121).

## Evidence

- `configs/data/demand_noise_admission_review_v1.toml`
- `docs/noise_admission_protocol.md`
- `src/argus/data/noise_admission.py`
- `scripts/review_demand_noise_admission.py`
- `tests/data/test_noise_admission.py`
- `data/manifests/demand_noise_admission_review_v1.json`

The admission-review output is deterministic for the pinned inputs. The
unchanged builder was replayed from committed source
`ad332ba63c4f1c6bd92ef94dde9286945d09d0e6`; the report SHA-256 matched the
pre-commit value exactly:
`88233f0806a7fe90eb52fb80d16ff2a183c1aeed132ded1a72153d06866ab6cc`.
No candidate changed status during replay. The review is accepted as a
prerequisite/withholding decision, not as audio admission.

## Manual actions required before a new admission decision

1. Ask the supervisor to document whether internal training use is authorized
   given the official licence conflict, and what attribution/share-alike
   obligations apply. Do not redistribute DEMAND files.
2. Listen to a frozen, predeclared sample spanning archive groups and report
   whether the sound is a plausible additive background for machine audio.
   Record the chosen file IDs and decision before seeing augmented-model
   results. Do not choose channels based on MIMII scores.
3. Ask whether the department can confirm an acceptable conservative rule for
   unknown recording-session lineage and possible benchmark overlap. If not,
   keep the source blocked; archive identity is not proof of session identity.

No manual answer is assumed by this review. Until those items have evidence,
the research comparison stays blocked and the project continues with synthetic
software tests only.
