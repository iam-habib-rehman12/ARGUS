# ADR-008: Keep MIMII DUE as the primary benchmark

- Status: accepted by the project owner
- Date: 2026-10-04 (Asia/Karachi)
- Scope: dataset priority and the next research path; no split or result is changed

## Decision

MIMII DUE pump development data remains the primary benchmark for Argus.
The separate DCASE 2020 Task 2 MIMII implementation is retained as a tested,
secondary software path, but it is not the active research dataset and will
not replace, repartition, or be mixed into the primary DUE experiments.

The active empirical question is narrowly stated as:

> Under the frozen MIMII DUE pump protocol, does adding reproducible,
> SNR-controlled DEMAND noise to source-domain normal training improve
> performance on original DUE source and shifted DUE target recordings, and on
> separately derived held-out-noise conditions?

“Clean DUE” means the original, unmodified DUE recording condition, not
noise-free machine audio. The DUE clips already include machine and
environmental sound. SNR in the augmentation code is the measured ratio
between the original DUE waveform and the added DEMAND component; it is not a
measurement of the physical machine-to-background SNR.

## Why this is the best fit

The submitted title and PSD require source-to-target evaluation under
operational/environmental shift. The official MIMII DUE record explicitly
defines source and target domains with different conditions within a section.
The official DCASE 2021 task description says its domain-shift setting was
added after DCASE 2020, whose train/test recordings used the same recording
conditions. Therefore DUE directly supports the central domain-shift
question; DCASE 2020 does not replace it.

The current local DUE pump archive, decoded manifest, preprocessing contracts,
frozen split, and B1–B5 development work are already in place. Replacing the
dataset now would discard valid work without improving alignment to the PSD.

## Protocol boundaries

1. Keep `data/splits/mimii_due_pump_primary_v1.csv` and its receipts immutable.
   Do not create a new random split or move windows between roles.
2. Fit models and any learned preprocessing on `model_train_source_normal`
   only. Keep validation clean and deterministic. Use source development roles
   for model/SNR selection and source calibration normals for thresholds.
3. The strict primary track is source-only. Do not access target-domain audio
   for fitting, normalization, augmentation, early stopping, model selection,
   SNR selection, or threshold fitting.
4. All 600 `final_target_test` and 360 `final_source_test` recordings remain
   sealed until a frozen evaluation batch is authorized and logged. Evaluate
   every predeclared model/seed/condition in that batch; never choose a model
   from those final scores.
5. The three DUE sections are benchmark strata, not verified physical-machine
   IDs. Report source and target per section. Do not claim unseen-machine
   generalization from this split. Reserve that question for a separately
   justified cross-machine protocol or MIMII DG.
6. Parent/session lineage is unknown in the current DUE manifest. Keep that
   limitation visible. Exact recording and byte-identity checks do not prove
   session independence; claims must be limited to the frozen benchmark and
   recording-level assignment.
7. Use DEMAND only as an external additive-noise source. Select archive groups
   explicitly by SHA-256; keep training and derived-evaluation archive groups
   disjoint. Preserve every original DUE file and all provenance. Do not
   redistribute DEMAND audio.
8. Compare unaugmented-DUE training against DEMAND-augmented-DUE training with
   the same architecture, feature extraction, split, optimizer schedule, and
   paired seeds. Do not call the control “noise-free.”
9. Synthetic noise remains useful for software tests only. It cannot support
   a real-environment robustness claim.

## Consequences and rejected alternatives

- DCASE 2020 code and tests remain intact as a secondary path; no archive
  acquisition or experiment is scheduled for it now.
- The old DUE split is not “wrong” because DCASE 2020 was later considered.
  It is the more directly aligned dataset for the registered domain-shift
  question.
- Unknown session lineage limits interpretation but does not justify inventing
  IDs or silently replacing the frozen protocol. If later evidence shows
  cross-role parent-session overlap, stop and assess validity before any claim.
- The next work is to implement and validate a DUE-specific DEMAND adapter,
  then conduct source-only development experiments. Hardware, dashboard,
  large architectures, and further datasets remain deferred.

## Official references checked

- MIMII DUE official record, including its source/target definition and
  licence: <https://zenodo.org/records/4740355>
- Official DCASE 2021 Task 2 description, including the comparison with the
  2020 same-condition setup: <https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds>
- DCASE 2020 Task 2 development data (secondary reference):
  <https://zenodo.org/records/3678171>
- DEMAND official record: <https://zenodo.org/records/1227121>
