# Primary experiment plan: MIMII DUE pump with DEMAND augmentation

- Status: prospective; no real-data augmentation comparison has run
- Dataset: current, checksum-verified MIMII DUE pump development archive
- Governing decision: `docs/decisions/ADR-008-mimii-due-primary.md`

## Research question

Does training-only, SNR-controlled addition of external DEMAND noise improve a
normal-only detector's ranking on the frozen MIMII DUE source-to-target task,
without degrading performance on the original DUE recordings?

The control is **unaugmented DUE training** and the treatment is
**DEMAND-augmented DUE training**. “Unaugmented” does not mean acoustically
noise-free: DUE recordings already contain machine and environmental sound.
The mixing SNR is the ratio of the DUE waveform to the added DEMAND waveform,
not an estimate of the true machine/background SNR.

## What is already established

- The official MIMII DUE pump development archive, file manifest, decoded
  audit, and `mimii_due_pump_primary_v1` split already exist locally.
- The frozen split assigns 2,700 source-normal recordings to model fitting,
  300 source-normal recordings to validation, 120 to model selection, 120 to
  threshold calibration, 360 to final source test, 9 target-normal recordings
  to a reserved adaptation role, and 600 to final target test.
- The existing split is recording-level and source/target-stratified. DUE
  section labels are useful reporting strata but are not verified physical
  machine IDs. Parent recording/session lineage remains unknown.
- B1 OCSVM, B2 Mahalanobis, B3 autoencoder, and B5 compact CNN have
  source-development evidence. Their current development comparisons do not
  show a stable winner; B5 is not yet demonstrated to be superior.
- Day 30/31 verified synthetic mixing/software wiring only. The Day 35
  per-machine DCASE 2020 loader uses generated test fixtures; it is not a DUE
  experiment.
- Day 36 tested an epoch-wise DUE+DEMAND-to-log-mel feature provider and an
  optional input hook in the existing B5 streaming trainer. Only generated
  WAV fixtures were used; no local pump or DEMAND audio was read.
- DEMAND has a byte/readability audit and project-owner use authorization.
  This is not a legal finding or permission to redistribute files. File-level
  semantic suitability and session metadata remain unknown.

## Ordered work plan

### Gate A — make the DUE path explicit

1. Re-run the current repository, manifest, waveform-audit, split, and leakage
   checks. Record hashes and confirm the committed source tree is the same
   DUE dataset; do not acquire DCASE 2020 data.
2. Confirm no protected final role has been used. Keep the existing split CSV,
   manifest, and receipts unchanged.
3. Do not infer pump IDs, source/target semantics, or parent sessions from
   filenames. Any missing lineage remains `unknown`.

**Pass condition:** original DUE identities and role counts reconcile; exact
recording/byte duplicates and current operation-role checks pass; parent
lineage uncertainty is plainly reported.

### Gate B — freeze a minimal real-noise input protocol

1. Build a DUE-specific adapter around the existing verified DUE waveform
   reader and the reusable SNR mixing primitive. Do not retrofit the DCASE
   2020 filename parser or alter the synthetic Day 30 gate.
2. Load only files present in the accepted DEMAND audit manifest. Recheck file
   size and SHA-256 before use. Reject unreadable, silent, endpoint-hit,
   duplicate, or unlisted candidates; preserve near-full-scale flags as
   warnings, and use the existing shared-gain clipping protection.
3. Use `configs/data/demand_archive_roles_v1.toml`: it hash-pins a deterministic
   partition of the 17 audited archive groups into 10 training groups and 7
   evaluation groups. Assignment is by `SHA-256(seed + NUL + archive SHA)`,
   never by channel file. The seven evaluation groups are reserved for the
   frozen final noisy evaluation and may not be used for SNR/model/threshold
   selection. These archive IDs are not verified environment labels.
4. Freeze the first treatment as augmentation probability `0.5`, with SNR
   sampled uniformly from `{0, 6, 12} dB` for augmented parent recordings.
   This spans added-noise RMS equal to, one-half, and one-quarter of the
   original DUE waveform RMS. It avoids making the added component louder
   than the already-noisy DUE waveform. These values are a prospective
   engineering stress schedule, not claimed to be natural factory SNRs and
   not chosen from final results. Use the same three levels as separate
   derived evaluation conditions. Do not tune them on the seven held-out
   evaluation archives.
5. Save provenance for every generated view: parent DUE file ID/hash, frozen
   role, window bounds, DEMAND file and archive hashes, segment bounds, seed,
   requested/achieved mix SNR, augmentation draw, and output identity.

**Pass condition:** deterministic repeat builds; achieved SNR within a tested
tolerance; no parent or noise-archive role crossing; no input file mutation;
unaugmented deterministic validation; primary test unread.

### Gate C — source-only development comparison

Use the compact B5 CNN as the first augmentation carrier because it is the
existing compact trainable model and the project already has its log-mel and
training pipeline. This is a test candidate, not an assertion that CNN is the
best model.

| Control | Treatment |
|---|---|
| Same frozen B5 architecture and log-mel recipe | Same |
| `model_train_source_normal` only | Same parent recordings/role, with DEMAND added after split assignment |
| Same optimizer, epochs, batch policy, and paired seeds | Same |
| Clean deterministic source validation | Same |
| No target-domain input | No target-domain input |
| No augmentation | Configured DEMAND augmentation; only changed factor |

Use three predeclared paired training seeds (`22082026`, `22082027`,
`22082028`) for the first comparison; the first reproduces Day 23's seed.
Keep the Day 23 B5 architecture, log-mel configuration, optimizer, batch size,
fixed 12 epochs, scoring method and training-normalizer method unchanged. Fit
the log-mel normalizer on the original unaugmented source-normal training set
once and reuse it for both arms, isolating waveform augmentation as the only
treatment change. There is no SNR/probability search in this first
comparison. Do not use the target set or the held-out DEMAND evaluation
archives to select SNR, probability, architecture, seed, score, or threshold.

### Gate D — held-out noisy final conditions

The held-out evaluation archive groups are not a development set. Use them
only after the complete evaluation batch is frozen, to form separately named
derived copies of final source/target recordings at 0, 6 and 12 dB. Preserve
the original DUE waveform and its metrics separately. These are controlled
additive mixtures of DUE plus DEMAND, not “real factory test audio.” Report
results by the seven held-out archive identities where feasible; if
archive/environment semantics are unknown, describe them only as archive
groups, not independently verified unseen environments.

### Gate E — freeze once, then evaluate final roles in one batch

Before any final-role waveform, feature, score, or label is read, commit and
hash-pin a final evaluation configuration that specifies every model arm and
seed, split hash, preprocessing, score aggregation, threshold, metrics,
uncertainty method, and output schema. Then score the unchanged original
`final_source_test` and `final_target_test` recordings for all predeclared
arms in the same batch. Do not return to selection after viewing the results.

If the experiment also reports noisy final conditions, generate them as
separately named, hash-traceable derived copies after the original split and
using only the frozen evaluation DEMAND pool. Keep the primary original test
unaltered and report its clean-condition scores separately.

## Metrics and reporting

Primary: ROC-AUC, standardized pAUC at max FPR 0.1, and source-to-target
performance difference. Report each section and domain separately; macro
section summaries may supplement, not replace, those results.

Secondary: source-calibrated threshold, FPR, precision, recall, F1, confusion
counts, and score distributions. A source-calibrated threshold is applied
unchanged to target data. Never fit a target threshold in the strict DG track.
Do not report false alarms/hour from isolated clips until a continuous
monitoring and alarm-event definition exists.

Final comparisons should use paired seeds and recording-level uncertainty
where supported. The test set is not a hyperparameter-selection set. Negative
or inconclusive results are acceptable and must be retained.

## Limits on claims

- This protocol evaluates transfer from DUE source to DUE target conditions;
  it does not prove generalization to unseen physical machines.
- Unknown parent/session lineage remains a limitation. Report the split's
  proven file/recording exclusivity, not unverified session independence.
- A DEMAND mixture experiment supports a claim about the tested additive
  perturbations and selected DEMAND archive groups, not a guarantee of
  industrial or real-world noise robustness.
- No failure diagnosis, edge performance, or hardware measurement follows
  from this experiment.

## Immediate next implementation checkpoint

The source-only DUE waveform adapter, deterministic 10/7 archive-role config,
generated-fixture tests, and feature-level B5 hook now exist. Next:

1. Build a read-only loader that joins the hash-verified DUE recording
   manifest, immutable split, waveform audit, Day 8 window lineage, and Day 21
   cache. It must prove that the ordered B5 fit windows correspond exactly to
   the `model_train_source_normal` DUE parents and that the model-selection,
   threshold, validation, target-adaptation, and final roles were not opened.
2. Build one source-only experiment driver that produces paired clean and
   augmented runs from the same parent IDs, frozen clean-fitted normalizer,
   B5 settings, and seed. Record provider provenance and run configuration;
   keep clean validation deterministic and never make the test loader
   reachable from model-selection or threshold-fitting code.
3. Run a read-only dry-run/preflight that reconciles manifest/split/cache
   hashes, exact lineage counts, DEMAND archive roles, and protected-role
   access before changing `run_enabled` or any real-data access permission.

Until all three checks and their tests pass, perform no real-data training,
model comparison, or final-target access. Target final evaluation still
requires the separately frozen complete-batch authorization in Gate E.
