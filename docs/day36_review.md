# Day 36 review — DUE/DEMAND feature bridge into B5

- Date: 2026-10-04 (Asia/Karachi)
- Question: can a source-normal DUE training waveform, after deterministic
  DEMAND mixing, enter the existing frozen B5 trainer as the same fixed
  log-mel windows without changing the clean B5 control?
- Outcome: feature-level integration and generated-fixture verification pass;
  full experiment orchestration remains pending.

## What changed

- Added an optional epoch-feature callback to the streaming B5 trainer. When
  absent, the prior cache-based training path is unchanged. When present, the
  callback output must exactly match the expected training-window/time/mel
  shape and contain only finite values. B5 applies its existing
  training-normalizer and model schedule.
- Added `DueDemandEpochLogMelProvider`. It accepts only the configured
  DEMAND-augmented training dataset and B5 window-lineage rows. It verifies
  that every row is source-normal model-training data, parents match the
  adapter's training records, each parent has a complete fixed window set,
  and the waveform and feature sample rates agree. For each epoch it obtains
  one deterministic augmented full-parent waveform, slices the frozen
  windows, extracts log-mel features with the existing Day 21 implementation,
  and retains parent-level augmentation provenance in memory.
- The existing normalizer remains the one fitted from unaugmented source
  training features. Validation, model selection, threshold calibration,
  target adaptation and final evaluation were not added to the feature
  provider.

## Verification

- Focused B5/provider suite: 9 tests passed.
- Full suite, including the synthetic augmented-B5 smoke: 285 tests passed in
  71.170 seconds.
- Repository policy: PASS; 355 tracked/untracked candidate paths checked.
- `git diff --check`: passed. Git emitted only working-copy CRLF-to-LF
  warnings for existing edited text files.
- These are software tests using generated fixtures. No DUE pump waveform,
  DEMAND recording, actual training cache, benchmark metric, or final/test
  role was read for this Day 36 implementation.

## Limitations and next gate

This is not yet the real-data experiment. The provider receives its verified
training dataset and ordered window rows from its caller; the repository
still needs a read-only join over the accepted DUE manifest, immutable split,
waveform audit, Day 8 windows, and Day 21 cache. It also needs a paired
clean/augmented run driver that proves both arms use identical parent IDs,
clean-fitted normalizer, B5 configuration, validation, and seed. Run a
protected-role preflight before enabling any real-data operation. Keep
`run_enabled` and every real/final-data access flag in
`configs/experiments/due_demand_b5_augmentation_v1.toml` false until that gate
passes.

No result or robustness claim is produced. The original split remains
unchanged, and unknown parent/session lineage remains a limitation.
