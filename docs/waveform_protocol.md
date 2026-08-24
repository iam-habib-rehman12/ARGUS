# Day 8 deterministic waveform and window protocol

## Purpose

This protocol converts approved recording bytes into deterministic waveform
samples and window identities without changing data roles. It is the boundary
between the governed dataset and later feature extraction.

The authoritative configuration is
`configs/preprocessing/mimii_due_pump_waveform_v1.toml`.

## Approved input

The primary pipeline may load only a file ID authorized for the requested Day
7 operation. Before decoding, the loader verifies:

1. the relative path stays within the governed raw root;
2. the path is a regular non-symlink file;
3. file ID, path and SHA-256 agree across split and decoded-audio audit;
4. observed byte size still matches the audit; and
5. a newly calculated SHA-256 still matches the frozen recording identity.

The Day 8 real smoke operation is `development_cache_write` under
`source_only_domain_generalisation`. Its six parents all have the
`model_train_source_normal` role. Final, target, selection, calibration and
normal-validation roles are not eligible for this smoke artifact.

## Decoder and channel policy

Version 1 accepts uncompressed RIFF WAV with:

- one channel;
- signed 16-bit little-endian PCM;
- exactly 16,000 frames per second; and
- header/frame counts consistent with the frozen audit.

Stereo or other channel counts fail explicitly. They are not silently mixed.
Unexpected sample rates fail explicitly. Day 5 observed every current file at
16 kHz, so no real resampling is required. A future dataset with another rate
requires a reviewed resampling method and new preprocessing version.

Signed integer samples are divided by 32,768 and stored in a Python float32
array. The supported normalized interval is `[-1.0, 1.0)`. Every output sample
must be finite.

## Amplitude policy

The loader records peak and RMS fractions relative to 32,768. It reports:

- digital endpoint candidates;
- samples at or above the Day 5 near-full-scale threshold of 0.999; and
- silent candidates.

These indicators do not prove physical clipping or sensor failure. Version 1
does not silently discard or normalize a recording based on them.

## Window policy

The version-1 candidate uses:

- 32,000 samples (2 seconds) per window;
- a 32,000-sample hop;
- zero overlap;
- no padding; and
- explicit dropping of an incomplete tail.

Each audited 160,000-frame recording therefore creates five complete windows.
Window IDs are SHA-256-derived from preprocessing ID, parent file ID, index and
sample bounds. Every row stores parent ID/hash/lineage, inherited role and
access class, section/domain/condition, exact sample bounds and window policy.

Two seconds is a versioned candidate, not a claim that it is universally
optimal. Later changes require a new preprocessing ID and controlled source
development comparison. Final-test results can never select the duration.

## Caching and scope

Day 8 writes only a small metadata CSV and JSON evidence file. It does not
commit decoded waveform samples. A later optional cache must be content
addressed, ignored by Git, and validated against parent/config hashes.

Day 8 performs no log-mel extraction, learned or dataset-level normalization,
augmentation, thresholding, anomaly scoring, model training, or final-test
access.

## Acceptance

The gate passes only if synthetic contaminated fixtures fail, the real smoke
selection contains exactly two source-normal training recordings per section,
all files reverify and decode, all 30 window rows pass the Day 7 guard, two
complete generations have identical hashes, and the full repository suite
passes.
