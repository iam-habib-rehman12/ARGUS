# Day 28 DEMAND waveform audit protocol

## Question

Do all 272 files in the accepted Day 27 DEMAND extraction match their frozen
archive-member identities and decode as supported PCM WAV audio, and what
sample, channel, duration, level, and exact-duplicate properties are actually
observed?

## Frozen inputs and inventory authority

The Day 27 acquisition configuration and receipt are pinned by SHA-256 in
`configs/data/demand_noise_audio_audit_v1.toml`. The accepted receipt—not a
directory glob, filename pattern, or guessed environment list—is the sole
authority for candidate rows. Its archive set, member paths, byte sizes, CRC32
values, and SHA-256 values must reconcile with the Day 26 source governance and
Day 27 accepted acquisition evidence.

The audit checks the current extraction tree for missing, extra, symlinked, or
non-regular entries. It emits exactly one candidate row per receipt-listed
file. Missing or changed expected files remain explicit rows with unknown
measurements; unlisted files are recorded separately and never added as
candidates. Every file is rechecked against its expected size, CRC32 and
SHA-256 before decoding.

## Measurements

For each identity-verified candidate, the shared reviewed Python `wave` PCM
decoder records the actual WAV/PCM format, sample rate, channel count, frame
and sample counts, duration (`frames / sample_rate`), decoded byte count,
integer peak and RMS, normalized peak/RMS fractions, digital-endpoint and
near-full-scale flags, and zero-signal flag. The configured near-full-scale
flag is only a review indicator: it does not prove physical clipping.

All interleaved channel samples are measured together. No channel is selected
or combined into a new signal. No resampling, normalization, windowing,
filtering, listening-based channel selection, or preprocessing is performed.
Unsupported and unreadable files remain in the candidate inventory with a
classified error and unknown audio measurements.

Exact duplicates are grouped only by recomputed complete-file SHA-256. This
proves equal bytes, not shared recording-session lineage, channel semantics,
or independent acoustic observations. Archive and member names are retained
as provenance labels only; they do not establish an actual environment,
microphone, recording date, or channel-selection policy.

## Scope and admission boundary

Every row is `candidate_unreviewed`; no row receives an augmentation role and
`admitted_for_augmentation` remains false. A passing decode audit does not
resolve the recorded official licence-field discrepancy, determine semantic
suitability, prove separation from evaluation sessions, or authorize training
or redistribution. Those require a later explicit admission decision and
experiment protocol. No pump split, anomaly label, threshold, model, metric,
target-adaptation set, or final-test set may be accessed by this gate.

## Reproduction and acceptance

Acceptance requires:

1. exact Day 26/27 input identities and the accepted Day 27 status;
2. complete expected-inventory coverage and explicit unexpected-path checks;
3. one deterministic row for each receipt-listed file;
4. per-file size, CRC32 and SHA-256 verification before decode;
5. tests for valid PCM, unsupported/corrupt input, missing/changed/extra files,
   duplicate grouping, path traversal, scope mutations and deterministic CSV;
6. no channel selection, augmentation, model, metrics or protected-role access;
7. an unchanged replay from the committed builder before the gate is called
   accepted.

The resulting CSV is a technical candidate audit manifest, not an admitted
training-data manifest. Unknown facts stay unknown.
