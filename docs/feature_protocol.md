# Day 9 deterministic audio feature protocol

## Purpose

This protocol converts each approved Day 8 waveform window into a fixed,
inspectable numerical representation. It is a preprocessing artifact, not an
anomaly score and not evidence that anomalies can be detected.

The authoritative configuration is
`configs/preprocessing/mimii_due_pump_features_v1.toml`. Any change to its
numerical conventions requires a new feature configuration ID and a controlled
development-only comparison.

## Input and lineage boundary

Version 1 accepts only the 30 rows in the frozen Day 8 window smoke manifest.
Before extraction, the builder:

1. verifies the Day 8 manifest path, row count and SHA-256;
2. restores integer sample fields lost at the CSV boundary;
3. revalidates every window through the Day 7 derivative guard;
4. re-verifies and decodes each parent recording from governed raw bytes; and
5. materializes the exact recorded start and end samples.

Each feature row names exactly one parent window and one parent recording. It
inherits the file hash, lineage, split role, access class, section, domain,
condition, window index and sample bounds. A missing parent, changed inherited
field, repeated feature ID, or two feature rows for the same parent window
fails the build.

## Numerical runtime

- CPython requirement: `>=3.12,<3.13`.
- NumPy: exactly `2.3.5`.
- Calculation dtype: float64.
- Committed scalar precision: nine decimal places.
- Random operations: none.

Pinning NumPy controls the FFT implementation boundary used for this evidence.
The CSV and metadata must regenerate byte-identically on the approved runtime.

## STFT convention

For each 32,000-sample, 16 kHz window:

- analysis length: 400 samples (25 ms);
- hop: 160 samples (10 ms);
- FFT length: 1,024;
- window: periodic Hann, defined as
  `0.5 - 0.5 cos(2 pi n / 400)`;
- centering: disabled;
- padding: disabled;
- spectrum: one-sided squared magnitude divided by Hann-window energy.

This produces 198 frames and 513 non-negative frequency bins. The last 80
samples do not form a complete analysis frame and are not padded.

## Log-mel convention

The representation uses 64 peak-one triangular filters between 0 and 8,000 Hz
on the HTK mel scale. Filters are not area-normalized. Mel power is converted
to absolute decibels with `10 log10(max(power, 1e-10))`, relative to power 1.0.
No per-window reference maximum and no `top_db` clipping is used. Silence is
therefore finite at -100 dB in every mel band.

Absolute dB preserves level information for the later energy baseline. It
also means recording gain can affect features; robustness to gain is a later
controlled question, not silently normalized here.

## MFCC and transparent summaries

Thirteen MFCCs, including coefficient zero, are calculated from each log-mel
frame with an explicit orthonormal type-II DCT. Delta features are not used.

The following frame-level measures are also calculated:

- RMS on the unwindowed 400-sample frame;
- zero-crossing rate using adjacent sample sign changes;
- power-weighted spectral centroid;
- power-weighted spectral bandwidth;
- 85% spectral roll-off; and
- spectral flatness with a fixed `1e-12` numerical floor.

Every window is summarized by population mean and population standard
deviation (`ddof=0`): 64 × 2 log-mel values, 13 × 2 MFCC values, and 6 × 2
transparent values. The resulting vector has exactly 166 finite numbers.
No statistic is fitted across recordings or across the dataset.

## Scope and storage

Day 9 commits the small 30-row feature smoke CSV and its provenance metadata.
It does not cache frame-level log-mel matrices or waveforms. It performs no
dataset normalization, augmentation, threshold fitting, anomaly scoring,
model training, plotting, target adaptation, or final-test access.

The feature smoke CSV is suitable for verifying schema, lineage and numerical
stability. It is not the later full training matrix and cannot support a
performance claim.

## Acceptance

The gate passes only when:

- known silence and 1 kHz fixtures behave as expected;
- the mel filters and complete DCT basis pass structural/numerical checks;
- a two-tone fixture has a frozen serialized fingerprint;
- unsafe configuration changes fail;
- malformed or contaminated lineage fails;
- all 30 real feature rows join exactly to the 30 Day 8 windows;
- all 4,980 scalar values are finite;
- two complete generations have identical CSV and metadata hashes; and
- repository governance and the full test suite pass.
