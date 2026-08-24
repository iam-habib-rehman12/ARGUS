# Day 10 visual sanity-inspection protocol

## Purpose

Visual inspection is a diagnostic gate between numerical preprocessing and
evaluation/model development. It can reveal wrong axes, discontinuities,
clipping, spectral mirroring, inverted frequency order, unstable transforms or
unexpected time patterns that scalar tests may miss. It cannot establish
anomaly-detection performance.

The authoritative configuration is
`configs/preprocessing/mimii_due_pump_visual_v1.toml`.

## Eligible data

Day 10 may inspect only the 30 Day 9 feature-smoke windows. Those windows all
inherit `model_train_source_normal`, `source`, and `normal`. The generator
verifies the Day 9 CSV, metadata, feature configuration and feature module
hashes, restores the Day 8 window lineage, re-verifies the selected raw parents
and re-runs the Day 7 derivative authorization.

No target-adaptation, validation, calibration, model-selection, final-source or
final-target recording is eligible.

## Representative selection

One real window is selected per section. Within each section, the generator:

1. calculates the median of the ten Day 9 `rms_mean` values;
2. selects the row whose `rms_mean` is closest to that median; and
3. resolves an exact tie by ascending parent-window ID.

`rms_mean` is the Day 9 mean of frame-level RMS, not whole-window RMS. This
rule deliberately chooses a typical-energy smoke window rather than a
visually dramatic example. It is a visualization rule only and is not used to
select a model, threshold or reported result.

## Synthetic reference

A deterministic two-second, 16 kHz, amplitude-0.5, 1 kHz sine is rendered
through the same feature and plotting path. Its expected behavior is known:

- peak amplitude 0.5;
- RMS approximately 0.353553;
- mean-spectrum peak at 1 kHz;
- centroid approximately 1 kHz; and
- a stationary narrow log-mel band near 1 kHz.

The reference helps distinguish a plotting/feature mistake from complex real
machine audio.

## Fixed plot convention

Every 1,600 × 1,200 PNG contains:

- a two-second waveform on the fixed `[-1, 1]` amplitude scale;
- a first-20-ms inset with a labelled local amplitude scale;
- mean power spectrum from 0 to 8 kHz on `[-100, 30]` dB re 1;
- log-mel time-frequency display on `[-100, 30]` dB re 1;
- nearest-neighbour heatmap rendering; and
- the same fixed viridis-style color mapping.

Fixed axes permit honest cross-section comparison. The local waveform inset
shows shape without hiding the large full-scale headroom. Fractions outside the
fixed log-mel color range are recorded rather than silently ignored.

## Output and redistribution boundary

Diagnostic PNGs are generated under
`outputs/figures/day10/mimii_due_pump_visual_v1/`, which is ignored by Git.
The repository commits only portable metadata containing selection provenance,
image paths, dimensions, sizes and SHA-256 values. Benchmark-derived waveform
plots are therefore reproducible locally but not redistributed by default.

Pillow 12.3.0 is pinned for deterministic PNG rendering. The plot code does not
fit normalization, cache waveforms/matrices, augment audio, calculate anomaly
scores, fit a threshold or train a model.

## Human acceptance checklist

For every plot, the reviewer records whether:

- the waveform is centered plausibly and remains inside `[-1, 1]`;
- the first-20-ms inset is legible;
- time and frequency axes increase in the correct direction;
- the mean spectrum and log-mel display agree qualitatively;
- no unexplained blank, discontinuous, mirrored or saturated region exists;
- the fixed color range clips any values; and
- any difference is described as an observation, not an anomaly/fault claim.

The generator cannot certify its own visual correctness. Findings belong in
`docs/day10_review.md` after a human-visible render.
