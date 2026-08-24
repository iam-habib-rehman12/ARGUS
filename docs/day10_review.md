# Day 10 review — visual sanity inspection

Date: 2026-08-24

Gate: human-visible waveform, spectrum and log-mel verification before metrics

Status: complete

## Question

Do the frozen Day 8–9 audio and feature conventions produce visually coherent
waveforms, spectra and log-mel representations on known synthetic audio and
typical approved source-normal training windows?

## Experiment

The generator selected one of ten smoke windows per section by closest Day 9
frame-RMS mean to the section median. It then reverified and decoded each parent,
recalculated its Day 9 features, compared all 166 serialized values with the
frozen CSV, and rendered fixed-axis diagnostic PNGs. The same renderer processed
a known two-second 1 kHz sine.

All four images were opened at their original 1,600 × 1,200 resolution and
reviewed panel by panel. The complete build was repeated with identical image
and metadata hashes.

## Selected real evidence

| Section | Candidate / selected frame-RMS mean | Window index | Whole-window RMS | Dominant mean-spectrum frequency |
|---|---:|---:|---:|---:|
| 00 | 0.014639 / 0.014772 | 2 | 0.014756 | 62.5 Hz |
| 01 | 0.020211 / 0.020118 | 4 | 0.020309 | 906.25 Hz |
| 02 | 0.015215 / 0.015012 | 0 | 0.015114 | 78.125 Hz |

All selected rows are source-domain, normal-condition,
`model_train_source_normal` windows. They use three unique parent recordings.

## Human visual findings

- The synthetic inset shows the expected periodic sine; the mean spectrum peaks
  at exactly 1 kHz and the log-mel display contains a stationary narrow band at
  the corresponding frequency. Its measured RMS is 0.353553 and centroid is
  approximately 1 kHz.
- All three real waveforms remain centered near zero with substantial full-scale
  headroom. Observed peak magnitudes are 0.0607, 0.1000 and 0.0676. No visible
  digital clipping, constant-valued segment or abrupt window discontinuity is
  present in these selected windows.
- Time increases left-to-right and mel frequency increases bottom-to-top. The
  mean-spectrum peaks and persistent log-mel bands agree qualitatively.
- Sections 00 and 02 show stronger low-frequency energy and broadly decreasing
  spectra. Section 01 has a stronger component near 906 Hz and a visible stable
  band near that region. This is a section-level observation, not a fault or
  anomaly claim.
- None of the 38,016 inspected real log-mel cells or 12,672 synthetic cells
  falls outside the fixed `[-100, 30]` dB display range. No plot is blank,
  frequency-mirrored or color-saturated.

The first render exposed a presentation defect: the default font displayed the
Unicode dash as a missing-glyph box, and a full-duration 1 kHz waveform appeared
as a dense amplitude envelope. Titles now use portable ASCII and every waveform
includes a first-20-ms inset. The synthetic fixture and image fingerprint test
were updated only after this correction.

## Reproducibility evidence

| Artifact | SHA-256 |
|---|---|
| Section 00 PNG | `2c853fd6de0ebdd0bd5cc73d335a0ccfce56149ba6bda9fa0b3bc289470555b0` |
| Section 01 PNG | `d17ea7f9df6625535616f2de345d6c10e7a5521d73ddb4d29a0e28effdadcf09` |
| Section 02 PNG | `4f03a42869b9c871587072a6693d3b0ad2620226591ec00243a355b90b356a1d` |
| Synthetic 1 kHz PNG | `607c188fa68f4052c4460311983ccffa8a7ba6989893c73032200e530f0d98af` |
| Generation metadata | `1d2996c6fe725bf6f887519ae9cb0f19ebbeb17d30db8eed19379af133088599` |

The PNGs remain ignored local diagnostic outputs. Their paths, hashes, sizes,
selection identities and metrics are recorded in
`data/manifests/mimii_due_pump_visual_smoke_v1.meta.json`.

## Conclusion

The inspected pipeline is visually coherent at smoke scale, so evaluation-code
development may begin. This conclusion does not validate every recording, prove
feature optimality, detect anomalies or establish performance.

No dataset normalization, augmentation, score, threshold, model, target
adaptation or final-test access occurred.

## Next gate

Day 11 implements reusable evaluation metrics and threshold separation using
synthetic labels/scores first. It must report source and target metrics
separately and must not fit a threshold on final-test scores.
