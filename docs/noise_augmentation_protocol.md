# Day 25 deterministic additive-noise software protocol

## Question

Can one waveform augmentation primitive achieve requested RMS signal-to-noise
ratios reproducibly and prevent clipping before any real noise source, model
training or benchmark comparison is authorized?

## Why this gate exists

Noise augmentation is a research intervention, not merely a data-loader
option. If the achieved SNR is wrong, clipping changes the signal, or noise
files enter from a protected evaluation environment, the later clean-versus-
augmented comparison cannot support H1. Day 25 therefore verifies the mixing
software separately from model effectiveness.

## Frozen software definition

Mixing occurs in linear waveform amplitude. The clean waveform RMS is `R_c`
and the zero-mean noise RMS is `R_n`. For requested SNR `s` dB, the added-noise
scale is:

`a = R_c / (R_n * 10^(s / 20))`.

The preliminary mixture is `clean + a * noise`. If its absolute peak exceeds
`0.99`, one shared gain is applied to the clean component, noise component and
mixture. A common gain preserves their SNR. The returned arrays are float32,
finite and equal length.

The synthetic gate uses the candidate levels `-6`, `0`, `6` and `12` dB and
also checks reproducible uniform draws on `[-6, 12)`. These are software stress
values, not a selected final H1 policy and not dataset properties.

## Provenance boundary

Future clean training inputs may come only from
`model_train_source_normal`. A future external noise recording must instead be
assigned the distinct `augmentation_noise_train_only` role; that role never
authorizes pump evaluation audio. Every real noise source must first have a
stable source ID, official or creator provenance, licence/permission, version
or recording session, file checksum, permitted use and split isolation. The
environmental source is deliberately recorded as `not_selected`; Day 25 does
not authorize real dataset augmentation.

## Evidence and acceptance

- two independently generated synthetic fixtures must be byte-identical;
- every candidate SNR must be achieved within `0.00001` dB;
- repeated mixes and random-SNR draws must be byte-identical;
- all mixtures must be finite and peak-limited;
- at least one case must exercise shared clipping prevention;
- configuration mutations that open dataset, target or final access must fail;
- the environmental-noise source remains unknown rather than guessed;
- no model, threshold or MIMII metric is calculated;
- the committed builder must later reproduce the evidence unchanged.

## Interpretation

Passing this gate proves only that a deterministic augmentation primitive is
available. Synthetic white noise is not realistic factory noise, is not a
machine anomaly and provides no evidence of noise robustness or domain
generalisation. A later, separately frozen experiment must govern a real noise
source, define clean and noisy evaluation conditions, pair seeds with B5 and
report source sensitivity as well as robustness.
