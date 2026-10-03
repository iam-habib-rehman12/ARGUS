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

## Day 30 synthetic pipeline implementation

The DEMAND candidate is frozen and is not an input or dependency of the
research pipeline while its license/source-use questions are unresolved.
Day 30 adds a synthetic-only implementation of deterministic per-example
seeded augmentation. It reads hashes of the frozen split and leakage receipts,
but opens no dataset audio, external noise or model cache. Its generated
white-noise samples validate software only and must never be described as
realistic industrial noise or evidence of robust performance.

The Day 30 configuration records source ID/type/seed, augmentation probability,
candidate SNRs, segment-selection policy, epoch/view seed keys, and separate
train-only and evaluation-only noise sources. Every derived provenance row
retains its parent recording ID/hash/lineage, inherited split role, noise
source ID/hash/role, requested and achieved SNR, seed and segment bounds.
Training augmentation rejects every role other than
`model_train_source_normal`; validation is represented by exact clean
pass-through rows. Derived evaluation conditions get their own condition and
artifact IDs and cannot mutate the clean input. Final-test derivation remains
disabled in the Day 30 configuration.

The later controlled dataset experiment must compare clean and augmented
training with the same B5 architecture, features, frozen split, training seed,
optimizer/schedule and evaluator. Only training augmentation changes. The
augmentation parameters in the Day 30 smoke config are software fixtures, not
selected research hyperparameters. DEMAND may later be considered as an
optional source after separate authorization; until then the synthetic source
is not a substitute for a cleared external noise dataset.

For model results, retain ROC-AUC and standardized pAUC as primary ranking
metrics, with threshold metrics reported separately. DCASE Task 2 materials
specify AUC and pAUC for this anomalous-sound evaluation ([official DCASE 2022
task description](https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)).
False alarms per hour require a defensible normal exposure timeline and a
frozen alarm-event/cooldown rule. Current independent benchmark clips do not
define event timing, so Day 30 reports this metric as not calculated rather
than treating each positive clip/window as an alarm event.
