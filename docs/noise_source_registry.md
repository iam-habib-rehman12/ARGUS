# Noise-source registry

## Current approved sources

None.

| Field | Current value |
|---|---|
| Environmental-noise source | `unknown — not selected` |
| Official/creator source | `unknown` |
| Licence or recording permission | `unknown` |
| Version/archive/session | `unknown` |
| Published/local checksum | `unknown` |
| Permitted experimental roles | `none`; future admitted files require `augmentation_noise_train_only` |
| Real training augmentation authorized | `no` |

The Day 25 standard-normal fixture is generated inside the software gate. It
is a deterministic test signal, not a governed environmental-noise corpus and
must not be described as realistic factory noise.

## Admission requirements for a future source

Before a real noise recording can enter an experiment, record:

1. source/creator and stable URL or local recording authority;
2. licence or explicit permission and redistribution constraints;
3. archive/version or local session identity;
4. per-file or archive checksum and acquisition date;
5. sample rate, channel, duration and readability audit;
6. whether any file or recording session overlaps evaluation collection;
7. allowed roles and a prohibition on protected final-environment leakage;
8. a frozen mixing/SNR policy and experiment ID.

Unknown fields remain unknown. They are never filled from filenames or
assumptions.
