# Noise-source registry

## Current source status

DEMAND version 1.0 is selected for a future governed acquisition. Selection
does not admit any audio to an experiment: no archive has been downloaded,
decoded or audited, and no noise file currently has an experimental role.

| Field | Current value |
|---|---|
| Environmental-noise source | DEMAND: a collection of multi-channel recordings of acoustic noise in diverse environments |
| Official record | `https://zenodo.org/records/1227121` |
| DOI/version/date | `10.5281/zenodo.1227121`; `1.0`; `2013-06-09` |
| Creators | Thiemann, Joachim; Ito, Nobutaka; Vincent, Emmanuel |
| Selection rule | all current official API keys matching `_16k.zip` |
| Reviewed inventory | 17 archives; 1,767,129,401 compressed bytes |
| Published checksums | exact per-archive MD5 values in `configs/data/demand_noise_source_v1.toml` |
| Local checksums/audio properties | `unknown — not acquired or audited` |
| Future role after audit | `augmentation_noise_train_only` |
| Real training augmentation authorized | `no` |
| Repository redistribution authorized | `no` |

Two official-source discrepancies remain unresolved. The record prose says 15
recordings while the current API exposes 17 matching 16 kHz archive objects.
The prose states CC BY-SA 3.0 while the API metadata licence ID is `cc-by-4.0`.
Argus retains both fields, uses CC BY-SA 3.0 as its conservative project
compliance basis, and makes no legal-resolution claim.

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
