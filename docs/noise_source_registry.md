# Noise-source registry

## Current source status

DEMAND version 1.0 has passed archive-level acquisition, safe extraction and
the Day 28 byte-identity/waveform audit. The resulting manifest is a technical
candidate inventory only: no file has an experimental role or is admitted to
an experiment. DEMAND is frozen as a pending option while its licensing and
source-use questions are unresolved; it is not a dependency of the synthetic
augmentation pipeline or other project work.

The only noise used in Day 30 is generated standard-normal white noise for
software-pipeline validation. It is not environmental audio, is not admitted
to a reported experiment, and is not evidence of real-world robustness.

| Field | Current value |
|---|---|
| Environmental-noise source | DEMAND: a collection of multi-channel recordings of acoustic noise in diverse environments |
| Official record | `https://zenodo.org/records/1227121` |
| DOI/version/date | `10.5281/zenodo.1227121`; `1.0`; `2013-06-09` |
| Creators | Thiemann, Joachim; Ito, Nobutaka; Vincent, Emmanuel |
| Selection rule | all current official API keys matching `_16k.zip` |
| Reviewed inventory | 17 archives; 1,767,129,401 compressed bytes |
| Published checksums | exact per-archive MD5 values in `configs/data/demand_noise_source_v1.toml` |
| Local archive/extraction identity | 17 published MD5 values and 17 local archive SHA-256 values verified; aggregate extracted-tree SHA-256 `0d1413ecd7da94aeee8c70a7bc9c2689a66fe23317d20342814e5481dfa6af5b` |
| Actual audio properties | Day 28 measured all 272 files as PCM S16LE, 16,000 Hz, one channel per WAV, 4,800,064 frames and 300.004 seconds per file; exact full-file duplicate groups: 0 |
| Day 28 audit | 272/272 size, CRC32 and SHA-256 identities matched the accepted Day 27 receipt; 272/272 decoded; no missing, unlisted, symlinked or special files |
| Level review flags | 4 files hit a digital endpoint; 9 are near-full-scale candidates; neither flag establishes physical clipping; 0 files were silent |
| Candidate manifest | `data/manifests/demand_noise_audio_audit_v1.csv` and its metadata receipt; accepted identity/readability audit after committed-builder replay; no audio admitted |
| Experimental role | `unassigned — no file is admitted for augmentation` |
| Day 29 admission review | `withheld_pending_manual_review`; 272 rows remain unassigned; see `docs/day29_review.md` |
| Possible future role | `augmentation_noise_train_only`, only after a separate admission and experiment gate |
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

Day 28 measured the audio container and signal properties without interpreting
archive/member labels as actual recording environments or selecting among the
`chNN`-named files. Per-file session lineage, microphone identity, semantic
suitability, evaluation-session overlap and physical clipping remain unknown.
The recorded licence discrepancy and no-redistribution rule are unchanged.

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

Day 29 adds explicit human gates for resolving the official licence conflict,
authorizing source use, reviewing semantic suitability, and bounding session
lineage/evaluation overlap. Passing the technical admission review is not
itself permission to use or redistribute the audio.

Unknown fields remain unknown. They are never filled from filenames or
assumptions.
