# Noise-source registry

## Current source status

DEMAND version 1.0 has passed archive-level acquisition, safe extraction and
the Day 28 byte-identity/waveform audit. The manifest remains a technical
candidate inventory: no individual file or archive group has yet been
assigned to a concrete experiment role. The project owner has authorized
controlled private use for the DUE augmentation study and assumes
responsibility for compliance. This is not a legal finding, does not resolve
the recorded metadata discrepancy, and does not permit repository
redistribution.

The only noise used in Day 30 is generated standard-normal white noise for
software-pipeline validation. It is not environmental audio, is not admitted
to a reported experiment, and is not evidence of real-world robustness.

## Project-owner authorization update — 2026-10-03

The project owner has explicitly assumed responsibility for DEMAND licensing
and compliance and authorized mixing DEMAND recordings with MIMII pump audio.
The active dataset is MIMII DUE pump under ADR-008. This supersedes the prior
use-stop for controlled project experiments, but not the prohibition on
redistribution and not the requirement to retain explicit authorization and
archive-SHA provenance. The Day 28/29 audit receipts remain historical and
unchanged. The DCASE 2020 implementation is a secondary code path.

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
| Experimental role | `10 pinned training archive groups and 7 held-out evaluation archive groups; no real noise audio has yet entered training or evaluation` |
| Day 29 admission review (historical status) | `withheld_pending_manual_review`; 272 rows remained unassigned at that gate; see `docs/day29_review.md` |
| Permitted project role | `augmentation_noise_train_only` or `augmentation_noise_eval_only` after explicit archive-level selection in a frozen DUE experiment config |
| Real training augmentation authorized | `yes, by project-owner instruction; not independently legally verified` |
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

Day 29 records the earlier pending gates and remains historically accurate at
that time. Project-owner authorization now permits controlled private use,
while semantic interpretation, channel/session identity, and physical
clipping remain unknown. The active study pins archive groups by SHA-256 in
`configs/data/demand_archive_roles_v1.toml`; the roles are disjoint, and the
seven evaluation groups remain unopened until the final batch is frozen.
Report them as held-out archive groups rather than verified unseen
environments. Passing a technical audit is not permission to redistribute
the audio.

Unknown fields remain unknown. They are never filled from filenames or
assumptions.
