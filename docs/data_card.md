# MIMII DUE pump data card — project-local record

## Status

Day 4 per-file manifesting, Day 5 decoded-audio auditing, Day 6 recording-role
assignment, Day 7 leakage guards, a Day 8 six-recording waveform smoke
validation, Day 9 feature smoke extraction, Day 10 visual sanity inspection,
Day 11 synthetic metric validation, a Day 12 development-only OCSVM run, and
Day 15 transparent statistical sanity baselines are complete, and the Day 16
shrinkage Mahalanobis implementation has a pre-commit development run. Published
statements, filename/path observations, local decoder measurements, and
project protocol decisions must remain distinguishable.

The Day 2 storage, immutability, lineage, redistribution, and incident rules
are frozen in `docs/data_governance.md`. Day 4 observations are limited to
portable paths, byte sizes/hashes, and officially supported filename fields.

## Intended use

- Normal-only acoustic anomaly-detection research
- Measurement of source-to-target domain shift
- Controlled noise-robustness experiments
- Later evaluation of compact models and model compression

## Out-of-scope use

- Fault diagnosis unless fault-category labels are verified
- Remaining useful life estimation
- Safety-critical autonomous shutdown decisions
- Claims about all pump types or all factories

## Official provenance

See `docs/source_registry.md` and `THIRD_PARTY_DATA.md`.

## Locally measured inventory

| Property | Value | Evidence |
|---|---|---|
| Archive size | `1,077,021,452` bytes | Day 3 acquisition receipt |
| Archive MD5 | `8c7090f0974336404070315a1e1445f4` | Published value and independent local recheck |
| Archive SHA-256 | `2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177` | Day 3 acquisition receipt |
| Archive-level extracted files | `4,209` | Day 3 acquisition receipt |
| Recording-manifest row count | `4,209` | Day 4 manifest |
| Manifest SHA-256 | `999a2072415fe29d4e8b5f92d863f40edee93148bce2595fd5fbe74b93fb2d39` | Two deterministic Day 4 builds |
| Represented raw bytes | `1,347,065,196` | Day 4 manifest reconciled to Day 3 receipt |
| Sections from official filename fields | `00`, `01`, `02` | Day 4 manifest |
| Domains from official filename fields | `source`, `target` | Day 4 manifest |
| Filename-label distribution | 3,609 normal; 600 anomaly | Day 4 manifest; not audio diagnosis |
| Sample rates | 4,209 at `16,000 Hz` | Day 5 complete decoded-audio audit |
| Durations | 4,209 at `10.000000000` seconds | Day 5 complete decoded-audio audit |
| Channels | 4,209 mono | Day 5 complete decoded-audio audit |
| Encoding | 4,209 PCM S16LE, 16-bit | Day 5 complete decoded-audio audit |
| Unreadable files | 0 observed | Day 5 complete decoded-audio audit |
| Exact byte-duplicate groups | 0 observed; not proof of session independence | Day 5 observed SHA-256 grouping |
| Candidate clipping/silence indicators | 0 digital endpoint hits; 0 near-full-scale candidates; 0 silent candidates | Day 5 reviewed indicator definitions |
| Parent-recording lineage | Unknown | Official metadata and filename audit |
| Frozen recording-role rows | 4,209 | Day 6 split metadata |
| Protected final source/target rows | 360 / 600 | Day 6 split metadata |
| Day 8 waveform smoke selection | 6 source-normal training recordings; 2 per section | Deterministic assignment-rank selection |
| Day 8 window smoke manifest | 30 non-overlapping 2-second windows; 5 per recording | Guarded window manifest and metadata |
| Day 9 feature smoke manifest | 30 lineage-preserving rows; 166 finite numeric features per window | Deterministic feature CSV and metadata |
| Day 10 diagnostic selection | 3 source-normal windows; one median-frame-RMS candidate per section | Versioned selection and ignored plot hashes |
| Day 11 metric verification | 34 synthetic rows; 10 threshold-calibration and 24 evaluation | Known-answer software verification only; no dataset measurement |
| Day 12 development feature cache | 2,940 approved source recordings; 14,700 two-second windows; 166 features | 2,700 fit, 120 model selection, 120 calibration; no protected role |
| Day 12 curated development scores | 240 recording scores | 120 model selection and 120 calibration; no target/final score |
| Day 13 clean baseline rerun | 240 recording scores reproduced at committed code `b70546b` | Clean report and score hashes pinned; no protected role |
| Day 13 calibration diagnostic | ROC-AUC 0.5506; TN 54, FP 6, FN 48, TP 12 | Threshold-fit role only; not final performance |
| Day 14 clean replay | Days 1–13 tracked evidence plus archive/cache | 23 tracked and 2 local artifacts verified; primary workspace, not independent reproduction |
| Day 14 full audio replay | 4,209 verified/readable recordings; 0 exact duplicate groups | Exact Day 5 audit hash reproduced |
| Day 15 statistical scores | 480 recording scores; 240 per pre-declared method | Frozen Day 12 cache only; no raw, target or final access |
| Day 15 energy calibration diagnostic | ROC-AUC 0.4858; TN 54, FP 6, FN 55, TP 5 | Primary sanity baseline; weak development result |
| Day 15 six-feature calibration diagnostic | ROC-AUC 0.4847; TN 54, FP 6, FN 52, TP 8 | Secondary diagnostic; model-selection advantage did not repeat |
| Day 16 Mahalanobis score rows | 240 recording scores from all 166 frozen features | Training-normal covariance fit; no feature search or protected-role access |
| Day 16 calibration diagnostic | ROC-AUC 0.5936; pAUC@0.1 0.5073; TN 54, FP 6, FN 53, TP 7 | Overall ranking improvement but weak low-FPR recall; not final performance |
| Day 17 uncertainty audit | 4 aligned methods × 240 recording scores; 5,000 paired replicates | Recording-level role/section/class-stratified development resampling; no training or protected-role access |
| Day 17 paired conclusion | 18/18 candidate-minus-OCSVM intervals include zero | No stable baseline advantage; exploratory reused-development evidence only |
| Day 18 autoencoder software gate | 512 synthetic normal training vectors; 128 synthetic normal and 128 shifted diagnostics | Generated software fixture only; no dataset, target or final measurement |
| Day 19 B3 autoencoder scores | 240 recording scores from three section models; 4,500 source-normal training windows per section | Reused source-development roles only; mixed result, no target/final or superiority claim |
| Day 20 B3 failure analysis | 240 aligned B1/B2/B3 recordings; 996 feature-residual rows; 5,000 paired bootstrap replicates | Retrospective reused-source diagnostic; exact B3 replay only, no model selection or protected data |
| Day 21 full log-mel cache | 2,940 source-development recordings; 14,700 windows; `198 x 64` float32 tensors | Representation/storage evidence only; local cache is ignored, hash-retained and contains no protected role |
| Day 22 compact CNN software gate | 72 synthetic normal training tensors plus 48 synthetic diagnostics | Software/determinism evidence only; no dataset score or protected role |
| Day 23 B5 compact CNN scores | 13,500 source-normal training windows; 240 source-development recording scores | Single fixed seed; mixed result and weak fixed-threshold recall; no target/final score |
| Day 24 B5 uncertainty/failure audit | 4 aligned methods × 240 recordings; 5,000 paired replicates; 107 B5 error records | Reused source-development evidence; no fitting, selection or protected-role access |
| Day 25 additive-noise software gate | 4 candidate SNR mixes over deterministic 32,000-sample synthetic fixtures | Software/SNR/clipping evidence only; no environmental source, dataset augmentation, model or benchmark result |
| Day 26 DEMAND metadata gate | 17 current official 16 kHz archive objects; 1,767,129,401 compressed bytes | Official-metadata identity only; no DEMAND audio acquired, decoded, audited or admitted |
| Day 27 DEMAND archive gate | 17 verified archives; 272 safely extracted WAV files; 2,611,246,784 extracted bytes | Archive and file-byte identity only; no waveform header, channel, duration, amplitude or admissibility claim |
| Day 28 DEMAND waveform audit | 272 receipt-listed candidates; all matched size/CRC32/SHA-256 and decoded as PCM S16LE at 16,000 Hz, one channel, 4,800,064 frames, 300.004 s | Candidate-only metadata audit; 0 exact full-file duplicates; 4 endpoint hits and 9 near-full-scale review flags are not physical-clipping findings; no file admitted |

## Manifest requirements

The Day 4 row contains:

- stable file ID;
- archive and relative path;
- file SHA-256;
- raw filename;
- machine type;
- section;
- domain;
- provided partition;
- condition label when verified;
- unparsed attribute text;
- parser status and explicit unknown parent-recording lineage.

Day 5 adds measured sample rate, channels, frame count, duration, subtype,
peak/RMS/candidate clipping indicators, readable/error status, and exact-byte
duplicate grouping. Day 6 adds a separate versioned recording-role artifact;
it does not alter the manifest or audit.

Uncertain parsed fields require a parser-status or confidence field and must not silently become labels.

## Known limitations

- Domain conditions differ by section, so pooled results may hide important failures.
- A section is not automatically proof of a unique physical-machine identity.
- If parent-recording lineage is unavailable, absence of parent-level leakage cannot be proven; that limitation must be stated.
