# Day 5 decoded-audio audit protocol

## Purpose

The Day 5 audit determines whether every immutable Day 4 manifest entry can be
located, byte-verified and decoded as PCM WAV audio. It measures technical
properties and simple full-recording amplitude indicators. It does not make an
experimental split, transform model inputs or establish physical recording
lineage.

## Inputs and identity

- The Day 4 manifest is the row authority.
- `file_id` is the portable path identity.
- `manifest_file_sha256` is the expected Day 4 byte identity.
- `observed_file_sha256` is recomputed before decoding.
- A size or hash mismatch remains visible and prevents that row from being
  treated as a valid decoded recording.
- Every manifest row must produce exactly one audit row, including missing,
  integrity-mismatched or unreadable files.

The audit never changes raw files. Input and output paths are controlled by
`configs/data/mimii_due_pump_audio_audit.toml`.

## Measurements

Python 3.12's standard-library `wave` decoder reads uncompressed integer PCM
WAV data. No resampling, channel mixing, normalization, filtering or windowing
occurs.

For each readable recording:

- sample rate, channel count, frame count, sample width and compression fields
  come from the decoded WAV header;
- `sample_count = frame_count × channel_count`;
- `duration_seconds = frame_count / sample_rate_hz`;
- `decoded_audio_bytes = sample_count × sample_width_bytes` and must match the
  bytes returned by the decoder;
- the PCM subtype is reported from integer sample width as `PCM_U8`,
  `PCM_S16LE`, `PCM_S24LE` or `PCM_S32LE`;
- 8-bit WAV samples are converted from unsigned to signed values only for
  level measurement; raw bytes are not modified;
- `peak_absolute` is the maximum absolute integer sample over all channels;
- `rms` is the integer root-mean-square over all samples and channels;
- normalized peak and RMS divide those values by `2^(bit_depth-1)`;
- `digital_endpoint_hit` is true when the absolute peak reaches either signed
  PCM endpoint, accounting for the asymmetric positive and negative ranges;
- `near_full_scale_candidate` is true when the peak is at least 99.9% of the
  positive full-scale endpoint; and
- `silent_candidate` is true only when every decoded sample is zero after the
  8-bit signed-level conversion where applicable.

Endpoint and near-full-scale flags are screening indicators. They do not prove
microphone, ADC or physical waveform clipping. Waveform plots and contextual
listening may be justified later for flagged examples.

## Exact duplicates

Rows with equal recomputed SHA-256 values contain exactly equal file bytes.
Only groups of size two or more receive an `exact_duplicate_group_id`.
Cross-partition, cross-domain and cross-condition flags describe the manifest
labels represented in a group. They do not establish why duplication occurred,
whether files share a parent recording, or whether sections are physical
machine identities.

Any duplicate crossing a future train/evaluation boundary must be handled by
the split and leakage protocol. Day 5 reports the evidence but does not choose
the split.

## Failure behavior

- Missing files, size mismatches, hash mismatches and decoder failures are not
  silently dropped.
- Unknown measurements are serialized as `unknown` with an explicit status and
  error code.
- Source-manifest schema, row-count, ordering, identity or hash failures stop
  the audit before publication.
- Outputs are written through temporary files and atomically replaced.

## Reproducible command

```powershell
python scripts/audit_audio.py
```

The canonical CSV and metadata JSON are versioned evidence under
`data/manifests/`. Human plots or spreadsheets belong under ignored `outputs/`
and cannot replace the canonical evidence.

## Day 5 acceptance

Day 5 passes only when:

1. the audit has exactly one row for each Day 4 manifest row;
2. all expected raw sizes and SHA-256 values reconcile;
3. all readability and unknown statuses are counted explicitly;
4. observed sample-rate, channel, duration and subtype distributions are saved;
5. exact-byte duplicate groups and boundary-crossing flags are saved;
6. a deterministic rerun produces the same audit CSV hash;
7. automated positive and deliberate-failure tests pass; and
8. scope guards confirm that no split, preprocessing or model training occurred.
