# MIMII DUE pump data card — project-local record

## Status

Day 4 per-file manifesting is complete. Decoded audio properties remain for
Day 5. Published statements, filename/path observations, byte measurements,
and future decoder measurements must remain distinguishable.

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
| Sample rates | Unknown | Day 5 audit |
| Durations | Unknown | Day 5 audit |
| Channels | Unknown | Day 5 audit |
| Unreadable files | Unknown | Day 5 audit |
| Exact duplicate groups and interpretation | Unknown | Day 5 audit using Day 4 SHA-256 |
| Clipping indicators | Unknown | Day 5 waveform audit |
| Parent-recording lineage | Unknown | Official metadata and filename audit |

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

Day 5 may add measured sample rate, channels, frame count, duration, subtype,
peak/RMS/clipping indicators, readable/error status, and exact-duplicate group.
Assigned experimental split and split version remain a separate Day 6 artifact.

Uncertain parsed fields require a parser-status or confidence field and must not silently become labels.

## Known limitations

- Domain conditions differ by section, so pooled results may hide important failures.
- A section is not automatically proof of a unique physical-machine identity.
- If parent-recording lineage is unavailable, absence of parent-level leakage cannot be proven; that limitation must be stated.
