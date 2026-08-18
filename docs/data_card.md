# MIMII DUE pump data card — project-local record

## Status

Day 3 archive acquisition and raw extraction are complete. Recording-level
metadata remains for Days 4–5. Published statements and locally measured
observations must remain distinguishable.

The Day 2 storage, immutability, lineage, redistribution, and incident rules
are frozen in `docs/data_governance.md`. Day 3 observations are limited to the
verified archive and extraction inventory in the acquisition receipt.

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
| Archive-level extracted files | `4,209` (not yet manifested or decoded) | Day 3 acquisition receipt |
| Recording-manifest row count | Unknown | Day 4 manifest |
| Sections | Unknown locally | Day 4 manifest |
| Domains | Unknown locally | Day 4 manifest |
| Label distribution | Unknown | Day 5 audit |
| Sample rates | Unknown | Day 5 audit |
| Durations | Unknown | Day 5 audit |
| Channels | Unknown | Day 5 audit |
| Unreadable files | Unknown | Day 5 audit |
| Exact duplicates | Unknown | Day 5 SHA-256 audit |
| Clipping indicators | Unknown | Day 5 waveform audit |
| Parent-recording lineage | Unknown | Official metadata and filename audit |

## Manifest requirements

At minimum, each file row will contain:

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
- measured sample rate, channels, frame count, duration, subtype, peak, and RMS;
- readable/error status;
- duplicate group;
- assigned experimental split and split version.

Uncertain parsed fields require a parser-status or confidence field and must not silently become labels.

## Known limitations

- Domain conditions differ by section, so pooled results may hide important failures.
- A section is not automatically proof of a unique physical-machine identity.
- If parent-recording lineage is unavailable, absence of parent-level leakage cannot be proven; that limitation must be stated.
