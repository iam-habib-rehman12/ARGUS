# MIMII DUE pump data card — project-local record

## Status

Draft created before acquisition. Populate measured fields on Days 3–5. Published statements and locally measured observations must remain distinguishable.

The Day 2 storage, immutability, lineage, redistribution, and incident rules
are frozen in `docs/data_governance.md`. No local dataset observation has been
added during repository design.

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
| Archive checksum | Pending | Day 3 checksum log |
| File count | Unknown | Day 4 manifest |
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
