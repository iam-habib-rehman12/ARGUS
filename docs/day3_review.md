# Day 3 dataset-acquisition review

- Date: 2026-08-17
- Owner: Habib
- Roadmap authority: original mentor roadmap
- Dataset scope: MIMII DUE pump development archive
- Recording manifest created: no
- Audio metadata audited: no
- Split created: no
- Model training performed: no

## Objective

Acquire the registered pump archive reproducibly, prove that the local bytes
match the official object, extract without path or overwrite hazards, and
leave portable evidence for Day 4. A successful HTTP response or a populated
directory was not accepted as proof.

## Official identity

| Role | Record |
|---|---|
| Primary dataset provenance | MIMII DUE, Zenodo `4740355`, DOI `10.5281/zenodo.4740355` |
| Acquisition source | DCASE 2021 Challenge Task 2 Development Dataset, Zenodo `4562016` |
| Archive | `dev_data_pump.zip` |
| Exact published size | `1,077,021,452` bytes |
| Published MD5 | `8c7090f0974336404070315a1e1445f4` |

Both official Zenodo records independently publish the archive with that
exact size and MD5. The DCASE record was selected as the transport source only
after a bounded range probe completed more reliably on this host.

## Measured acquisition evidence

| Property | Observed value |
|---|---|
| Available storage before acquisition | `52,437,815,296` bytes (`48.84 GiB`) |
| Accepted archive size | `1,077,021,452` bytes |
| Accepted archive MD5 | `8c7090f0974336404070315a1e1445f4` |
| Local archive SHA-256 | `2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177` |
| Transport | Exact HTTP ranges through bounded curl workers |
| Validated ranges | `1,028` |
| ZIP members | `4,213` |
| ZIP directories | `4` |
| ZIP files | `4,209` |
| Extracted files | `4,209` |
| Uncompressed/extracted bytes | `1,347,065,196` |
| Archive suffix inventory | `4,209` `.wav` members |
| Top-level archive entry | `pump` |
| Available storage after extraction | `50,516,967,424` bytes |

An independent post-run PowerShell recheck reproduced the archive size, MD5,
SHA-256, extracted file count, and extracted byte total recorded in the
receipt. These are archive-level observations, not a Day 4 per-recording
manifest or a Day 5 audio audit.

## Integrity and safety controls

- Versioned TOML pins both official records, exact size, checksum, local
  relative paths, storage floor, worker bound, and low-speed behavior.
- A single-writer lock rejects concurrent acquisition processes.
- Every curl child writes a unique temporary segment and cannot publish it
  after its supervisor exits.
- Canonical segments require their exact inclusive range length.
- Assembly order is derived from gap-free inclusive ranges.
- The assembled file requires both exact total size and official MD5.
- SHA-256 provides project-local archive identity.
- ZIP traversal paths, absolute paths, symbolic links, and case collisions are
  rejected.
- ZIP CRC validation runs before extraction.
- Extraction uses staging, refuses an existing destination, and checks count
  and total bytes before atomic publication.
- Raw archives and extracted audio remain ignored by Git.

## Transport incident record

| Observation | Response |
|---|---|
| Bundled Python TLS failed on this Windows host. | Retained a tested Python transport but selected a host-compatible fallback. |
| A single system-curl stream stalled. | Preserved `.part` state initially; never accepted it. |
| A terminated parent left curl children alive. | Stopped identified processes, quarantined exposed data, added a single-writer lock and unique child temporary paths. |
| Windows BITS closed the transfer prematurely. | Failed closed; no final archive was created. |
| Large ranges repeatedly stalled. | Benchmarked a bounded 1 MiB range, then pinned 1 MiB exact segments with 16 workers. |
| The primary record object was less reliable. | Verified the byte-identical official DCASE record by API size and MD5 and used it as the clean transfer source. |

After final independent verification, 14 disposable quarantine/probe targets
totalling `641,679,794` bytes were permanently removed. Only the verified
archive remains in `data/raw/archives/`; the removed failed-transfer artifacts
are not recoverable and were never evidence.

## Versioned artifacts

| Artifact | Purpose |
|---|---|
| `configs/data/mimii_due_pump.toml` | Official identity and acquisition settings |
| `docs/acquisition_protocol.md` | Fail-closed acquisition and interruption protocol |
| `src/argus/data/acquisition.py` | Tested acquisition, hashing, ZIP validation, extraction, and receipt logic |
| `scripts/download_dataset.py` | Reproducible Day 3 entry point |
| `tests/data/test_acquisition.py` | Positive and adversarial acquisition tests |
| `data/manifests/mimii_due_pump_acquisition.json` | Portable observed receipt |

## Exit decision

Day 3 passes because storage was checked, an official byte-identical source
was used, published size and MD5 passed, SHA-256 was recorded, extraction
inventory reconciled exactly, negative tests cover key failure paths, raw data
is untracked, and no Day 4 or modelling work was pulled forward.

Day 4 may create the per-recording metadata manifest. It must not treat the
archive-level count as proof that all 4,209 members are readable or correctly
labelled audio.
