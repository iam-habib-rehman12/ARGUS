# Day 3 dataset-acquisition protocol

- Protocol version: 1.0
- Effective date: 2026-08-17
- Owner: Habib
- Scope: MIMII DUE pump development archive only

## Purpose

Acquire the registered archive reproducibly, prove its identity, and extract
it without modifying or prematurely interpreting recording-level data. An
HTTP success, a ZIP filename, or an extraction directory is not evidence of a
valid acquisition.

## Registered object

| Field | Required value |
|---|---|
| Official record | `https://zenodo.org/records/4740355` |
| DOI | `10.5281/zenodo.4740355` |
| Archive | `dev_data_pump.zip` |
| Official acquisition record | `https://zenodo.org/records/4562016` (DCASE 2021 Task 2 development data) |
| Official content endpoint | `https://zenodo.org/api/records/4562016/files/dev_data_pump.zip/content` |
| Published exact size | `1,077,021,452` bytes |
| Published checksum | MD5 `8c7090f0974336404070315a1e1445f4` |
| Local identity checksum | SHA-256, calculated after download |

The versioned machine-readable source is
`configs/data/mimii_due_pump.toml`. Missing local properties remain explicit
unknowns until Days 4 and 5.

## Command

From the repository root:

```powershell
python scripts/download_dataset.py
```

The MIMII DUE record and the DCASE development record independently publish
the pump archive with the same exact size and MD5. The configured Windows
transport uses the DCASE object's exact HTTP byte ranges because single-stream
transports and the MIMII DUE object were unreliable on the acquisition host.
This does not change archive identity or integrity criteria.

## Fail-closed sequence

1. Acquire an atomic single-writer lock beside the archive.
2. Check the configured minimum free-space floor.
3. Download exact ranges from the official endpoint into uniquely named
   temporary files.
4. Publish a canonical segment only after its expected inclusive byte length
   matches.
5. Assemble segments in byte-range order into a `.part` archive.
6. Require the exact published total size and published MD5.
7. Calculate a local SHA-256 identity checksum.
8. Validate ZIP member paths, reject symbolic links and case collisions, and
   run ZIP CRC checks before extraction.
9. Extract into a staging directory and compare file count and total bytes
   with the validated archive inventory.
10. Atomically publish the extraction tree and write a portable acquisition
    receipt.

The final archive path is never created from a checksum mismatch. An existing
extraction destination is never overwritten.

## Interruption and recovery

- A normal failure leaves unaccepted data outside the final archive path.
- Exact completed segments can be reused.
- A curl child writes only a unique temporary segment; it cannot publish a
  canonical segment after its supervising process exits.
- An abrupt termination deliberately leaves a lock for human review.
- Before clearing a stale lock, confirm that no `download_dataset.py` or curl
  process targeting `dev_data_pump` is running.
- Quarantined partials are not acquisition evidence and must never be renamed
  to the final archive.

## Evidence and scope boundary

`data/manifests/mimii_due_pump_acquisition.json` is an archive-level receipt.
It records official identity, observed archive checksums, transport evidence,
extraction inventory, storage observations, and scope guards. It is not the
Day 4 per-recording metadata manifest and does not prove sample rate, duration,
labels, domains, duplicates, or split suitability.

No audio preprocessing, split creation, metric calculation, or model training
is permitted in this command.
