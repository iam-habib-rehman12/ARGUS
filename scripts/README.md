# Reproducible command-line entry points

Project scripts will be added only when their corresponding protocol is
defined and tested:

- `check_repository.py` on Day 2;
- `download_dataset.py` on Day 3 (resumable download, checksum verification,
  safe ZIP extraction, and portable receipt);
- `build_manifest.py` on Day 4;
- `audit_dataset.py` on Day 5;
- `create_splits.py` on Day 6;
- `run_experiment.py` after the preprocessing and evaluation gates pass.

Scripts must accept versioned configuration rather than relying on personal
absolute paths. Commands that consume data must emit provenance and fail
closed when an integrity or leakage check fails.

Day 3 acquisition command:

```powershell
python scripts/download_dataset.py
```

The script uses `configs/data/mimii_due_pump.toml`, acquires a single-writer
lock, accepts only the published byte size and MD5, calculates SHA-256,
validates ZIP safety and CRCs, extracts through staging, and writes a portable
archive-level receipt. Use `--transport` only for a documented host-specific
fallback; every transport passes the same integrity gates.

Current Day 4 manifest command:

```powershell
python scripts/build_manifest.py
```

The manifest command hashes every extracted file without decoding audio,
reconciles the Day 3 receipt, validates official core filename fields, and
writes canonical CSV plus portable metadata atomically. Its output is not an
experimental split.

Repository acceptance remains:

```powershell
python scripts/check_repository.py
python -m unittest discover -s tests -v
```
