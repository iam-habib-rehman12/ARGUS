# Reproducible command-line entry points

Project scripts will be added only when their corresponding protocol is
defined and tested:

- `check_repository.py` on Day 2;
- `download_dataset.py` on Day 3;
- `build_manifest.py` on Day 4;
- `audit_dataset.py` on Day 5;
- `create_splits.py` on Day 6;
- `run_experiment.py` after the preprocessing and evaluation gates pass.

Scripts must accept versioned configuration rather than relying on personal
absolute paths. Commands that consume data must emit provenance and fail
closed when an integrity or leakage check fails.

Current Day 2 acceptance command:

```powershell
python scripts/check_repository.py
```
