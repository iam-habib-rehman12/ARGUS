---
name: committed-builder-replay
description: Procedure for running committed-builder replay and hash audit in Argus.
---

# Committed-Builder Replay & Hash Audit Procedure

## Purpose
Verify that all generated artifacts, model checkpoints, metrics, and reports can be deterministically reproduced from a clean committed git tree without uncommitted modifications or dirty state.

## Invariants
1. **Clean Working Tree**: Replay must be executed with a clean git working tree (`git status --porcelain` is empty, except for untracked scratch/temporary files explicitly ignored).
2. **Hash Pinned Inputs**: Every input dataset, manifest, split, cache, and configuration must match its frozen SHA-256 hash before replay begins.
3. **No Protected Role Access**: Verify that `access_final_source_test = false`, `access_final_target_test = false`, `access_normal_validation = false`, and `access_target_adaptation = false`.
4. **Exact Output Match**: Recomputed output artifact SHA-256 hashes must match frozen receipts byte-for-byte.

## Execution Steps
1. **Pre-Replay Audit**:
   - Check git status: `git status`
   - Verify input manifest and split SHA-256 hashes against configuration.
   - Run repository smoke tests: `python -m unittest tests/test_repository_smoke.py`
2. **Execute Builder Replay**:
   - Run the committed builder script (e.g., `python scripts/replay_<gate>.py` or corresponding development runner).
   - Record start timestamp, end timestamp, random seeds, and environment versions (Python, NumPy, PyTorch, Scikit-Learn).
3. **Audit Generated Artifact Hashes**:
   - Compute SHA-256 hash of each generated artifact:
     - `point_estimates.csv`
     - `score_distributions.csv` / `development_scores.csv`
     - `section_metrics.csv`
     - `report.json`
   - Assert all computed digests match the frozen expected hashes.
4. **Post-Replay Governance Check**:
   - Run repository policy check: `python scripts/check_repository.py`
   - Run complete test suite: `python -m unittest discover tests`
   - Verify `Final recordings accessed = 0`.
