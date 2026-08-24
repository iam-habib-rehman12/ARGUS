# Reproducibility checkpoint protocol

## Purpose

The Day 14 checkpoint asks whether the committed Day 1–13 foundation can be
audited and replayed without changing the scientific protocol. It is not a new
model experiment and it does not convert development results into final
performance evidence.

The authoritative configuration is
`configs/reproducibility/day14_checkpoint_v1.toml`. It pins the pushed Day 13
commit, clean-replay receipt, runtime versions, 23 tracked artifacts, two
required local artifacts, and the prohibited-data scope.

## Reproduction levels

### 1. Repository-only verification

Available from a normal clone:

- repository policy and complete unit tests;
- tracked artifact SHA-256 inventory;
- Day 11 synthetic metric regeneration;
- Day 13 score-table evaluation regeneration;
- Git ancestry of the audited baseline commit;
- configuration and requirements reconciliation.

### 2. Full local-data replay

Requires the ignored, checksum-verified archive, extracted audio tree, and Day
12 feature cache. It additionally covers:

- archive size, MD5 and SHA-256;
- complete 4,209-recording manifest and decoded-audio audit;
- split and leakage report;
- Day 8–10 waveform, feature and visual evidence;
- Day 12 OCSVM search/training and recording-score reproduction.

The Day 14 accepted local replay used temporary same-volume hard links for the
4,209 extracted files. A directory junction was deliberately rejected because
its resolved path escaped the clean checkout. No path-policy exception was
added. The temporary checkout and hard links were removed afterward.

### 3. Independent reproduction

Not yet achieved. The accepted replay was performed in Habib's primary
implementation workspace with Codex. A teammate, supervisor-appointed
reviewer, or other non-author must later reproduce the principal final result
before it may be labelled independent.

## One-command audit

With the approved environment and required local artifacts present:

```powershell
python scripts/run_reproducibility_checkpoint.py
```

The command:

1. runs the repository policy;
2. runs the complete test suite;
3. verifies the clean replay receipt;
4. checks all tracked and local artifact hashes and sizes;
5. reconciles Python, installed packages, `pyproject.toml`,
   `requirements.txt`, and `requirements-lock.txt`;
6. verifies that the Day 13 baseline commit remains in `HEAD` and
   `origin/main` history;
7. writes the portable checkpoint report, inventory and environment record.

It does not download data, change roles, train a new model, select new
hyperparameters, fit a new threshold, or access target/final roles.

## Determinism and provenance interpretation

A content artifact must reproduce the pinned SHA-256. A model run report also
contains its Git provenance. Replaying Day 12 at a later commit therefore
changes the report bytes even when the feature cache, selected setting, scores,
threshold and metrics are identical. The stable comparison evidence is the
recording-score SHA-256 plus the explicitly compared result fields; report
provenance must not be erased merely to force an identical report hash.

## Failure policy

The checkpoint fails on:

- missing or changed tracked evidence;
- missing/changed required local archive or feature cache;
- interpreter or package-version drift;
- disagreement between the three environment files;
- a weakened test/policy minimum;
- missing baseline Git ancestry;
- a replay receipt that claims protected-data access or fabricated
  independence.

A failed checkpoint is diagnostic evidence. It does not authorize editing
hash expectations until the cause is understood and a versioned decision is
made.
