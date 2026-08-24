# Day 14 review — two-week reproducibility checkpoint

Date: 2026-08-24
Status: complete with documented independence and final-data limitations

## Question → experiment → evidence → conclusion

**Question:** Can the committed Day 1–13 foundation be reproduced and audited
without changing the protocol or accessing protected data?

**Experiment:** Commit
`2480b305b7e4c1e3efd41195793188629f2dbf95` was checked out in an isolated
clean worktree. Repository checks, the complete local-data pipeline, Day 11
metrics, Baseline B1, and the Day 13 evaluation were replayed. A separate
configuration-driven checkpoint then reconciled the runtime, Git ancestry,
requirements files, 23 tracked evidence artifacts, the original archive, and
the Day 12 feature cache.

**Evidence:**

- clean-checkout repository policy: pass;
- clean-checkout tests at the pushed Day 13 commit: 139 passed;
- final Day 14 checkpoint suite: 147 passed;
- tracked artifacts verified: 23, covering every day from 1 through 13;
- required local artifacts verified: 2;
- total bytes covered by the initial inventory: `1,109,014,971`;
- archive: `1,077,021,452` bytes, published MD5 and local SHA-256 match;
- complete audio audit: 4,209 verified/readable, zero exact byte-duplicate
  groups;
- all Day 4–11 tracked regeneration hashes unchanged;
- Day 12 feature-cache and 240-score hashes unchanged;
- selected OCSVM setting and development metrics unchanged;
- Day 13 report hash unchanged;
- tracked changes after deterministic Day 4–11/13 regeneration: zero;
- final-source, final-target and target-adaptation access: zero.

**Conclusion:** Yes, the first two weeks produced a reproducible research
foundation on the verified Windows/CPython 3.12 environment. The result is
`pass_with_documented_independence_and_final_data_limits`. This increases
confidence in the pipeline and the honest weak-baseline result; it does not
demonstrate model effectiveness, domain generalisation, noise robustness, or
publication-quality independent reproduction.

## Replay results by gate

| Gate | Reproduced evidence | Result |
|---|---|---|
| Days 1–3 | Charter identity, repository controls, archive size/MD5/SHA-256 | Pass |
| Day 4 | 4,209-row manifest; SHA-256 `999a2072…` | Pass |
| Day 5 | 4,209 decoded recordings; audit SHA-256 `49d22cd9…` | Pass |
| Days 6–7 | Frozen roles, 960 protected final recordings, leakage hash `a9654781…` | Pass |
| Days 8–10 | Window, feature and visual metadata hashes | Pass |
| Day 11 | Synthetic known-answer report SHA-256 `70575d5c…` | Pass |
| Day 12 | Cache SHA-256 `3cbb4a40…`; scores SHA-256 `4ebb1675…` | Pass |
| Day 13 | Evaluation report SHA-256 `2c31976c…` | Pass |

## Resolved replay incident

The initial clean-checkout dataset junction was rejected because resolving it
pointed outside the temporary repository. The replay used 4,209 same-volume
hard links under the ignored repository-local raw root instead. This preserved
exact bytes and kept the path guard intact. No source configuration or
portability check was weakened. The temporary worktree and hard links were
removed after the replay.

## Environment evidence

- CPython `3.12.13` verified; the project constraint remains
  `>=3.12,<3.13`, so the student's recorded Python `3.12.10` remains within
  the supported range;
- NumPy `2.3.5`;
- Pillow `12.3.0`;
- scikit-learn `1.9.0`;
- SciPy `1.18.1`;
- joblib `1.5.3`;
- threadpoolctl `3.6.0`;
- narwhals `2.25.0`;
- `pyproject.toml`, direct requirements and the full lock agree.

No new installation or hardware purchase is required for this checkpoint.

## Contribution classification

- **Software application:** a one-command repository checkpoint.
- **Engineering contribution:** clean-checkout replay, full artifact inventory,
  dependency reconciliation and fail-closed scope checks.
- **Research contribution:** no new model result; stronger confidence that the
  weak OCSVM development result is genuine and reproducible.
- **Publication-quality contribution:** not yet. There is no non-author
  reproduction, cross-platform replay, multiple-seed estimate, or final
  source/target evaluation.

## Exit criteria

- pushed Day 13 commit audited from a clean checkout;
- full local archive and preprocessing replay completed;
- baseline scores reproduced exactly;
- tracked and local evidence inventory passes;
- runtime and requirements files reconcile;
- complete tests and repository policy pass;
- limitations and the resolved path incident are preserved;
- no protected data or scope expansion occurs.

## Next gate

Day 15 should prospectively define and implement the simple energy/statistical
sanity baseline. It must reuse the frozen roles and evaluator. Deep learning,
noise augmentation, target adaptation, dashboard work, and edge optimization
remain premature.
