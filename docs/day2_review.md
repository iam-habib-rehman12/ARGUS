# Day 2 repository and data-governance review

- Date: 2026-08-17
- Owner: Habib
- Roadmap authority: original mentor roadmap
- Dataset acquired: no
- Model training performed: no

## Objective

Make repository and data-handling boundaries executable before the Day 3
dataset acquisition.

## Completed artifacts

| Artifact | Purpose |
|---|---|
| `docs/data_governance.md` | Data classes, lifecycle, immutability, integrity, lineage, and incident policy |
| `docs/repository_policy.md` | Tracked/untracked artifact rules |
| `docs/configuration_policy.md` | Portable and hashable configuration rules |
| `configs/repository_policy.toml` | Machine-readable boundary |
| `scripts/check_repository.py` | Repository audit command |
| `src/argus/governance/repository.py` | Tested policy implementation |
| `tests/governance/test_repository_policy.py` | Positive and deliberately contaminated cases |
| `project/issues.json` | Day 2 evidence and Day 3 acquisition gate |

## Work-package acceptance

| Work package | Why | Correctness evidence | Main risk | Minimum accepted version |
|---|---|---|---|---|
| Repository structure | Keep research code, metadata, caches, and results in explicit roles. | Required-directory policy and missing-directory test. | A personal folder layout becoming an undocumented dependency. | Versioned directory roles and portable paths. |
| Data lifecycle | Protect provenance before the first archive arrives. | Lifecycle, raw immutability, identity, licence, and incident rules. | Editing or redistributing raw data accidentally. | Registered-to-evaluated states with evidence gates. |
| Git boundary | Prevent raw audio, archives, models, and generated outputs entering commits. | Real checker plus deliberately contaminated tracked paths. | Relying only on `.gitignore`, which can be bypassed. | Index-aware restricted-path and suffix checks. |
| Configuration policy | Ensure result-affecting choices can be reproduced. | UTF-8 and absolute-path tests across configs, manifests, and splits. | Machine-specific paths or hidden overrides. | Repository-relative, versioned settings with unknowns left null. |
| Day transition | Stop later work from being pulled forward. | `ARGUS-006` done and `ARGUS-007` still `todo_day_3`. | Downloading or modelling before governance passes. | Clean Day 2 commit with no acquired archive. |

## Storage decision

Use repository-relative `data/raw/` for local archives and untouched extracted
files, `data/interim/` for temporary transforms, and `data/processed/` for
feature caches. These locations are ignored by Git. Available disk capacity
must be checked immediately before Day 3 acquisition; Day 2 does not claim
capacity that could not be measured reliably in the current sandbox.

## Acceptance commands

```powershell
python scripts/check_repository.py
python -m unittest discover -s tests -v
git diff --check
git status --short
```

## Exit decision

Day 2 passes only if the checker rejects forbidden tracked artifacts in tests,
the real repository passes, no acquisition has occurred, all tests pass, and
the final commit leaves a clean working tree.
