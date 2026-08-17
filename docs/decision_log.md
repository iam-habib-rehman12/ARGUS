# Argus project decision log

This is the chronological governance record. Detailed technical decisions may
also receive an ADR under `docs/decisions/`.

| ID | Date | Decision | Reason | Evidence/status |
|---|---|---|---|---|
| D-001 | 2026-08-17 | Freeze `Argus Project Charter v1.0` as the authoritative project scope. | Prevent silent scope and success-criterion changes. | PDF committed and SHA-256 tested. |
| D-002 | 2026-08-17 | Use **Argus** as the project name and `argus` as the Python package. | Match the signed charter and workspace identity. | README, package, and tests aligned. |
| D-003 | 2026-08-17 | Habib owns all implementation workstreams. | The project must not rely on other students completing assigned work. | Solo-execution amendment accepted. |
| D-004 | 2026-08-17 | Replace teammate-dependent review with tests, clean reruns, Codex audits, and supervisor gates. | Preserve methodological independence without transferring implementation responsibility. | Definition of done and charter index. |
| D-005 | 2026-08-17 | Use a repository-local issue tracker until a Git remote exists. | `git remote -v` returned no configured remote; local tracking is reproducible and commit-addressable. | `project/issues.json`. |
| D-006 | 2026-08-17 | Do not begin dataset verification or acquisition during Day 1. | Charter section 25 assigns those to Days 2 and 3. | Day 1 tracker contains future issues but no acquired data. |

## Change rule

Append decisions; do not rewrite history. If a decision is superseded, add a
new row naming the earlier ID and explain why.
