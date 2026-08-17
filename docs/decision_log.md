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
| D-007 | 2026-08-17 | Use the original mentor roadmap for daily numbering; use the charter as scientific and engineering context. | The owner clarified that the charter must not reorder the mentor workflow. | ADR-005; D-006 scheduling rationale superseded. |
| D-008 | 2026-08-17 | Keep raw, interim, processed, generated-output, and model artifacts outside Git by default. | Prevent leakage, accidental redistribution, repository bloat, and machine-specific results. | ADR-006 and executable repository policy. |
| D-009 | 2026-08-17 | Commit only portable configuration paths and versioned metadata. | Personal paths break clean reproduction and can disclose local information. | Configuration policy and negative tests. |
| D-010 | 2026-08-17 | Defer dataset acquisition to Day 3. | Day 2 is complete only when governance is enforceable before data arrives. | Day 2 review and `ARGUS-007`. |

## Change rule

Append decisions; do not rewrite history. If a decision is superseded, add a
new row naming the earlier ID and explain why.
