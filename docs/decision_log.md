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
| D-011 | 2026-08-17 | Require Zenodo's exact API byte size in addition to its published MD5. | A checksum is the identity authority; the independent size gate also rejects truncated transfers before acceptance. | `configs/data/mimii_due_pump.toml` and acquisition tests. |
| D-012 | 2026-08-17 | Use isolated exact-range downloads on this Windows host while preserving transport-independent integrity gates. | Python TLS failed, BITS closed prematurely, and single curl streams stalled; unique temporary ranges prevent orphan children or interruptions from publishing canonical data. | `docs/acquisition_protocol.md` and negative tests. |
| D-013 | 2026-08-17 | Acquire from the official DCASE 2021 development record while retaining the MIMII DUE record as primary provenance. | Zenodo records `4562016` and `4740355` publish `dev_data_pump.zip` with identical exact size and MD5, while the DCASE object completed the bounded range probe more reliably. | Official API metadata, configuration, and final MD5 gate. |
| D-014 | 2026-08-18 | Separate path identity (`file_id`) from byte identity (`file_sha256`). | Two paths may contain identical bytes; collapsing them would lose supplied dataset structure, while equal hashes do not prove recording-session lineage. | Manifest protocol and duplicate-content unit test. |
| D-015 | 2026-08-18 | Parse only official core filename fields and retain attribute residue as raw text. | Filename indices and pump attribute tokens do not establish parent recordings or independent physical-machine identity. | Official DCASE task page, official baseline layout, parser failure tests. |
| D-016 | 2026-08-18 | Keep audio decoding out of Day 4. | A file manifest must be reproducible before decoder behavior, waveform measurements, or audit-derived exclusions can affect later decisions. | Manifest metadata scope guards and Day 4 review. |
| D-017 | 2026-08-20 | Control progress through evidence-backed gates and monthly exit criteria rather than a subjective completion percentage. | Later work cannot be credited before its validity prerequisites pass, and presentation readiness must remain auditable. | `docs/project_specification.md`. |
| D-018 | 2026-08-20 | Treat the initial, Semester 7, final Semester 8, and thesis milestones as planning gates with official names, dates, and rubrics marked `TBC`. | No university calendar or marking documents are yet governed in the repository, so dates and rules must not be invented. | PSD presentation gates and manual action register. |
| D-019 | 2026-08-20 | Retain Argus as the frozen repository/code name and record PumpGuard Edge as the current public working name until the university-registered title is confirmed. | The charter and repository say Argus while the owner currently uses PumpGuard Edge; silent renaming would create inconsistent evidence. | PSD document control and manual action M-03. |

## Change rule

Append decisions; do not rewrite history. If a decision is superseded, add a
new row naming the earlier ID and explain why.
