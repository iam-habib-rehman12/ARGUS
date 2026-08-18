# Repository-local issue tracker

The canonical machine-readable tracker is `project/issues.json`.

There is currently no configured Git remote, so Day 1 uses a committed local
tracker rather than pretending GitHub labels were created. If a GitHub remote
is added later, these labels and issue IDs can be synchronized without changing
their meanings.

## Scope labels

| Label | Meaning |
|---|---|
| `essential` | Mandatory for a valid FYP or research/engineering pipeline. |
| `research` | Controlled empirical work attempted after prerequisite baselines pass. |
| `product` | Prototype support work that is not itself the thesis contribution. |
| `stretch` | Attempt only after the mandatory experiment matrix is complete. |

Every issue has exactly one scope label. Status is independent of scope.

## Daily roadmap records

- `ARGUS-001`: Day 1 governance freeze — done.
- `ARGUS-002`: official MIMII DUE record verification — done as part of the
  initial governance/source-registration work.
- `ARGUS-006`: Day 2 repository and data governance — done after tests and
  commit.
- `ARGUS-007`: Day 3 acquisition and archive checksum verification — done
  after independent receipt reconciliation and tests.
- `ARGUS-008`: Day 4 per-recording metadata manifest — done after receipt
  reconciliation, a deterministic rebuild, tests, and human spreadsheet QA.
- `ARGUS-009`: Day 5 decoded-audio dataset audit — not started.

## Solo ownership rule

All issues are owned by Habib. Reviewer fields may name an audit mechanism or
the supervisor, but never transfer implementation responsibility to another
student.
