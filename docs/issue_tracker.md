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

## Solo ownership rule

All issues are owned by Habib. Reviewer fields may name an audit mechanism or
the supervisor, but never transfer implementation responsibility to another
student.
