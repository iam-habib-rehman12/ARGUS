# Repository-local issue tracker

The canonical machine-readable tracker is `project/issues.json`.

The committed JSON record remains authoritative even when these IDs are later
synchronized with a GitHub tracker. Remote issue state must not silently
replace repository evidence.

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
- `ARGUS-009`: Day 5 decoded-audio dataset audit — done after complete size/hash
  reconciliation, successful decoding of all 4,209 rows, exact-duplicate
  analysis, a deterministic rerun, and deliberate-failure tests.

- `ARGUS-010`: renewed PSD through May 2027 — done.
- `ARGUS-011`: confirm registered team role mapping and assessment/review model
  with the supervisor — manual action required.
- `ARGUS-012`: Day 6 immutable train/validation/final-test protocol — done
  after deterministic role generation, independent manifest/audit
  reconciliation, repeat-hash verification, and focused failure tests.
- `ARGUS-013`: Day 7 executable leakage-test suite — done after 15 focused
  positive/failure tests, deterministic report regeneration, and independent
  report reconciliation. No waveform preprocessing or model training was
  performed.
- `ARGUS-014`: Day 8 deterministic waveform preprocessing — done after
  synthetic failure tests, deterministic real smoke regeneration, independent
  window-parent reconciliation, and full acceptance.
- `ARGUS-015`: Day 9 deterministic log-mel and audio feature representation —
  done after synthetic known-answer tests, lineage checks, deterministic real
  smoke regeneration and independent finite-value/parent reconciliation.
- `ARGUS-016`: Day 10 visual sanity inspection — done after guarded median-RMS
  selection, synthetic known-answer rendering, repeat-hash verification and
  human-visible review.
- `ARGUS-017`: Day 11 reusable evaluation metrics and threshold separation —
  next technical gate; no model or final-test scores are permitted.

## Team ownership and execution contingency

The registered delivery model contains three student roles defined by the PSD.
Habib is the technical lead and current primary implementer until role
acceptance is confirmed, so open work does not silently stall. Principal final
results still require non-author reproduction or a documented
supervisor-approved alternative; neither is fabricated.
