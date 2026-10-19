---
name: daily-gate-review
description: Procedure for generating daily gate review markdown reports in Argus.
---

# Generate Daily Gate Review Markdown Procedure

## Purpose
Document every research gate, baseline evaluation, sanity check, or noise experiment with immutable evidence, exact hashes, clear acceptance criteria, and explicit limitations.

## Required Markdown Schema
Every daily review file (`docs/dayXX_review.md`) must follow this exact structure:

```markdown
# Day XX review — <Title>

- Date: YYYY-MM-DD (Asia/Karachi)
- Gate: <Gate status: e.g., accepted after unchanged committed-builder replay / not authorized>
- Issue: `<ISSUE-KEY>`
- Analysis: `<analysis-id>`

## Question → experiment → evidence → conclusion

**Question.** <Specific, bounded research question tested.>

**Experiment.** <Exact procedure: seed, configurations, datasets, model architecture, no post-hoc tuning.>

**Evidence.** <Measured numbers in tables: ROC-AUC, pAUC@0.1, per-section breakdown, confidence intervals. Never write "improved by X%" without real measured tables.>

**Conclusion.** <Bounded conclusion supported strictly by evidence. Reiterate that untouched test set remains pristine.>

## Acceptance checks

- [x] All input manifests and configurations passed exact SHA-256 checks;
- [x] No training on validation, calibration, or final-test roles;
- [x] Replay reproduces every artifact identity;
- [x] Repository policy check passes with zero violations;
- [x] Complete test suite passes.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| `<file_1>` | `<sha256_hash>` |
| `report.json` | `<sha256_hash>` |

## Interpretation limits and next gate

<Explicitly state what this gate DOES NOT prove: e.g. unknown parent-session lineage, single-seed limit, hardware constraints. Define the exact prerequisites needed to open the next gate.>
```

## Review Rules
1. Never fabricate metrics or confidence intervals.
2. If an experiment yields inconclusive or negative results (e.g. Section 02 calibration failure), document it honestly.
3. Keep the next gate clearly defined and blocked until human review or prerequisite gates pass.
