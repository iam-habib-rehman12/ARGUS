# ADR-006: Enforce repository and data boundaries before acquisition

- Date: 2026-08-17
- Status: Accepted by project owner

## Context

Ignore rules alone are easy to bypass accidentally. Dataset archives, raw
audio, derived features, model binaries, secrets, and machine-local paths must
remain outside the tracked research record.

## Decision

Adopt `configs/repository_policy.toml` as the machine-readable repository
boundary. Keep raw, interim, processed, and generated output areas untracked;
allow only their documented placeholder files. Track small manifests and split
definitions only after path and privacy checks.

## Consequences

- The policy checker runs before every daily commit.
- Known violations are represented by negative unit tests.
- The charter PDF remains an intentional tracked binary governance artifact.
- Legally shareable synthetic audio fixtures require a narrow documented
  exception and may never be copied from benchmark data.
