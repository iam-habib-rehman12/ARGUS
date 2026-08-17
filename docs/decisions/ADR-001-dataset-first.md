# ADR-001: Dataset and evaluation gates precede model training

- Date: 2026-08-17
- Status: Accepted by project-owner direction; team acknowledgement pending

## Context

Model performance cannot be interpreted until dataset provenance, metadata, splits, leakage controls, preprocessing, and evaluation are trustworthy.

## Decision

No serious model training will occur before:

1. the official archive checksum is verified;
2. a complete manifest and audit exist;
3. a split protocol is frozen;
4. leakage tests pass;
5. waveform and feature preprocessing tests pass;
6. metric tests pass.

## Consequences

The first model may appear later, but its result will be auditable. If a gate fails, model work pauses while the gate is repaired.
