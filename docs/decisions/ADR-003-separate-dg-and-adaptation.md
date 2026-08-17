# ADR-003: Keep domain generalisation and target-assisted adaptation separate

- Date: 2026-08-17
- Status: Accepted by project-owner direction; team acknowledgement pending

## Context

Using target-domain recordings during development changes the scientific question. A system with access to target normal examples is not directly comparable to a strict source-only domain-generalisation system.

## Decision

Maintain two named protocol families:

- `source_only_dg`: target audio cannot influence any fitted component or development decision.
- `source_plus_target_fewshot`: explicitly provided target normal training audio may be used.

Metrics, configurations, and conclusions must identify the protocol. Results cannot be pooled under a single domain-generalisation label.

## Consequences

The project may study both settings, but comparisons must be explicit and data provenance must enforce their boundaries.
