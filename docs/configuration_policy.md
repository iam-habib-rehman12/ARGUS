# Argus configuration policy

## Principle

If a choice can change a result, it must be explicit, versioned, and included
in the experiment record. Configuration is evidence, not convenience.

## Required conventions

- Use repository-relative paths in committed configuration.
- Use explicit units in field names, such as `sample_rate_hz` or
  `window_seconds`.
- Store unknown values as null rather than a guessed default.
- Include a schema version when a file becomes machine-consumed.
- Keep random seeds explicit.
- Separate data, preprocessing, model, scoring, threshold, and evaluation
  settings so their provenance is inspectable.
- Do not place tokens, passwords, or personal paths in configuration.
- Changes after a final-evaluation freeze require a new configuration identity
  and a recorded reason.

## Path resolution

Commands resolve relative paths from the repository root. Machine-specific
overrides may be supplied later through a documented local environment file
that is ignored by Git. The committed default must remain portable.

## Precedence

Until a configuration loader is implemented, there is no implicit override
precedence. When implemented, the allowed order will be documented and tested;
command-line overrides must be written into the saved resolved configuration.

## Configuration hashing

Experiments will save the resolved configuration and its SHA-256 hash. Hashing
the source YAML alone is insufficient if defaults or command-line overrides
can alter the resolved values.
