# Versioned manifests

This directory may contain small, machine-readable metadata manifests and
their schemas. It must never contain audio payloads or personal absolute
paths.

Every manifest version must record its source archive, archive checksum,
builder version or Git commit, schema version, and creation timestamp. File
rows will use stable repository-relative or dataset-relative paths and SHA-256
content hashes.

The first per-recording manifest is a Day 4 artifact. A Day 3
`*_acquisition.json` file is allowed only as an archive-level receipt: it may
record archive identity, transport, extraction inventory, and explicit scope
guards, but it must not invent one row per recording or assign labels, domains,
machine identities, or experimental splits.

Day 4 produced the canonical pair:

- `mimii_due_pump_recordings_v1.csv`: exactly one hash-based row per extracted
  file;
- `mimii_due_pump_recordings_v1.meta.json`: builder, source, schema, summary,
  manifest hash, unknown fields, and scope guards.

The CSV does not contain decoded audio properties or an experimental split.
Its SHA-256 is
`999a2072415fe29d4e8b5f92d863f40edee93148bce2595fd5fbe74b93fb2d39`.
