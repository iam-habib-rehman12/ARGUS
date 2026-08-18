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
