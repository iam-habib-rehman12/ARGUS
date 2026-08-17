# Versioned manifests

This directory may contain small, machine-readable metadata manifests and
their schemas. It must never contain audio payloads or personal absolute
paths.

Every manifest version must record its source archive, archive checksum,
builder version or Git commit, schema version, and creation timestamp. File
rows will use stable repository-relative or dataset-relative paths and SHA-256
content hashes.

The first manifest is a Day 4 artifact. This README defines the boundary only;
no dataset observations are invented on Day 2.
