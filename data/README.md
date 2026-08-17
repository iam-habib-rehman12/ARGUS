# Local data layout

```text
raw/         Downloaded archives and untouched extracted files; ignored by Git
interim/     Temporary validated or transformed data; ignored by Git
processed/   Feature caches and model-ready data; ignored by Git
manifests/   Versioned metadata manifests and schemas
splits/      Versioned split definitions and hashes
```

Rules:

- Never manually modify files under `raw/`.
- A manifest row must retain archive and relative-path provenance.
- Windows derived from one recording inherit the recording's split.
- Do not store secrets or private local recordings in this repository.
- Before committing any manifest, check that it contains no absolute user paths.
