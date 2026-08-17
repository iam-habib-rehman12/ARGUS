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
- Keep downloaded archives and extracted trees separate beneath `raw/`.
- Re-acquire a corrupt source instead of silently repairing it in place.
- A manifest row must retain archive and relative-path provenance.
- Windows derived from one recording inherit the recording's split.
- Do not store secrets or private local recordings in this repository.
- Before committing any manifest, check that it contains no absolute user paths.
- Treat `interim/` and `processed/` as reproducible caches, not source data.
- Run `python scripts/check_repository.py` before every daily commit.

The complete lifecycle and incident policy are documented in
`docs/data_governance.md`. No archive has been acquired as of the Day 2 gate.
