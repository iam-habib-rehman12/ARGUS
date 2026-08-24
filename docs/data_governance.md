# Argus data-governance policy

- Owner: Habib
- Version: 1.0
- Effective date: 2026-08-17
- Applies from: Day 2 onward

## Purpose

This policy makes dataset provenance, integrity, immutability, lineage, and
redistribution boundaries explicit before acquisition. It does not assert any
unmeasured property of MIMII DUE.

## Data classes

| Class | Examples | Repository treatment |
|---|---|---|
| Public third-party source | MIMII DUE archive and extracted audio | Local only; never committed |
| Versioned metadata | Source registry, manifest schema, manifest rows, split definitions | Commit only after path/privacy audit |
| Derived features | Log-mel caches, arrays, normalized tensors | Local/generated; never committed by default |
| Experiment evidence | Configurations, small score tables, metric summaries | Configurations tracked; generated output ignored until intentionally curated |
| Model artifacts | Pickles, PyTorch weights, ONNX models | Local/generated; never committed by default |
| Local recordings | Future microphone recordings | Restricted; require a separate collection and retention decision |

## Data-state lifecycle

1. **Registered:** the official record, licence, archive name, expected
   checksum, and access date are documented.
2. **Acquired:** the archive is downloaded by a script and its published
   checksum passes.
3. **Extracted raw:** files are extracted without renaming or modification.
4. **Manifested:** every file receives one metadata row and content hash.
5. **Audited:** readability, audio properties, labels, duplicates, and unknowns
   are reported.
6. **Split:** immutable recording/group assignments are created from a named
   manifest.
7. **Derived:** preprocessing outputs retain parent IDs, configuration hashes,
   and split inheritance.
8. **Evaluated:** experiment evidence records every fitted-data role.

Progression to the next state requires evidence; a directory existing is not
evidence that the state has been achieved.

Current state after Day 12: **Evaluated at development-only preliminary
scope**. Acquisition, manifest, decoded audit, immutable split, guarded
derivatives, deterministic features, and a first classical development run
exist. Final evaluation remains unopened, and the Day 12 run requires a clean
Git rerun before it can become frozen thesis evidence.

## Raw-data immutability

- `data/raw/` contains downloaded archives and untouched extraction trees.
- Raw files must not be renamed, edited, normalized, resampled, or repaired in
  place.
- A corrupt raw file remains preserved and is marked unreadable in metadata.
- Re-acquisition must use the official source and repeat checksum validation.
- Archive extraction must prevent path traversal and accidental overwrite.
- Raw data is ignored by Git and checked by the repository policy command.

Read-only filesystem permissions may be added after extraction, but the
research guarantee comes from hashes and provenance rather than permissions
alone.

## Integrity and identity

- Use the publisher's checksum to validate an acquired archive.
- Use SHA-256 for local file identity, duplicate detection, manifests, splits,
  and experiment provenance.
- Record both archive identity and extracted-file identity.
- Never infer that different hashes prove independent recording sessions.
- When parent-recording lineage cannot be verified, record it as unknown.

## Manifest boundary

A committed manifest must use relative paths and must not expose usernames,
home directories, access tokens, or unrelated local files. At minimum its
schema will eventually include:

- dataset and archive identity;
- relative path and file SHA-256;
- raw filename;
- machine type, section, supplied partition, domain, and condition label when
  verified;
- unparsed attribute text and parser status;
- measured audio properties;
- readability/error status;
- duplicate group and lineage fields;
- assigned split only after the split protocol exists.

Unknown values remain null or `unknown`.

## Licence and redistribution

The official MIMII DUE record and its published licence are recorded in
`docs/source_registry.md` and `THIRD_PARTY_DATA.md`. The project repository
does not redistribute the archive or extracted audio. Small audio test
fixtures may be committed only when synthetic or independently licensed and
documented.

## Local-recording boundary

No local audio is collected during the first month. Before future collection,
create a separate decision covering consent, location metadata, retention,
microphone identifiers, permitted use, and deletion. Local normal recordings
cannot supply benchmark anomaly labels.

## Incident response

If raw audio, archives, secrets, personal absolute paths, or unapproved model
artifacts are staged:

1. stop the commit;
2. identify the policy failure;
3. remove the staged artifact without deleting the only local copy;
4. strengthen the ignore rule or checker;
5. rerun repository tests;
6. record the incident if any prohibited content reached a remote.

## Day 2 acceptance

- storage roles are documented;
- raw and generated areas are ignored;
- a configuration-driven checker enforces the tracked-data boundary;
- deliberate forbidden-file tests pass;
- no archive or audio file is acquired;
- the issue tracker records the evidence.

## Day 4 acceptance

- one deterministic row exists per extracted file;
- file count and byte total reconcile with the acquisition receipt;
- path identity, content SHA-256, and archive lineage are distinct;
- unsupported filename semantics and parent lineage remain unknown;
- no audio decoding, duplicate interpretation, or split assignment occurs.
