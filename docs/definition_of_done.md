# Argus definition of done

- Owner: Habib
- Execution model: solo
- Version: 1.0
- Accepted: 2026-08-17

## Any task is done only when

1. The charter or issue tracker identifies its scope and acceptance condition.
2. The required artifact exists at a stable repository path.
3. Automated tests pass where the task is testable.
4. At least one negative or failure-path check exists for validity-critical code.
5. Assumptions, unknowns, failures, and exclusions are documented.
6. The artifact records relevant source, configuration, and version provenance.
7. The diff has been reviewed in a separate pass from implementation.
8. The work is committed and the working tree is clean.
9. The issue tracker records the evidence and resulting status.

## Research experiment is done only when

- the question, hypothesis, and single changed factor are declared;
- dataset, manifest, split, preprocessing, and configuration hashes are saved;
- seed and Git commit are saved;
- model fitting, normalization, augmentation, hyperparameter, and threshold data
  roles are explicit;
- per-recording scores are retained;
- source and target metrics are reported separately;
- final-test access is recorded;
- failures and negative results are preserved;
- a clean rerun reproduces the result within a declared tolerance.

## Solo review protocol

Habib implements and owns every component. No implementation task waits for a
teammate. For high-risk split, leakage, metric, final-test, and deployment
decisions, completion additionally requires:

1. automated invariants and deliberately contaminated fixtures;
2. a time-separated self-audit using saved artifacts rather than memory;
3. a Codex review record;
4. supervisor review at the gates required by charter section 22.

Self-review must never be labelled independent reproduction.

## Day 1 is done when

- charter v1.0 is committed with a matching SHA-256;
- the decision log exists;
- `essential`, `research`, `product`, and `stretch` labels exist in the issue
  tracker;
- this definition of done is accepted by the solo owner;
- smoke tests pass;
- the Day 1 commit leaves a clean working tree.

## Day 3 dataset acquisition is done when

- available storage is measured before acquisition;
- the official source object, exact size, and published checksum are pinned;
- the final archive exists only after exact size and published MD5 pass;
- a local SHA-256 is recorded;
- ZIP safety, CRC, staged extraction, file count, and byte total checks pass;
- a portable archive-level receipt exists without personal absolute paths;
- raw archive and audio bytes remain untracked;
- failure-path tests pass and acquisition incidents are documented;
- no recording manifest, split, preprocessing, or model work is claimed.

## Day 4 per-recording manifest is done when

- exactly one row exists for every file recorded by the Day 3 receipt;
- total represented file bytes equal the receipt's extracted byte total;
- every row has a stable path ID, relative path, raw filename, byte size,
  content SHA-256, and archive SHA-256 lineage;
- official core filename fields are validated and unsupported semantics remain
  raw text or `unknown`;
- relative paths and stable file IDs are unique and deterministic;
- a second complete build produces an identical CSV SHA-256;
- the portable metadata record pins builder/config hashes and scope guards;
- negative tests reject malformed names, path/domain conflicts, receipt
  mismatches, and archive-lineage mismatches;
- no audio decode, duplicate interpretation, split, preprocessing, or model
  work is claimed.
