# Day 33 review — frozen split lineage gate

- Date: 2026-10-03 (Asia/Karachi)
- Gate: accepted as a split-evidence and documentation audit
- Scope: no model training, audio decoding, augmentation, or final-test access

## Question → experiment → evidence → conclusion

**Question.** What does the frozen pump split actually establish about
recording isolation, and does the directory documentation say so accurately?

**Audit.** Reconciled the tracked split metadata and leakage report, then
checked that documentation matches their scope. The frozen CSV SHA-256 is
`80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`; metadata
SHA-256 is
`e26c0a273c20b1e8d9369a68d08ab58a2ab1eda46d9cb65ba77e6627ae20369`.

The split contains 4,209 rows with 4,209 unique recording IDs, file hashes,
and paths. Its role counts are 2,700 source-normal training, 120 source model
selection, 120 source threshold calibration, 300 source normal validation, 9
reserved target adaptation, 360 final source test, and 600 final target test.
The leakage report passes recording-ID, file-hash, role-inheritance, and
operation-policy checks. It finds zero known lineage rows/groups and marks
parent-lineage separation `not_evaluable_all_lineage_unknown`.

The audit exposed stale text in `data/splits/README.md` claiming that no split
exists. That documentation was corrected, and a regression assertion was
added to the repository smoke tests.

**Conclusion.** The evidence supports exclusive assignments by recording ID
and byte identity, not parent-session independence or verified physical
machine separation. Different hashes do not rule out excerpts or re-encoded
copies. Preserve v1 unchanged and keep that limitation attached to all future
results. This audit does not authorize target/final access or a real-noise
claim; any next source-development experiment must use only its authorized
training/development roles and describe the record-level limitation.

## Acceptance checks

- [x] Frozen split and metadata identities match their pinned hashes.
- [x] All 4,209 recording IDs, paths, and file hashes are unique.
- [x] Role totals reconcile to 4,209; 960 final-test recordings remain protected.
- [x] Unknown parent/session lineage is reported as not evaluable, not inferred.
- [x] Stale split-directory documentation is corrected and regression-tested.
- [x] No split, manifest, dataset audio, model, threshold, or metric was changed.

## Checks run

- `python -m unittest discover -s tests/leakage -p test_leakage_guard.py -v`: 15 passed.
- `python -m unittest discover -s tests -p test_repository_smoke.py -v`: 34 passed.
- `scripts/check_repository.py`: PASS; 339 tracked/untracked candidate paths checked.
- `python -m json.tool project/issues.json`: PASS.
- `git diff --check`: PASS.

## Next gate

Before a real-data augmentation comparison, freeze its source-only roles,
augmentation conditions, aggregation, score/threshold policy, seeds, and
synthetic-noise claim limits in a separate experiment configuration. Do not
inspect either final-test role during that work.
