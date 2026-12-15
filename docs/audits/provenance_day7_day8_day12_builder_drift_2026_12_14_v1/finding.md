# Provenance finding — Day 7/8/12 builder-module drift and the Day 7 report non-reproducibility

- Date: 2026-12-14 (Asia/Karachi)
- Status: **OPEN FINDING.** Not a repair, not an acceptance, not an approval.
- Observed at commit: `af327da` (branch `main`)
- Scope: read-only inspection of committed receipts, module bytes, configuration bytes, Git history and an in-memory replay that wrote no file and read no audio, manifest, split row, cache or checkpoint. No protected role was accessed.

## 1. Correction to an earlier statement in this review thread

During the analysis that produced this finding I asserted that
`configs/leakage/mimii_due_pump_primary_v1.toml` had been "edited in place to
point at the v2 development policy". **That was wrong and is withdrawn.**

`git diff 9bf8ba5 HEAD` on that file is empty: it is byte-identical to the
version introduced in its only commit. The v2 substitution is performed in
`src/argus/data/leakage.py`, not by editing the v1 configuration. The
substantive findings below are unaffected, but the earlier characterisation of
the mechanism was incorrect.

## 2. What was observed

### 2.1 Builder-module drift (three receipts)

| Receipt | Module | Recorded `module_sha256` | Current | First drifted in |
|---|---|---|---|---|
| `data/splits/mimii_due_pump_primary_v1.leakage.json` (Day 7) | `src/argus/data/leakage.py` | `dd27ee6b…946aed` | `a2771e0a…62a03` | `ecfa79e` |
| `data/manifests/mimii_due_pump_waveform_smoke_v1.meta.json` (Day 8) | `src/argus/audio/waveform.py` | `4a05a88c…f81de` | `f4060683…8308e1` | `ecfa79e` |
| `results/baselines/day12_ocsvm_development_v1/report.json` (Day 12) | `src/argus/models/ocsvm.py` | `6416b73c…ffccd4` | `5b5417f6…a6853e` | `4df53fd` |

The corresponding configuration hashes still match in the Day 7 and Day 8 receipts, so drift is confined to the module sources.

### 2.2 The Day 7 report does not reproduce (semantic, not cosmetic)

An in-memory `build_leakage_report()` against the committed v1 configuration and committed metadata produced:

```
rebuilt report sha : 0875b0762a4b6ac6c0856ee100118816ca87055de678a8c67933967bf3613550
frozen file sha    : a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5
```

Field-level differences:

| Field | Frozen | Rebuilt |
|---|---|---|
| `builder.module_sha256` | `dd27ee6b…` | `a2771e0a…` |
| `operation_policy.development_policy_id` | absent | `argus-development-access-v2` |
| `operation_policy.operation_count` | 18 | 12 |
| `operation_policy.final_access_operations` | `[frozen_source_metric_reporting, frozen_target_metric_reporting]` | `[]` |
| `operation_policy.matrix_sha256` | `fd42dd95…` | `a8a0b6ec…` |
| `check_results[5].evidence_count` | 18 | 12 |

The frozen report describes an 18-operation permission matrix. The current code
produces a 12-operation matrix. The difference is the development-policy
substitution, not formatting.

### 2.3 Mechanism

`load_leakage_spec()` validates the configured operations against
`EXPECTED_OPERATIONS` (18 entries) and then **discards** them, returning a
matrix rebuilt from the hardcoded `DEVELOPMENT_OPERATIONS` (12 entries) with
`permits_final_access` forced to `False`:

- `src/argus/data/leakage.py:386-389` — the returned `operation_policies`.
- `src/argus/data/leakage.py:28` — `DEVELOPMENT_POLICY_ID = "argus-development-access-v2"`.
- `src/argus/data/leakage.py:150-151` — `authorize_operation` rejects any operation not in `DEVELOPMENT_OPERATIONS`.

## 3. Consequence for Gate 6

Both final-access operations are **defined** (`leakage.py:111,116`) and
**declared** in the v1 configuration (`[operations.frozen_source_metric_reporting]`,
`[operations.frozen_target_metric_reporting]`), but they are absent from the
effective runtime matrix. Direct probe:

```
operation: frozen_source_metric_reporting
  in EXPECTED_OPERATIONS   : True
  in DEVELOPMENT_OPERATIONS: False
  authorize_operation      : REJECTED -> Unknown or forbidden development operation
```

The same rejection occurs for `frozen_target_metric_reporting`.

**No committed configuration anywhere in `configs/` declares a final-access
policy that the current code would accept.** A repository search for
final/gate6/reporting configuration returns nothing.

## 4. Is this a defect or intended design?

Both readings are consistent with the inspected evidence, and this finding does
**not** choose between them:

- **Intended:** `docs/development_access_policy_v2.md:20-25` states that all four
  protected roles are rejected during development and that "a final-authorization
  file cannot restore access". `tests/leakage/test_leakage_guard.py:383`
  (`test_final_reporting_is_disabled_during_development_even_with_authorization`)
  asserts exactly this. Under this reading the v2 matrix is correct, and a
  separate, not-yet-written final-evaluation policy is required at Gate 6.
- **Incidental:** the substitution also removed the two reporting operations from
  the *report contract*, so a leakage report can no longer describe the final
  reporting path at all. The frozen Day 7 report does describe it.

What is **not** ambiguous: the accepted Day 7 artifact cannot be regenerated
from current code, and the repository contains no executable path by which
`PSD-G6` final reporting could be authorised. Whether that is a missing file or
a correct development-time prohibition is a governance decision, not something
this review may infer.

## 5. What is not affected

All five pinned evidence artifacts re-hashed at `af327da` and matched exactly:
`a9654781…` (Day 7 report), `d0c2f8eb…` (Day 8 window CSV), `a16bcf5b…`
(Day 8 metadata), `e2044cc3…` (Day 12 report), `4ebb1675…` (Day 12 scores).
The measured outputs are unchanged. The drift concerns the reported identity of
the producing code and the permission matrix, not the results.

## 6. What was done

Two mechanical defects blocking the suite were repaired; no receipt was touched:

- `configs/experiments/b5_development_preflight_v1.toml` gained six source
  entries added after it was written (`b5_knn_runtime.py`, `b5_cosine_knn.py`,
  `panns_projection.py`, `panns_section_adaptation.py`,
  `panns_section_adaptation_run.py`, `panns_source_comparison.py`).
- `tests/models/test_edge_profiling.py::test_zero_disk_artifacts_produced` scanned
  the whole workspace and counted 1,599 `.onnx` fixtures inside gitignored
  `onnx` package test data. The assertion was preserved; its scope was narrowed
  to project-controlled paths.

**No recorded hash in any receipt was altered. No configuration in `configs/leakage/` was altered.**

## 7. Consequence for test status

Three `tests/test_repository_smoke.py` frozen-receipt checks remain failing and
are expected to fail. They correctly report a real, unresolved condition.

Suite state after the two repairs: **1954 passed, 3 failed.** The three failures
are precisely these checks.

**They must not be silenced** by editing receipts, relaxing assertions or
regenerating artifacts.

## 8. Required next action

A separate, explicitly scoped disposition is needed for **two distinct**
questions:

1. **Historical reproduction:** perform an unchanged replay of the Day 7/8/12
   builders from a committed checkout and record whether artifact hashes
   reproduce, then attach the result as a new attributable amendment; or record
   that those receipts remain historical descriptive evidence only, with the
   module-identity limitation stated wherever they are cited.
2. **Final-evaluation authorisation path:** record whether the absence of any
   code-acceptable final-access operation is intended development-time sealing
   (in which case Gate 6 requires a separately versioned final policy and a
   reviewed definition of that file), or an unintended loss of the reporting
   path. This must be settled before any `PSD-G6` preparation, because a final
   test cannot be sealed under a policy that cannot express its authorisation.

Neither question grants data access. Both remain `OPEN` until recorded.

## 9. Observation limits

- Only committed source, configuration, receipts, tests and Git metadata were read.
- No replay wrote a file; the Day 7 replay was in-memory and compared bytes only.
- No model was trained or scored; no audio, manifest row, cache or checkpoint was opened.
- Behavioural equivalence of the `ecfa79e` and `4df53fd` module changes was **not** established.
- `md5`/size or `git show` inspection was used for history; no external source was consulted.
