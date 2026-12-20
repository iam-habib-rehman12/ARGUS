# Provenance Disposition — Day 7, Day 8, and Day 12 Builder-Module Evolution & Gate 6 Policy Separation

- **Disposition ID:** `provenance-day7-day8-day12-disposition-2026-12-16-v1`
- **Date:** 2026-12-16
- **Closes Open Finding:** `docs/audits/provenance_day7_day8_day12_builder_drift_2026_12_14_v1/finding.md`
- **Scope:** Read-only historical Git-object verification, publication of the deterministic `argus-leakage-guard-v2` report (`data/splits/mimii_due_pump_development_v2.leakage.json`), and reconciliation of `tests/test_repository_smoke.py` so historical receipts remain untouched while current v2 module hashes are verified independently.
- **Protected-Role Access:** Zero (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, and `final_target_test` untouched).

---

## 1. Disposition of Question 1 (Historical Day 7, Day 8, and Day 12 Receipts)

All five frozen historical evidence artifacts retain their exact original byte SHA-256 digests:

| Gate | Artifact | Preserved SHA-256 | Producing Git Commit | Module SHA-256 at Producing Commit | Current `HEAD` Module SHA-256 |
|---|---|---|---|---|---|
| **Day 7** | `data/splits/mimii_due_pump_primary_v1.leakage.json` | `a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5` | `9bf8ba592282da682cee970e99aff6ea0a7bc527` | `dd27ee6b2e44d970fd4695993cbc9292e42c18916243172afce917f864946aed` (`src/argus/data/leakage.py`) | `a2771e0aef4c51229b3785ee8230d746962bdbe9c5a220076ffe8504f7b62a03` |
| **Day 8** | `data/manifests/mimii_due_pump_waveform_smoke_v1.meta.json` (`csv`: `d0c2f8eb…`) | `a16bcf5bed617c2b38f6cd96bad0b171c752fdcd2338a57c03a46d15cea00072` | `9d06514965c4734dc1d3ccc189703f94ba33fea0` | `4a05a88cb7919b613a25c7d85fe980abec030a9e4d0b406e56b5577417cf81de` (`src/argus/audio/waveform.py`) | `f4060683965e2250ce1c0dc83d027b7ce89a49c3218f7055bf266d34658308e1` |
| **Day 12** | `results/baselines/day12_ocsvm_development_v1/report.json` (`scores`: `4ebb1675…`) | `e2044cc300e756567b1a1cee6e18a803dac2c38580ea7ebb7421e2bfa1f23f71` | `b70546b151264cb933da93cd817724ff1f6e8e11` | `6416b73cb140625e4c2e4423bcc967e8053c6e3d1f473b5dfaf58110daffccd4` (`src/argus/models/ocsvm.py`) | `5b5417f6034a68d4cde9878c28370e90548d3c9b598a66ef9f0f51bf81a6853e` |

### Exact Cause of Post-Freeze Module Evolution (Verified via `git diff`)

1. **`src/argus/data/leakage.py` (`9bf8ba59` $ightarrow$ `ecfa79ea`):** Hardened to enforce `argus-development-access-v2` (12 strictly source-only development operations, removing `normal_validation_source`, `reserved_target_adaptation_normal`, and final-test operations from runtime development permissions so a legacy v1 configuration cannot silently re-enable protected-role access).
2. **`src/argus/audio/waveform.py` (`9d065149` $ightarrow$ `ecfa79ea`):** Added four lines at the entry of `decode_verified_waveform` calling `validate_development_identity(recording, operation="development_cache_write")` before path resolution or PCM decoding; DSP math, scaling, and window bounds are 100% unchanged.
3. **`src/argus/models/ocsvm.py` (`b70546b1` $ightarrow$ `4df53fd6`):** Tightened `_git_state` from `git status --porcelain` to `git status --porcelain --untracked-files=all`; OCSVM feature scaling, RBF fitting, hyperparameter grid, and scoring math are 100% unchanged.

### Ruling on Historical Receipts

- **Historical receipts MUST NOT be edited or overwritten.** Rewriting frozen August receipts would falsify historical provenance and break the Day 14 reproducibility checkpoint (`configs/reproducibility/day14_checkpoint_v1.toml`).
- Instead, `tests/test_repository_smoke.py` now verifies **both**:
  1. that each historical receipt's recorded `builder.module_sha256` matches the exact LF-normalized source stored in Git history at its producing commit (`git show <commit>:<module_path>`), and
  2. that the active `argus-leakage-guard-v2` report (`data/splits/mimii_due_pump_development_v2.leakage.json`) matches `build_leakage_report()` from the current `src/argus/data/leakage.py` byte-for-byte.

---

## 2. Disposition of Question 2 (Development Sealing vs. Gate 6 Final-Evaluation Authorization Path)

- **Ruling:** The exclusion of `frozen_source_metric_reporting` and `frozen_target_metric_reporting` from `src/argus/data/leakage.py` (`argus-development-access-v2`) is **intended development-time sealing** (`docs/development_access_policy_v2.md:20-25`, `tests/leakage/test_leakage_guard.py:383`).
- Development code must remain incapable of authorizing final-partition access even if handed a legacy `v1` config or an authorization file.
- Single-shot final evaluation at `PSD-G6` is governed exclusively through the separate, dedicated policy declaration `configs/leakage/mimii_due_pump_final_v1.toml` (`argus-final-evaluation-access-v1`) and enforced at runtime by `src/argus/governance/final_evaluation_gate.py`, which requires:
  1. a preserved Day 7 `argus-leakage-guard-v1` historical artifact (`mimii_due_pump_primary_v1.leakage.json`);
  2. a passing `argus-leakage-guard-v2` active development report (`mimii_due_pump_development_v2.leakage.json`, SHA-256 `903d1da1634bc6da8a689fe26984c928af7f83910d1766d0d7365c320eae7907`) recording `final_access_operations: []`; and
  3. a written supervisor/institutional `authorization.json` bound by SHA-256 to `docs/final_evaluation_protocol.md` and a clean producing Git commit.
