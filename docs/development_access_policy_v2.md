# Development access policy v2

Implemented on 2026-11-14 against baseline commit `b8e32c7`. This repairs the
shared development boundary identified in the preceding project review.
It is software implementation and verification, not a research experiment.

The controlling instructions are `AGENTS.md`. The versioned configuration is
`configs/leakage/mimii_due_pump_development_v2.toml`, with runtime identity
`argus-development-access-v2`.

| Operation | Permitted machine recording role | Condition |
|---|---|---|
| Model, feature transform, normalizer and reference fitting | `model_train_source_normal` | Normal only |
| Training augmentation input | `model_train_source_normal` | Normal only |
| Model comparison and model/feature selection | `model_selection_source` | Normal or anomaly; no model/transform/reference fitting |
| Training diagnostics | Training or selection source | Training normals only; selection retains both labels |
| Threshold fitting and threshold diagnostics | `threshold_calibration_source` | Normal only |
| Development derivative/cache validation | Training, selection or calibration source | Training normals only; scored calibration anomalies cannot fit a threshold |

All four protected roles are rejected: `normal_validation_source`,
`reserved_target_adaptation_normal`, `final_source_test`, and
`final_target_test`. A target-assisted protocol string or a final-authorization
file cannot restore access. Early stopping and supervised threshold fitting
are disabled by this development policy. No alternative stopping cohort or
new threshold recipe is introduced.

## Enforcement and historical compatibility

`load_leakage_spec` validates either the exact historical v1 configuration or
the new v2 configuration, then supplies the current development matrix.
`authorize_operation` independently checks this matrix at use time, rejects
in-memory permission changes, verifies index identity and source domain, and
enforces normal-only training. The v1 policy file remains byte-identical to
the baseline. Its declarations describe the historical configuration;
they are no longer effective runtime permissions. New operation receipts and
leakage reports identify the effective development policy.
The v2 configuration writes to a separately versioned leakage-report path.

`decode_verified_waveform` checks role, domain and training condition before
consulting audit fields, resolving a path, hashing bytes or opening a WAV.
Derivative validation retains parent IDs, SHA-256, access class, lineage and
integer sample bounds. B5 retains its five-window coverage, out-of-parent
bounds, clean-feature hashes and cohort overlap checks.

The prospective B5 contract now binds v2. Both training paths authorize model
and normalizer fitting; augmented training also authorizes augmentation input.
Reference and threshold fitting recheck the shared policy. Generated machine
cohorts pass lineage validation before any WAV decoding. Updated prospective
B5 configuration hashes reflect this source change. Historical results,
experiment records, the legacy Day 37 recipe and the original split are
preserved.

## Source, environment and producing-commit preflight

`configs/experiments/b5_development_preflight_v1.toml` binds every Python file
under `src/argus`, the four prospective B5 configurations, their model/feature/
policy configurations, their CLIs, `AGENTS.md`, `pyproject.toml` and all three
dependency locks. It binds recovered Python 3.12.10 and installed package
versions. Its own bytes are included in the returned source receipt. Missing
or extra package source files, changed hashes, scope drift, environment
mismatch and a requested producing-commit mismatch reject the preflight.
Source files under `src/argus/data` are implementation code; the repository's
top-level `data`, `results` and `outputs` remain unopened.

The generated augmentation bridge runs this preflight before fixture creation
and includes the receipt in synthetic output. Software checks can run from a
dirty development checkout; the receipt records the actual dirty state and
every source/configuration absent from or different from HEAD. It never
attributes uncommitted source to the baseline producing commit.

`--require-committed` requires a clean workspace and all bound inputs to match
the observed full HEAD commit. Text comparison accounts for Git's Windows
newline conversion; pinned working-file hashes remain byte-level hashes.
`--expected-commit` optionally pins the caller's expected HEAD. This is a source
preflight, not a committed-builder replay or Gate 0 verification. It does not
hold a filesystem lock during subsequent execution, archive the Python
executable, audit dataset lineage, settle noise-access staging or grant any
real-data query budget. Real-data execution remains disabled; its query
allowance remains zero.

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/preflight_matched_reference_b5.py
# Use only after the implementation is committed in a clean checkout:
& .\.venv-recovery\Scripts\python.exe -B scripts/preflight_matched_reference_b5.py --require-committed
```

## Verification

Regression tests use generated identities, matrices, WAVs and a separate
temporary Git repository. They exercise every protected role against every
historical/current operation, fitting-role exclusion, normal-only training
and calibration, derivative inheritance, decoder rejection before I/O,
configuration/in-memory policy tampering, and source/environment/commit
failures before fixture generation. Existing paired B5 tests verify the
unchanged fixed training recipe, matched clean references, scoring and
normal-only thresholds using generated fixtures.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/leakage/test_development_access.py tests/models/test_matched_reference_preflight.py tests/models/test_matched_reference_b5.py tests/models/test_matched_reference_comparison.py tests/models/test_matched_reference_training.py tests/models/test_matched_reference_augmentation.py tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short --junitxml=tmp/development-access-v2/junit-final.xml
```

The final run on 2026-11-14 passed **311 tests** in **100.44 seconds**, with zero
failures, errors or skips. The source-only preflight verified 72 pinned inputs.
The checkout remained dirty and the implementation was not attributed to the
baseline producing commit. The measured receipt is
`docs/environment/development_access_v2_verification_2026_11_14.json`.
These checks establish software behavior only. They do not establish
historical absence of leakage, augmentation benefit or model accuracy. The
next research implementation remains the noisy-selection evaluator and frozen
uncertainty/admission contract; this change does not make those decisions.
