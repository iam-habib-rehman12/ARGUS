# B5 paired synthetic training parity

The [training bridge](../src/argus/models/matched_reference_training.py)
connects the existing B5 streaming trainer to the
[three-cohort matched-reference controller](matched_reference_comparison_smoke.md).
It tests that supplying identical clean training windows through the trainer's
epoch-feature hook produces the same trained encoder as its clean-cache path.
This identity-provider check precedes any augmentation integration.

Both arms use the same generated training parents, window order, section
labels, seed, architecture and optimizer recipe. The check carries forward
the existing three seeds (`22082026`, `22082027`, `22082028`), 12 fixed epochs
and batch size 64 without searching or overriding settings. Training targets
are the three section identities; no anomaly fixture is used for fitting.
Calibration and selection stay separate and do not participate in training.

## Implemented boundary

1. Validate all three cohort roles, feature/lineage snapshots and every
   pairwise parent-ID, byte-hash and known-lineage intersection before fitting
   normalization or calling the optimizer.
2. Fit a clean-training spectral normalizer with the matched-reference
   component's existing population-statistics routine. Both training arms
   receive this exact object with read-only mean and scale arrays. The
   reference controller later rederives statistics from the same clean matrix;
   their hashes must exactly match the training statistics. This synthetic
   in-memory check does not audit a historical streaming cache calculation.
3. Train the control through the unchanged cache path. Train the second arm
   through an identity hook that returns the same clean training matrix once
   per epoch in the same order. Record the epoch index, training role,
   feature/lineage hashes, window count and absence of augmentation.
4. Revalidate cohort, normalizer and ordered section-label/index state at the
   hook and after each epoch. Labels stay writable for the unchanged trainer's
   NumPy-to-Torch conversion; their hash must remain fixed.
   Require all 12 hook calls and finite, complete losses and model state.
   Both trained encoders must differ from the shared initial state and have
   identical learned-array, model and loss fingerprints. Divergence rejects
   the run before reference fitting or scoring.
5. Run paired clean reference fitting, normal-only calibration and selection
   scoring through the existing controller. Require identical reference
   hashes, calibration records, thresholds and selection records, preserving
   distinct arm identities. Restore Torch's CPU random state, thread count and
   deterministic/warning settings after success or an exception.

The [new configuration](../configs/experiments/b5_matched_reference_training_parity_v1.toml)
pins the comparison configuration/component and the existing encoder/trainer
source bytes. Its predecessor configuration supplies the reference-contract
and component bindings, which in turn pin model and leakage policies. The
loader rejects scope, seed, recipe and source drift. Configuration paths
resolving beneath repository `data/`, `results/` or `outputs/`, and non-TOML
paths, are rejected before reading bytes. The
[CLI](../scripts/run_matched_reference_training_parity.py) accepts only
`--config`, with no dataset or checkpoint argument.

## Reproduce the focused checks

Use the [recovered pinned environment](development_test_environment.md) from
the repository root:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = Join-Path (Get-Location).Path 'tmp/matched-reference-training-parity-v1/temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/models/test_matched_reference_training.py tests/models/test_matched_reference_comparison.py tests/models/test_matched_reference_b5.py tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short -W error
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_training_parity.py
```

The [training tests](../tests/models/test_matched_reference_training.py)
cover optimizer preflight, protected input rejection, shared training
normalizer/order/seed, cohort and normalizer mutation, incomplete or duplicate
epochs, divergent model state, reference-normalizer mismatch, exception-state
restoration, configuration boundaries, CLI arguments and a repeated full
three-seed B5 smoke. These are ordinary synthetic checks, not gate verification
or committed-builder replay.

The JSON receipt contains generated cohort/window lineage, both arms' loss
curves and model/learned-array/reference hashes, normal-only thresholds and
paired synthetic selection scores. It contains no serialized model or real
dataset result. Fixture counts remain 3/15 training parents/windows, 3/15
calibration and 6/30 selection. Parent bytes are identifier strings, features
are generated float32 matrices, and sample-count/feature-binding evidence has
the predecessor's upstream-evidence limitations. Known fixture session
identities do not establish physical-machine or real-session isolation.

This check trains synthetic encoders and evaluates software parity only.
It performs no waveform transform or noise mixing and supplies no evidence
of augmentation benefit, ROC-AUC/pAUC improvement or hardware performance.
Real-data execution remains disabled; all four protected roles and the zero
data-query allowance remain unchanged. It does not freeze the
[D4 research design](audits/d4_research_disposition_2026_11_10_v1/review.md)
or accept Gate 0. A later augmentation bridge still needs verified parent/window
order and provider provenance; this identity hook does not admit augmented or
arbitrary caller-supplied feature providers.

## Observed verification

On 2026-11-10 the final focused run passed **104 tests**, including 16 new
training-bridge tests and all 88 predecessor/regression tests, with zero
failures, errors or skips. Warnings were treated as errors with `-W error`.
Pytest reported 1321.84 seconds; the JUnit suite records 1321.569 seconds.
The earlier 103-test run and its read-only-label warning remain preserved as
intermediate evidence rather than being presented as the final check.

The final standalone CLI exited with code 0 in 24.79 seconds and completed
three paired checks, each with two 12-epoch arms. Exact training and scoring
parity passed for every seed. The full integration test also repeated all
three pairs and required exact receipt equality and restored CPU random state.
These timings are observations on this workstation, not edge measurements.

The baseline checkpoint was
`86afbabf57fdb5a979b45e104944fe5137d5ca10`. The five new source/configuration/
test/document files and two README updates were uncommitted at verification;
the checkout was dirty. Historical source, configurations, evidence documents
and earlier receipts remain unchanged. These bindings identify tested
working-copy bytes, not attribution to the baseline commit or gate acceptance.

```json
{
  "captured_utc": "2026-11-10T13:36:02.4863036Z",
  "tests": 104,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "warnings_as_errors": true,
  "pytest_reported_seconds": 1321.84,
  "junit_suite_seconds": 1321.569,
  "junit_path": "tmp/matched-reference-training-parity-v1/junit-final.xml",
  "junit_sha256": "a6f5f323d2bd73f1511f5c77dcd5a25a092e455d54efe243e28e0452e90130e0",
  "smoke_path": "tmp/matched-reference-training-parity-v1/smoke-final.json",
  "smoke_sha256": "ee50bc92da2285008196de5bd0e26898b2ce9254cbdd5ff4d46ade19977f4283",
  "source_bindings": [
    {"path": "src/argus/models/matched_reference_training.py", "sha256": "1b162cab0bd5a0c53918aefad4e95d9a80d7264778699257d49f7b0add2eb421"},
    {"path": "tests/models/test_matched_reference_training.py", "sha256": "931cff878b4bb258ab0f582a098d1c5a7afaf9220da90b306d871ce6a8b68cf8"},
    {"path": "configs/experiments/b5_matched_reference_training_parity_v1.toml", "sha256": "1ad0524b3b9173d1cee76a4e45b2c76b8366714c0c0adb43d7c6f4b7545868cf"},
    {"path": "scripts/run_matched_reference_training_parity.py", "sha256": "cdfcc4636f4ccccc5899e53dba2511b550f0c0093d819ab66424b6954dcf355c"}
  ]
}
```

The receipts are ignored scratch artifacts. Canonical smoke bytes use sorted,
two-space-indented JSON with non-finite values forbidden, a single newline
and UTF-8 encoding. `junit-v1.xml` and `smoke-v1.json` are preserved separately;
use fresh filenames for future captures. Source-only repository-policy checks
inspect candidate paths and source configuration, without reading manifest or
split contents. Syntax, documentation links and the recorded source/evidence
hashes are also checked. This verification does not run the data-dependent
full suite or a committed replay.
