# B5 three-cohort synthetic comparison

The [controller](../src/argus/models/matched_reference_comparison.py) composes
the [matched-clean-reference component](matched_reference_b5_contract.md)
into a paired fit/calibrate/score sequence. It closes the gap where separately
validated calibration and selection batches could share a parent recording.
Every cohort is checked before reference fitting, including the selection
cohort, and every pair must have disjoint parent IDs, byte-level SHA-256
identities and known recording lineages.

The [versioned smoke configuration](../configs/experiments/b5_matched_reference_comparison_smoke_v1.toml)
pins the predecessor component and contract hashes. It admits synthetic-only
execution with encoder training disabled. The
[CLI](../scripts/run_matched_reference_comparison_smoke.py) accepts only a
configuration argument; it has no dataset or checkpoint input. Non-TOML
configuration paths and paths resolving within repository `data/`, `results/`
or `outputs/` are rejected before reading their bytes.

## Execution sequence

1. Derive cohort identity from lineage rows, reconcile the declared identity
   indexes and verify role, clean-input and feature/metadata snapshots.
   Training and calibration must contain source normals only. Selection may
   contain synthetic normal and anomaly fixtures. Protected roles fail before
   feature access. Reject all pairwise recording overlap before fitting.
2. Fit one shared input normaliser and each encoder's own section-specific
   clean-training reference. Score clean calibration windows through the
   frozen references, then recheck all cohort bindings before fitting each
   arm's normal-only threshold.
3. Score clean selection windows using the same frozen normaliser, encoders
   and references. Average five window scores per recording with `mean:none`.
   Recheck cohort and model/reference state before returning the comparison.
4. Print JSON containing both thresholds and paired selection scores,
   full window lineage, feature/model/reference hashes and explicit synthetic
   scope flags.

The generated fixture inventory is:

| Cohort | Role | Synthetic parents | Synthetic windows |
|---|---|---:|---:|
| Training | `model_train_source_normal` | 3 | 15 |
| Calibration | `threshold_calibration_source` | 3 | 15 |
| Selection | `model_selection_source` | 6 | 30 |

These counts describe generated software fixtures. Their parent bytes are
identifier strings, not audio; features are generated float32 matrices. Parent
sample counts and expected clean-feature hashes retain the predecessor's
upstream-evidence limitations. Unknown physical/session lineage remains
unknown and cannot establish session isolation. The smoke uses configured B5
encoders with deterministic random initialisation and performs no training.

## Run the bounded checks

From the repository root, use the
[recovered development environment](development_test_environment.md):

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = Join-Path (Get-Location).Path 'tmp/matched-reference-comparison-v1/temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/models/test_matched_reference_comparison.py tests/models/test_matched_reference_b5.py tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_comparison_smoke.py
```

The [15 controller tests](../tests/models/test_matched_reference_comparison.py)
include ordering, overlap/alias rejection before fitting, identity-index
tampering, protected roles, mutation before threshold fitting, configuration
scope rejection and repeatable full B5 smoke receipts. The other three modules
retain the 73 predecessor and repair regression tests. These are focused
synthetic checks, not a full-suite run, gate verification or committed replay.

## Observed verification

On 2026-11-10, **88 tests passed in 42.71 seconds**, with zero failures, errors
or skips. The separate CLI smoke exited with code 0 and returned
`SYNTHETIC_CHECK_COMPLETED`, two arms and six selection recording scores per
arm. Its canonical JSON hash matches the earlier smoke capture exactly.
Canonical bytes use `json.dumps(..., indent=2, sort_keys=True, allow_nan=False)`
plus a single newline encoded as UTF-8.

The baseline Git checkpoint was
`7a98b99cd38709357fca2011536c3a3b2d4031a5`. The new implementation files were
uncommitted and the checkout was dirty. The following bindings identify the
tested working-copy source snapshot, not files attributed to that commit.

```json
{
  "captured_utc": "2026-11-10T12:47:48.5203499Z",
  "tests": 88,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "pytest_seconds": 42.711,
  "junit_path": "tmp/matched-reference-comparison-v1/junit-final.xml",
  "junit_sha256": "e38e4bc742db06e907a633234f34237eca36e539d8dfae05d8a59b6b1fc53d5d",
  "smoke_path": "tmp/matched-reference-comparison-v1/smoke-final.json",
  "smoke_sha256": "0906ae8bd51ccd0826ef31d72912317bd9484a4f5050d8bdfdcfcc020e22b3b8",
  "source_bindings": [
    {"path": "src/argus/models/matched_reference_comparison.py", "sha256": "dab64f1595ceefad9da6d1bae49e748afce3bd08a3b5611abf8ddab7f0e6f5a9"},
    {"path": "tests/models/test_matched_reference_comparison.py", "sha256": "63008d20abc13e5c35dada6033577919953554ba33ea2267e863577e1923a78d"},
    {"path": "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml", "sha256": "a622d81d64613b1e9e0ef6f81b7fcf4c6c30cc3e0b04733d8164ce6dccf83041"},
    {"path": "scripts/run_matched_reference_comparison_smoke.py", "sha256": "be41a2fd499f81fcf533a0b1f6792965ef0c483998efc5a605b0b61992feb3f5"}
  ]
}
```

JUnit and smoke JSON are ignored scratch evidence; their recorded hashes are
retained here. Earlier `junit.xml` and `smoke-receipt.json` remain preserved.
Use new filenames when capturing future receipts so prior evidence survives.
The predecessor's documentation and recorded source hashes remain unchanged.

This check measures software behavior only. It does not calculate research
ROC-AUC/pAUC, infer noise benefit, measure hardware, access real datasets,
train encoders, accept Gate 0 or freeze the scientific protocol. The
[D4 disposition](audits/d4_research_disposition_2026_11_10_v1/review.md)
records the user's co-primary metric choice; remaining design and uncertainty
choices are pending. Data-query allowance remains zero, all four protected
roles stay sealed, and real-data execution remains disabled.
