# B5 matched-clean-reference software contract

The verification below is historical. On 2026-11-14 the prospective contract
was rebound to the shared v2 development policy, with additional authorization
checks at fitting boundaries. See [development access v2](development_access_policy_v2.md)
for the current configuration bindings, source preflight and measured tests.

The new [component](../src/argus/models/matched_reference_b5.py) implements the
reference-fitting, clean scoring and normal-only calibration part of the D4
proposal. It accepts generated in-memory fixtures under the separately scoped
implementation request. It does not start a research experiment or change the
legacy Day 37 producer, its configuration or historical outputs.

The [configuration](../configs/experiments/b5_matched_reference_contract_v1.toml)
pins the existing model and leakage-policy configuration hashes, uses the
configured `198 x 64` input and 128-dimensional B5 embedding, and permits only
`synthetic_contract_only` mode. Attempts to enable real-data execution or change
the reference-fitting unit, aggregation or score-standardisation policy fail.
The loader reads source policies; their declared split paths remain unopened.

## Implemented boundary

1. `validate_clean_window_batch` verifies each supplied synthetic parent's
   byte-level SHA-256 and reconciles its role, section, domain, condition,
   access class and recording lineage with every window. It calls the existing
   `development_cache_write` guard before inspecting features. All parents need
   five unique window indices, integer two-second sample bounds and an end
   within the supplied parent sample count. Protected roles and training
   anomalies are rejected before feature or parent-byte processing.
2. The batch verifies a separately supplied clean-feature hash and keeps its
   own read-only feature and metadata snapshots. Augmented-input provenance is
   rejected. Parent hashes and window bounds remain attached to the output
   lineage; later snapshot changes are rejected.
3. `fit_matched_clean_references` fits one shared input normaliser from the clean
   training windows, then embeds that exact cohort through each arm's own
   encoder with `eval()` and `no_grad()`. Both arms fit separate section-specific
   Ledoit-Wolf references over individual window embeddings. Shared encoder
   parameter storage is rejected; covariance and centres are never borrowed
   from the other arm. Encoder and reference identities are captured in memory.
4. `score_matched_clean_windows` uses each arm's own frozen reference and the
   same clean development windows. It averages exactly five squared Mahalanobis
   window distances per recording using `mean:none`. It rejects training/scoring
   parent-ID, byte-hash or known-session overlap and checks model, normaliser,
   reference and input state before and after inference. Rows retain arm,
   reference, parent and input-condition identities and unrounded scores.
5. `fit_matched_normal_thresholds` validates both arms' identical calibration
   parent memberships and normal labels, checks the frozen state again, then
   calls the existing conservative normal-only threshold fitter independently
   for each arm at calibration maximum FPR 0.10. Calibration cannot refit a
   reference or score standardiser. Separate numerical thresholds are retained;
   their equality or difference is not an acceptance criterion.

Torch's thread and deterministic/warning settings are restored after inference,
including on rejected runs. This component performs no optimiser step.

## Evidence and limits

The [tests](../tests/models/test_matched_reference_b5.py) use generated float32
matrices, explicit `synthetic:` parent IDs and fixture byte strings. These are
software witnesses, not machine recordings, anomaly labels or performance
results. The full configured B5 integration witness uses deterministic
random-initialised encoders without training and verifies finite fit/score/
calibration behavior only.

The supplied parent sample counts and expected clean-feature hash are upstream
evidence. This module does not decode parent bytes, verify their decoded sample
count, or reproduce the waveform-to-log-mel transform. A `synthetic:` ID is a
scope declaration, not proof that arbitrary caller-supplied content is
synthetic. Consequently this in-memory boundary is not a real-data admission
mechanism or a substitute for an authorised cache/lineage audit. Unknown
physical-machine/session identity remains unknown. A future driver must also
reconcile calibration and selection cohorts across separately supplied batches.

The component has no dataset loader, augmented-feature provider, training
driver, SNR evaluation loop, artifact writer, bootstrap procedure or research
success rule. The D4 estimand, margins, uncertainty and D5 admission/query
decisions remain unresolved. This source implementation does not freeze those
choices, pass Gate 0, authorise fitting on real data or grant commit permission.
A future training driver must use the same clean-training input normaliser for
encoder fitting and reference extraction; this fixture component does not
authenticate the training history of caller-supplied encoders.
The legacy `provider(12)` reference-fitting branch remains historical; the new
path never calls it.

## Reproduce the bounded checks

Use the recovered, pinned development environment from the repository root:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = Join-Path (Get-Location).Path 'tmp/matched-reference-contract-v1/temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/models/test_matched_reference_b5.py tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short
```

This command runs the new contract tests plus the 47 existing AUD-001/AUD-002
regression tests. It does not run the full suite or perform a committed replay.

## Final observed verification

On 2026-11-10 the final run passed **73 tests**: 26 new contract tests and all
47 existing regression tests, with zero failures, errors or skips. Pytest
reported 45.32 seconds. The configured B5 integration witness passed without
training or loading machine audio. These are measured software-test results;
they do not establish augmentation benefit, accuracy or hardware performance.

The baseline Git checkpoint was
`7a98b99cd38709357fca2011536c3a3b2d4031a5`. The implementation/configuration/tests
below were new, uncommitted working-copy files, and the checkout was dirty.
This is a source-snapshot binding, not attribution of those files to that commit
or clean-tree gate acceptance. Legacy source, configurations and historical
results were preserved.

```json
{
  "captured_utc": "2026-11-10T12:21:56.0698546Z",
  "tests": 73,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "pytest_seconds": 45.321,
  "junit_path": "tmp/matched-reference-contract-v1/junit-final.xml",
  "junit_sha256": "9a367f5962933a673ab5e2bd413d5de6d750d3b21c68747f3407be790509dfe8",
  "source_bindings": [
    {"path": "src/argus/models/matched_reference_b5.py", "sha256": "a2d3ed38f5356bdd91c4d761a49363d360cf6a35ba7824b3a6170fc1cba08b3c"},
    {"path": "tests/models/test_matched_reference_b5.py", "sha256": "ac165eeeb280573fd063d66b114b63ee3c23db528749ffb4cb32a02ddb8d812e"},
    {"path": "configs/experiments/b5_matched_reference_contract_v1.toml", "sha256": "e05c92eabaa79da0459eda747a8b14d5ea98f0f8ae0689e867e62aed5a4005c6"}
  ]
}
```

The JUnit file is ignored scratch evidence; its hash and measured counts are
retained here. A later run can change its timestamps and hash. The earlier
69-test intermediate run remains separately saved in
`tmp/matched-reference-contract-v1/junit.xml`.
