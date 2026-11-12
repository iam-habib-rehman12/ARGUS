# B5 generated waveform augmentation bridge

The [bridge](../src/argus/models/matched_reference_augmentation.py) extends the
clean-cache/identity-hook verification with full-parent waveform augmentation.
It creates canonical PCM16 mono 16 kHz WAV fixtures in memory, trains paired
control/treatment encoders and uses the existing matched-reference controller
for clean reference fitting, normal-only calibration and clean selection scoring.

The [configuration](../configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml)
pins the predecessor controller/trainer, feature configuration and implementation,
log-mel kernel, mixer and noise-lineage implementation. The CLI accepts only
`--config`; it has no dataset, checkpoint or arbitrary feature-provider argument.
It rejects data/results/outputs configuration paths before reading their bytes.

## Implemented sequence

1. Check the complete training/calibration/selection section/class grid, roles,
   parent IDs, SHA-256 identities and generated session identities before decoding.
   Training and calibration contain normals only. Reject all cross-cohort aliases.
2. Check generated noise parent IDs, hashes, archive groups and inherited roles.
   The training and reserved noise parents are separate before windowing. Reserved
   noise is generated and checked but is not used for scoring or training.
3. Verify WAV bytes, format, complete payload and decoded sample count. Run
   `development_cache_write` lineage validation before extracting log-mel features.
   Derive five nonoverlapping 32,000-sample windows from each 160,000-sample parent.
   Use the frozen feature implementation, rather than unrelated random matrices.
4. Fit one input normalizer on clean training features. Both arms receive the same
   object. Train the control on clean features; the treatment draws a deterministic
   per-parent/epoch mixture using the paired seed. Mix the whole parent before
   slicing its windows. Record noise crop bounds, parent/archive/role identities,
   requested/measured SNR, shared gain, peak and waveform/feature hashes.
5. Keep the clean cohort, input normalizer and section-label order fixed through
   all 12 epochs. Reject incomplete epochs, mutated inputs and invalid model states.
   Fit each encoder's own Ledoit-Wolf reference on the same clean training windows.
   Recheck that reference extraction uses the exact training normalizer statistics.
6. Fit each arm's scalar threshold on the same clean calibration-normal parents.
   Score clean selection using five-window mean distance with `mean:none`.
   Return finite JSON and restore Torch CPU RNG/thread/deterministic-warning state.

The encoders and numerical references may differ between arms. Equality is not
a success criterion once augmentation is applied. An unaugmented provider has a
separate exact-feature-parity check.

## Scope and interpretation

Fixture counts are 3 training parents/15 windows, 3 calibration parents/15 windows
and 6 selection parents/30 windows. Training parents are generated tones; noise
is generated white noise. Fixture anomaly labels are assigned by construction.
They are not machine measurements, real anomaly ground truth or research metrics.

The software recipe uses the three existing seeds, 12 epochs, probability 0.5 and
SNRs -6/0/6/12 dB. The [new decision record](audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json)
records the user's adoption of this recipe for a future fresh comparison and the
previously proposed endpoint criteria. This does not freeze uncertainty, admit
real noise, permit a data query or pass Gate 0.

There is no noisy selection loop, research ROC-AUC/pAUC decision, bootstrap,
real-data adapter, model export or hardware measurement in this bridge. Generated
session isolation does not prove physical/session independence in the real data.
The in-memory API is a software boundary, not a real-data admission mechanism.
The existing legacy real-data configurations and historical reports are preserved.

## Reproduce

Use the [recovered pinned environment](development_test_environment.md):

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = Join-Path (Get-Location).Path 'tmp/matched-reference-augmentation-bridge-v1/temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/models/test_matched_reference_augmentation.py tests/models/test_matched_reference_training.py tests/models/test_matched_reference_comparison.py tests/models/test_matched_reference_b5.py tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short -W error
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_augmentation_smoke.py
```

The tests include actual paired B5 training with all three seeds and exact CLI
receipt reproduction, plus invalid role/parent/noise identity, WAV integrity,
lineage preflight, full-parent mixture provenance, clean-feature parity, mutation,
epoch completeness and configuration-boundary checks. These are ordinary synthetic
development checks, not gate verification or committed-builder replay. Use fresh
filenames for evidence captures to preserve earlier receipts.

## Observed verification

On 2026-11-12 the focused six-file suite above passed **121 tests** in
141.17 seconds, with warnings treated as errors and no failures or skips.
This includes the paired training and augmentation CLI reproduction checks.
The source-only repository-policy suite separately passed **10 tests**.

The fresh JUnit receipt is ignored scratch evidence at
`tmp/commit-verification-2026-11-12/junit.xml`, with SHA-256
`7dc92610707dd32dfbd7d087c95e7dd5c29c943fe5b720e1f659ed9370689634`.
These checks ran on the pending working-copy changes before committing;
they are synthetic development verification, not gate acceptance,
committed-builder replay or evidence of real-data performance.
