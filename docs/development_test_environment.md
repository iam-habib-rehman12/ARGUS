# Workspace-local development test environment

The 2026-11-10 recovery restored Python 3.12.10 in `.runtime/python/` and created
an isolated `.venv-recovery/`. The original `.venv/` points to a missing system
interpreter and is preserved. Both recovery directories are already ignored by
Git. No system Python, executable aliases or Windows registry entries were
changed by the recovery commands.

## Observed verification

The [recovery receipt](environment/development_test_recovery_2026_11_10_v1.json)
records the actual environment, lock/source SHA-256 bindings and test results:

- Python 3.12.10 on Windows AMD64; uv 0.11.8.
- All 24 installed distribution versions match the layered locks plus the
  editable `argus-fyp` 0.1.0 package.
- NumPy 2.3.5, Pillow 12.3.0, scikit-learn 1.9.0 and PyTorch 2.7.1+cpu import
  successfully; the PyTorch build has no CUDA runtime.
- `uv pip check` reports all installed packages compatible.
- The two synthetic AUD-001/AUD-002 repair modules passed: **47 tests, zero
  failures, errors or skips**, in 20.37 seconds.

This is environment and synthetic software verification. The working tree was
not clean: the pre-existing D4 documents and new recovery lock were untracked.
No gate verification, committed-builder replay, full-suite run, model fitting
or experiment execution was performed. No real recording, manifest/split row,
feature cache, checkpoint or archived score table was used. Synthetic role
labels in rejection fixtures do not constitute access to protected recordings.
Gate 0, protocol-freeze state and data-query permissions do not advance here.

## Recreate the environment

Run from the repository root in PowerShell with uv available. Python and package
downloads require network access. The tested dependency lock is
[`requirements-development-tests-lock.txt`](../requirements-development-tests-lock.txt);
it includes the unchanged historical core and CPU CNN locks and separately
pins pytest and its dependencies.

```powershell
$argusRoot = (Get-Location).Path
$env:UV_CACHE_DIR = Join-Path $argusRoot '.runtime/uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $argusRoot '.runtime/python'

uv python install 3.12.10 --no-bin --no-registry --no-progress
if ($LASTEXITCODE -ne 0) { throw 'Python installation failed' }

if (Test-Path -LiteralPath '.venv-recovery') {
    throw 'Recovery environment already exists; use it without recreating it'
}
uv venv --python 3.12.10 --managed-python --no-python-downloads .venv-recovery
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }

uv pip install --python .venv-recovery/Scripts/python.exe --only-binary :all: --index-strategy unsafe-best-match -r requirements-development-tests-lock.txt --no-progress
if ($LASTEXITCODE -ne 0) { throw 'Locked dependency installation failed' }

uv pip install --python .venv-recovery/Scripts/python.exe --no-deps --no-build-isolation --offline --editable .
if ($LASTEXITCODE -ne 0) { throw 'Editable project installation failed' }

uv pip check --python .venv-recovery/Scripts/python.exe --offline
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed' }
```

The explicit index strategy permits the pinned versions to resolve across PyPI
and the CPU PyTorch index declared in the historical lock. The editable install
uses the pinned, already installed setuptools and does not resolve dependencies
or download a different build environment. Keep the Python installation under
`.runtime/python/` in place: the recovery environment depends on it.

## Use the recovered environment

Activation is optional. Use its Python explicitly to avoid the broken original
environment or a different system interpreter:

```powershell
& .\.venv-recovery\Scripts\python.exe -B --version
```

The bounded synthetic verification command below disables automatic pytest
plugin loading and bytecode/cache writes, and confines temporary fixtures to
the ignored workspace scratch directory. It restores the caller's environment
variables after the run.

```powershell
$argusSavedTestEnvironment = @{}
foreach ($argusName in @('PYTEST_DISABLE_PLUGIN_AUTOLOAD', 'PYTHONDONTWRITEBYTECODE', 'TEMP', 'TMP')) {
    $argusSavedTestEnvironment[$argusName] = [Environment]::GetEnvironmentVariable($argusName, 'Process')
}
try {
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:TEMP = Join-Path (Get-Location).Path 'tmp/development-test-recovery/temp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
    & .\.venv-recovery\Scripts\python.exe -B -m pytest tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q -p no:cacheprovider --tb=short
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic repair tests failed' }
} finally {
    foreach ($argusName in $argusSavedTestEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($argusName, $argusSavedTestEnvironment[$argusName], 'Process')
    }
}
```

The observed run also used
`--junitxml=tmp/development-test-recovery/junit.xml`; its exact command, elapsed
time and JUnit hash are retained in the receipt. Timing and timestamped JUnit
bytes can change on another run. The 47 passes describe the captured source
snapshot and do not replace coverage review when the test modules change.

Development experiments still require their own adopted protocol, permitted
lineage/access checks and execution authorisation. Restoring this environment
does not authorise running the legacy B5 experiment configuration.
