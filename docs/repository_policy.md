# Argus repository policy

## What Git tracks

- source code and tests;
- project governance and decisions;
- dataset provenance, manifest schemas, small audited manifests, and frozen
  split definitions;
- configuration files;
- scripts needed to reproduce acquisition, preprocessing, training, and
  evaluation;
- intentionally curated thesis tables and figures when their provenance is
  recorded.

## What Git does not track by default

- downloaded archives or extracted audio;
- intermediate or processed feature arrays;
- generated experiment directories;
- serialized models and deployment exports;
- credentials, environment files, private keys, or machine-local paths;
- notebooks presented as the final reproducible training path.

## Executable boundary

`configs/repository_policy.toml` defines required repository directories,
restricted directories, forbidden file types, narrow fixture suffix rules,
and portable-path checks for configurations, manifests, and splits.

Run:

```powershell
python scripts/check_repository.py
```

The command examines Git-tracked paths, not merely working-tree visibility.
Tests include contaminated path lists so a passing checker demonstrates that
known violations are rejected.

## Repository hygiene

- Use small commits that correspond to one evidence-producing task.
- Do not rewrite a passed protocol silently; append a decision or version it.
- Do not commit fabricated placeholder results.
- Do not commit absolute paths in configurations or manifests.
- A clean working tree is required at every daily checkpoint.
- Generated files becoming small is not, by itself, a reason to track them.

## Binary exception rule

The charter PDF is a governance artifact and is intentionally tracked.
Synthetic or independently licensed test audio may be tracked only under
`tests/fixtures/audio/`, with origin/licence documentation added alongside it.
This exception does not permit copying samples from the benchmark dataset.
