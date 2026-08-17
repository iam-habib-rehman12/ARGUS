# PumpGuard Edge

**PumpGuard Edge: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

PumpGuard Edge is a MUET Computer Systems Engineering Final Year Project investigating whether noise augmentation, domain-generalised training, and model compression can produce a useful acoustic anomaly detector for low-cost machine monitoring.

## Current status

The project is in its research-governance phase. No dataset has been downloaded and no model result exists yet. The current gate is to verify dataset provenance, define data roles, and make leakage rules executable before model development.

## Primary research question

Under fixed preprocessing and evaluation protocols, do noise augmentation and domain-generalised training improve target-domain acoustic anomaly detection for pump sounds without unacceptable degradation in source-domain performance?

The full questions, hypotheses, exclusions, and claim boundaries are recorded in [`docs/research_questions.md`](docs/research_questions.md).

## Research order

1. Evaluation validity
2. Dataset and split correctness
3. Reproducibility
4. Baselines
5. Domain-shift measurement
6. Noise robustness
7. Main model
8. Edge deployment
9. Backend and dashboard
10. Extra features

## Repository layout

```text
configs/             Versioned data, preprocessing, model, and experiment settings
data/                Local data areas, manifests, and split definitions
docs/                Research protocol, decisions, data governance, and reports
outputs/             Ignored generated audits, figures, experiments, and reports
scripts/             Reproducible command-line entry points
src/pumpguard/       Project Python package
tests/               Unit, data, evaluation, and leakage tests
```

Raw datasets, extracted audio, caches, model weights, and generated outputs must not be committed.

## Python environment

The Day 1 smoke test was verified with Python 3.12.13. The project currently has no third-party runtime dependencies. When dependencies are introduced, they must be reviewed and locked.

```powershell
python -m unittest discover -s tests -v
```

If `python` is not available on `PATH`, create or activate a Python 3.12 environment before continuing. The Codex workspace bundled interpreter may be used for repository verification, but it is not a substitute for each team member creating a documented project environment.

## Dataset

The first candidate is the pump development subset from the official [MIMII DUE Zenodo record](https://zenodo.org/records/4740355). Dataset provenance and the expected archive checksum are recorded in [`docs/source_registry.md`](docs/source_registry.md). The raw dataset is not redistributed by this repository.

## Evidence required from every experiment

Every experiment must preserve its question, configuration, seed, Git commit, manifest hash, split hash, fitting-data provenance, per-recording scores, metrics, and limitations. See [`docs/experiment_template.md`](docs/experiment_template.md).

## Next gate

Day 2 is repository and data-governance design review. Dataset acquisition is scheduled for Day 3, after the team acknowledges the charter and source registry.
