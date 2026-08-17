# Argus

**Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

Argus is a MUET Computer Systems Engineering Final Year Project investigating
whether noise augmentation, normal-only domain-generalised representation
learning, and model compression can produce a useful pump acoustic-anomaly
detector for low-cost edge monitoring.

The permitted system claim is deliberately narrow:

> The observed machine sound is unusual; inspection is recommended.

Argus does not claim exact fault diagnosis, remaining useful life, guaranteed
failure prevention, or safety certification.

## Current status

Day 1 governance is frozen. The canonical charter, decision log, issue scope
labels, solo-execution amendment, and definition of done are committed and
tested. Dataset verification is a Day 2 gate and dataset acquisition is a Day
3 gate; neither is being advanced as part of Day 1.

## Canonical governance

- [`docs/charter/Argus_Project_Charter_v1.0.pdf`](docs/charter/Argus_Project_Charter_v1.0.pdf)
- [`docs/project_charter.md`](docs/project_charter.md)
- [`docs/decision_log.md`](docs/decision_log.md)
- [`docs/definition_of_done.md`](docs/definition_of_done.md)
- [`docs/issue_tracker.md`](docs/issue_tracker.md)
- [`project/issues.json`](project/issues.json)

## Execution model

Habib is the sole implementation owner. Work must not depend on other students
writing code, reviewing pull requests, reproducing experiments, or completing
assigned components. The data/evaluation, modelling/research, and edge/systems
responsibilities in charter section 19 are all owned by Habib.

Because self-review is not independent review, high-risk methodological gates
use executable negative tests, time-separated clean reruns, Codex review, and
supervisor approval where the charter requires it.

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
docs/                Charter, decisions, protocols, data governance, and reports
outputs/             Ignored generated audits, figures, experiments, and reports
project/             Repository-local issue tracker and scope labels
scripts/             Reproducible command-line entry points
src/argus/           Project Python package
tests/               Unit, data, evaluation, and leakage tests
```

Raw datasets, extracted audio, caches, model weights, and generated outputs
must not be committed.

## Python environment

The Day 1 smoke test was verified with Python 3.12.13. No third-party runtime
dependencies are currently approved.

```powershell
python -m unittest discover -s tests -v
```

## Day 1 exit condition

Day 1 is complete only when the charter PDF is hash-verified, the issue tracker
contains the four charter scope labels, the solo definition of done is frozen,
the smoke tests pass, and the work is committed with a clean working tree.
