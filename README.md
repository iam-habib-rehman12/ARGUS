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

Day 2 repository and data governance is complete. The canonical charter and
solo-execution model remain frozen, while repository boundaries are now
enforced by a configuration-driven checker and deliberate contamination tests.
The official MIMII DUE source record is registered, but no archive has been
downloaded. Dataset acquisition and checksum verification remain the Day 3
gate under the original mentor roadmap.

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

## Repository acceptance

Run the governance checker before every daily commit:

```powershell
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

The machine-readable boundary is `configs/repository_policy.toml`. Detailed
rules are in `docs/data_governance.md`, `docs/repository_policy.md`, and
`docs/configuration_policy.md`.

## Python environment

The Day 1 smoke test was verified with Python 3.12.13. No third-party runtime
dependencies are currently approved.

```powershell
python -m unittest discover -s tests -v
```

## Active gate

Day 3 may begin only from a clean commit where the repository checker and full
test suite pass. Day 3 may download only the registered pump archive, must
verify its published checksum, and must not train a model.
