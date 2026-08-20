# Argus

**Domain-Generalized and Noise-Robust Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

Argus is the repository codename for a MUET Computer Systems Engineering Final
Year Project investigating whether noise augmentation, normal-only
domain-generalized representation learning, and model compression can produce
a useful acoustic anomaly detector for low-cost edge machine monitoring. The
MIMII DUE pump data is the primary early benchmark, not the project title or
the limit of its research scope.

The permitted system claim is deliberately narrow:

> The observed machine sound is unusual; inspection is recommended.

Argus does not claim exact fault diagnosis, remaining useful life, guaranteed
failure prevention, or safety certification.

## Current status

Day 4 per-recording manifesting is complete. All `4,209` files in the verified
MIMII DUE pump extraction have one deterministic row with a stable relative-
path identity, raw byte size, per-file SHA-256, archive lineage, and only the
officially supported filename fields. The manifest reconciles exactly with
the Day 3 receipt and reproduces byte-for-byte on a second build. Audio has
not been decoded, duplicate causes have not been interpreted, and no split,
preprocessing, or model has been created.

## Current governance

- [`docs/project_specification.md`](docs/project_specification.md) — current
  authoritative prospective specification through May 2027
- [`docs/charter/Argus_Project_Charter_v1.0.pdf`](docs/charter/Argus_Project_Charter_v1.0.pdf)
  — frozen historical charter evidence
- [`docs/project_charter.md`](docs/project_charter.md)
- [`docs/decision_log.md`](docs/decision_log.md)
- [`docs/definition_of_done.md`](docs/definition_of_done.md)
- [`docs/issue_tracker.md`](docs/issue_tracker.md)
- [`project/issues.json`](project/issues.json)

## Execution model

The department-registered delivery model is a three-student team with the
data/evaluation, modelling/research, and edge/systems roles defined in the PSD.
Habib is the technical lead and current primary implementer, so technical work
does not wait silently for an inactive contributor. Principal final results
still require documented cross-review or reproduction by a non-author team
member; no such review is claimed until evidence exists. Exact role acceptance
and the department's assessment expectations are tracked as a manual
supervisor-confirmation action.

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

Day 5 is the decoded-audio dataset-audit gate. It may measure readability,
sample rate, duration, channels, encoding, amplitude/clipping indicators, and
exact duplicate groups from the frozen Day 4 manifest. It must not create an
experimental split, preprocess model inputs, tune on test data, or train a
model.
