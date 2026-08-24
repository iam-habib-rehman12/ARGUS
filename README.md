# Argus

**Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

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

Day 9 deterministic feature extraction is complete. The pipeline revalidates
the 30 Day 8 source-normal window identities, computes fixed STFT/log-mel,
13-MFCC and transparent audio statistics, and writes one lineage-preserving
166-value vector per window. All 4,980 values are finite and two complete runs
produced identical hashes. This is preprocessing evidence, not anomaly-
detection performance. No dataset normalization, augmentation, score,
threshold, model, plot, target adaptation, or final-test access exists.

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

The student's Day 1 environment evidence records Python 3.12.10 and a passing
53-test run. Day 9 approves and exactly pins NumPy 2.3.5 as the first
third-party runtime dependency.

```powershell
python -m unittest discover -s tests -v
```

## Active gate

Day 10 is the visual-sanity gate. It must create representative waveform,
spectrum and log-mel plots from approved training windows and synthetic
references, inspect them for numerical or audio-path mistakes, and record the
selection/provenance of every plot. Model training and final-test access remain
prohibited.
