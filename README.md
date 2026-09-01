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

Day 27 acquired all 17 Day 26-governed DEMAND 16 kHz archives and verified
their published MD5 values, local SHA-256 values, ZIP CRC/path inventories and
272 extracted-file CRC/SHA identities. The receipt records 1,767,129,401
compressed bytes and 2,611,246,784 extracted bytes. This is archive evidence
only: no waveform was decoded, no channel was selected, and no file was
admitted for augmentation, model training, metrics, target/final access or a
robustness claim. Committed-builder replay is still needed before Day 27 is
accepted. The unchanged replay from committed builder `1d355d7` reproduced
the complete archive and extracted-tree identities, so Day 27 is now accepted
and frozen.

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
53-test run. The frozen Day 14 core remains NumPy 2.3.5, Pillow 12.3.0 and
scikit-learn 1.9.0. Day 22 adds CPU PyTorch 2.7.1 through the separate
`requirements-day22-cnn-lock.txt` environment so the historical Day 14 lock
remains reproducible. Pillow renders deterministic diagnostics; scikit-learn
supplies classical models and covariance scoring; PyTorch supplies the compact
CNN.

Install the verified CPU CNN environment with:

```powershell
python -m pip install -r requirements-day22-cnn-lock.txt
```

```powershell
python -m unittest discover -s tests -v
```

## Active gate

Day 27 archive acquisition is accepted. The next gate is the DEMAND waveform
audit: header/readability, actual
sample properties, duration, amplitude, duplicates and a governed non-leaking
file manifest. The final H1 augmentation policy remains unselected. Real
dataset augmentation, B5 retraining, target/final access, edge and dashboard
work remain prohibited.
