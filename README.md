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
272 extracted-file CRC/SHA identities. Day 28 then reverified every candidate
against its receipt-listed size, CRC32 and SHA-256 and decoded all 272 as
16-bit PCM WAV: measured 16,000 Hz, one channel per file and 300.004 seconds
per file. No exact full-file duplicates were observed. Four files hit a digital
endpoint and nine are near-full-scale review candidates; these flags do not
prove physical clipping. Day 28's unchanged committed-builder replay passed;
the identity/readability audit is accepted, but its candidate manifest does
not assign an augmentation role or admit audio. Day 29 keeps all 272 files
unassigned pending the documented manual gates. No channel was selected, no real noise was mixed, no model or
metric was run, no protected pump role was accessed, and no robustness claim
was made.

## Current governance

- [`docs/project_specification.md`](docs/project_specification.md) — current
  authoritative prospective specification through May 2027
- [`docs/charter/Argus_Project_Charter_v1.0.pdf`](docs/charter/Argus_Project_Charter_v1.0.pdf)
  — frozen historical charter evidence
- [`docs/project_charter.md`](docs/project_charter.md)
- [`docs/decision_log.md`](docs/decision_log.md)
- [`docs/definition_of_done.md`](docs/definition_of_done.md)
- [`docs/issue_tracker.md`](docs/issue_tracker.md)
- [`docs/noise_augmentation_experiment_protocol.md`](docs/noise_augmentation_experiment_protocol.md)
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

Day 27 acquisition, Day 28 waveform audit and Day 29 admission-prerequisite
review are accepted. DEMAND remains frozen as an optional pending source, not
a project dependency. Day 30's synthetic-only SNR pipeline passed committed
replay. Day 31 now composes it with the unchanged log-mel and B5 software on
generated fixtures only; it is not a dataset result and makes no augmentation
benefit claim. Day 31 also passed unchanged replay from its committed builder;
report and provenance hashes are in `docs/day31_review.md`. Before any major
real-data experiment, resolve the frozen split's unknown recording/session
lineage or adopt a documented conservative isolation rule.
Validation stays clean, and primary test data remains untouched. The final H1
augmentation policy is unselected; edge and dashboard work remain deferred.
