# Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring

Argus learns normal operating sounds from rotating industrial machines and flags unusual acoustic behaviour for human inspection on low-cost edge hardware.

**Status:** In progress — offline model selection is frozen on source-development data ([ADR-009](docs/decisions/ADR-009-edge-deployment-pivot.md)); live edge deployment and real-machine validation are underway.

---

## Problem and why it matters

In industrial plants, labelled fault recordings are rare and unsafe to induce on healthy equipment. Acoustic anomaly detection (learning only from normal operating sound and flagging deviations) offers a non-contact, low-cost alternative to vibration sensors.

However, background noise, microphone placement, and operating shifts (domain shift) often cause detectors to trigger excessive false alarms or miss anomalies. Argus tests whether compact normal-only representations and noise-augmented training can keep false alarms bounded while staying light enough for low-cost edge devices.

The system claim is strictly bounded: **the observed sound is unusual relative to learned normal behaviour; inspection is recommended.** Argus does not diagnose specific mechanical faults, predict remaining useful life, or provide safety certification.

---

## Pipeline

```mermaid
flowchart LR
  A["16 kHz Mono Audio<br/>(Done: WAV & laptop mic;<br/>Planned: Pi USB mic)"] --> B["2s Windows<br/>(Done: 5x2s offline;<br/>2s sliding live)"]
  B --> C["Log-Mel 198x64<br/>(Done: deterministic NumPy)"]
  C --> D["B5 Compact CNN<br/>45,131 params<br/>(Done: PyTorch FP32;<br/>Planned: ONNX-only Pi)"]
  D --> E["Cosine 5-NN Score<br/>(Done: source-dev eval)"]
  E --> F["Normal-Only Threshold<br/>& k-of-n Debouncer<br/>(Done: unit-tested)"]
  F --> G["SQLite Outbox &<br/>Live Web Dashboard<br/>(In progress: laptop-tested;<br/>Planned: Pi soak)"]
```

---

## Headline results (source-development only, not final test)

All numbers below come from the same 120-recording MIMII DUE pump `model_selection_source` panel (20 normal and 20 anomalous recordings per section across sections `00`, `01`, and `02`), using thresholds calibrated only on 60 separate clean normals at a 10% false-positive cap. **ROC-AUC** measures overall ranking (1.0 is perfect, 0.5 is chance). **pAUC@0.10** is standardized partial ROC-AUC in the low-false-positive region (FPR <= 0.10). **FPR** is the fraction of normal clips flagged; **Recall** is the fraction of anomalous clips flagged.

### Clean source-development comparison

| Method | ROC-AUC | pAUC@0.10 | Observed FPR | Recall | Source |
|---|---:|---:|---:|---:|---|
| B0 energy deviation | 0.5100 | 0.5482 | 6.67% | 15.00% | [Day 41](docs/day41_review.md) |
| B1 handcrafted RBF OCSVM | 0.5925 | 0.5833 | 3.33% | 23.33% | [Day 41](docs/day41_review.md) |
| B2 shrinkage Mahalanobis | 0.6392 | 0.5570 | 8.33% | 18.33% | [Day 41](docs/day41_review.md) |
| B3 dense autoencoder | 0.6258 | 0.5439 | 8.33% | 15.00% | [Day 41](docs/day41_review.md) |
| B4 frozen PANNs MobileNetV1 | 0.6108 | 0.5746 | 8.33% | 18.33% | [PANNs](docs/panns_source_comparison.md) |
| B5 CNN + Mahalanobis (clean, 3 seeds) | 0.6475 | 0.5819 | 15.56% | 36.11% | [Day 41](docs/day41_review.md) |
| B5 CNN + Cosine 5-NN (clean, 3 seeds) | 0.6978 | 0.6447 | 9.44% | 35.56% | [Cosine 5-NN](docs/b5_cosine_5nn_comparison.md) |
| B5 CNN + Cosine 5-NN (noise-trained, 3 seeds) | 0.7300 | 0.6550 | 15.56% | 43.89% | [Noise comparison](docs/b5_knn_noise_comparison.md) |

### Held-out DEMAND noise ladder (B5 + Cosine 5-NN, 3 paired seeds)

SNR (signal-to-noise ratio in dB) measures the ratio between the original pump clip and added noise from 7 held-out DEMAND archives never used in training ([source](docs/b5_knn_noise_comparison.md), [summary JSON](results/experiments/b5_knn_noise_v1/summary.json)).

| Condition | ROC-AUC (clean / noise-trained) | pAUC@0.10 (clean / noise-trained) | FPR (clean / noise-trained) | Recall (clean / noise-trained) |
|---|---:|---:|---:|---:|
| Clean | 0.6978 / 0.7300 | 0.6447 / 0.6550 | 9.44% / 15.56% | 35.56% / 43.89% |
| +12 dB | 0.6731 / 0.7397 | 0.6287 / 0.6520 | 12.22% / 15.00% | 36.11% / 46.67% |
| +6 dB | 0.7100 / 0.7467 | 0.6404 / 0.6491 | 22.22% / 15.00% | 46.67% / 50.56% |
| 0 dB | 0.6586 / 0.7183 | 0.6184 / 0.6491 | 46.11% / 22.78% | 56.11% / 55.56% |
| -6 dB | 0.6036 / 0.6350 | 0.5585 / 0.5965 | 59.44% / 46.67% | 63.89% / 61.11% |
| **Noisy mean** | **0.6613 / 0.7099** | **0.6115 / 0.6367** | **35.00% / 24.86%** | **50.69% / 53.47%** |

**Where performance got worse:** Noise-trained Cosine 5-NN increased clean FPR from 9.44% to 15.56%, increased +12 dB FPR from 12.22% to 15.00%, slightly lowered recall at 0 dB and -6 dB, and still flagged 46.67% of normal recordings at -6 dB ([noise report](docs/b5_knn_noise_comparison.md)). Separately, fine-tuning PANNs lowered recall from 18.33% to 16.67% ([PANNs adaptation](docs/panns_section_adaptation.md)), non-mean window pooling and score standardisation did not beat `mean:none` ([scoring ablation](results/experiments/b5_scoring_ablation_v1/experiment_report.md)), and Model P section-center compactness failed its advancement screen (`RETAIN_CLEAN_B5_CONTROL`).

On a Ryzen 5 7430U laptop (Windows 11, 1 CPU thread, PyTorch FP32), the full WAV-to-score path took **13.83 ms** warm p50 (14.35 ms p95) per 10-second clip with a 6.59 MiB FP32 reference bank and 308.1 MiB peak process working set ([deployment profile](docs/b5_knn_deployment_v1.md)).

---

## Limitations

- **No final-test or target-domain evaluation yet:** Protected roles (`normal_validation_source` [300], `reserved_target_adaptation_normal` [9], `final_source_test` [360], `final_target_test` [600]) remain sealed and unaccessed ([v2 leakage report](data/splits/mimii_due_pump_development_v2.leakage.json)).
- **Reused development panel:** All offline comparisons share the same 120 `model_selection_source` clips and are descriptive only.
- **Unknown session lineage:** Official MIMII DUE metadata does not publish continuous recording-session IDs, so statistical independence across clips is unproven ([source registry](docs/source_registry.md)).
- **Hardware and field validation pending:** No physical Raspberry Pi latency, thermal, or real-machine false-alarms-per-hour measurements exist yet.

---

## Project status

| Workstream | Status | Evidence |
|---|---|---|
| Dataset manifests, audio audit & zero-leakage splits | **Done** | [Source registry](docs/source_registry.md), [v2 leakage report](data/splits/mimii_due_pump_development_v2.leakage.json) |
| Offline baselines (B0–B5, PANNs, Cosine 5-NN, DEMAND noise) | **Done (source-dev, frozen)** | [Day 41](docs/day41_review.md), [Noise comparison](docs/b5_knn_noise_comparison.md) |
| Live mic capture, local calibration, debouncer, SQLite outbox & dashboard | **In progress (unit-tested on laptop)** | [Edge tests](tests/edge/test_live_calibration_and_monitoring.py), [Roadmap](docs/roadmap_4month_edge_completion.md) |
| PyTorch-free ONNX Runtime INT8 Pi engine | **Planned (Month 2)** | [Roadmap](docs/roadmap_4month_edge_completion.md) |
| Physical Raspberry Pi deployment, soak test & real-machine validation | **Planned (Months 3–4)** | [Roadmap](docs/roadmap_4month_edge_completion.md) |
| Protected final source/target evaluation (Gate 6) | **Sealed / unexecuted** | [Final protocol](docs/final_evaluation_protocol.md) |

---

## Dataset and licences

No raw audio is committed to this repository. Third-party datasets, checksums, and licence details are recorded in [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md):

- **MIMII DUE (Pump):** 4,209 mono 16 kHz 10 s PCM WAV files (`10.5281/zenodo.4740355`, CC BY-NC-SA 4.0).
- **DEMAND:** 17 noise archives / 272 mono 16 kHz channels (`10.5281/zenodo.1227121`). Prose cites CC BY-SA 3.0 while API metadata reports `cc-by-4.0`; Argus follows CC BY-SA 3.0 conservatively and does not redistribute audio.

---

## Quick start

Run repository governance checks and the focused edge/smoke tests:

```powershell
python scripts/check_repository.py
python -m pytest -q tests/edge/ tests/test_repository_smoke.py tests/governance/test_reproducibility.py
```

Run the self-contained 60-second generated stream-to-dashboard smoke or start the local monitoring server:

```powershell
python scripts/run_edge_stream_demo.py
python scripts/run_monitoring_server.py --host 127.0.0.1 --port 8000
```

## Python environment

The reproducibility stack pins Python 3.12.10 with NumPy 2.3.5, Pillow 12.3.0, and scikit-learn 1.9.0 (`requirements-lock.txt`), plus CPU PyTorch 2.7.1 (`requirements-day22-cnn-lock.txt`). See [development test environment](docs/development_test_environment.md).

Run these steps inside the project virtual environment, not the system Python:

```powershell
python -m pip install -r requirements-lock.txt -r requirements-day22-cnn-lock.txt
python -m pip install --no-deps -e .
python -m pip check
```

Do not substitute `python -m pip install -e ".[cnn]"` for the lock files: the editable extra can select newer transitive versions (for example, `joblib`) than the verified environment. Use the same active Python for installation and testing.

Run the suite only after installing the package and locked environment:

```powershell
python -m unittest discover -s tests -v
```

## Active gate

Offline model selection is frozen under [ADR-009](docs/decisions/ADR-009-edge-deployment-pivot.md). Active work follows the 4-month edge completion plan ([roadmap](docs/roadmap_4month_edge_completion.md)), currently in Month 1 (Gate E1: live laptop microphone calibration and 2-second monitoring). Protected MIMII DUE test roles remain sealed. Historical approval logs from prior README versions are preserved in [`docs/project_log.md`](docs/project_log.md).

---

## Repository layout

```text
configs/       Hash-pinned TOML/JSON data, model, leakage, and experiment specs
data/          Manifests and split receipts (raw audio is gitignored)
docs/          PSD v3.0, ADRs, daily reviews, audits, and project_log.md
outputs/       Gitignored caches, frozen states, local profiles, and SQLite DBs
project/       Local issue tracker (project/issues.json)
results/       Committed JSON/CSV/SVG experiment summaries
scripts/       CLI entry points for offline baselines, live monitor, and server
src/argus/     Package source (audio, data, features, models, evaluation, edge, api, governance)
tests/         Unit, leakage, reproducibility, and edge integration tests
```

---

## Roadmap, team, supervisor, and licence

- **Roadmap:** [4-Month Edge System Completion Plan (Dec 2026 – Apr 2027)](docs/roadmap_4month_edge_completion.md)
- **Academic supervisor:** Engr. Rizwan Badar (Department of Computer Systems Engineering, MUET Jamshoro)
- **Team and roles:** Habib (Technical Lead & Modelling/Edge Implementation), Sharrdha (Team Member), Hassan Ahmed (Team Member)
- **Licence:** All rights reserved pending an explicit licensing decision; see [`LICENSE`](LICENSE). Third-party data terms are in [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md).
