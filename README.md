# Argus

**Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

Undergraduate Computer Systems Engineering Final Year Project at **Mehran University of Engineering and Technology (MUET), Jamshoro** (`DGNR-AAD-PSD-001` v3.0 / `ADR-009`; learning handbook subtitle: *PumpGuard Edge*).

Argus is a **plug-and-play Raspberry Pi live industrial acoustic anomaly monitor** backed by completed, frozen offline model-selection evidence (`B0`–`B5`, `PANNs`, `Cosine 5-NN`, and matched `DEMAND` noise robustness). Offline ML experimentation is frozen (`ADR-009`); active development focuses on live `16 kHz` microphone capture, 2-second sliding anomaly scoring, 30–60s on-device "Learn Normal" calibration for any rotating machine, PyTorch-free ONNX Runtime INT8 execution on Raspberry Pi, and a live auto-updating operator dashboard.

The permitted operational claim is strictly bounded:

> **The observed machine sound is unusual relative to learned normal behaviour; inspection is recommended.**

Argus does **not** claim exact mechanical fault diagnosis, remaining useful life (RUL) prediction, guaranteed failure prevention, or industrial safety certification.

---

## Verified Research & Engineering Standing (December 2026)

1. **Zero-Leakage Data Governance (`MIMII DUE Pump` + `DEMAND`):**
   - **MIMII DUE Pump** (`10.5281/zenodo.4740355`, CC BY-NC-SA 4.0): 4,209 mono 16 kHz 10 s PCM WAV files verified by SHA-256 and partitioned in `data/splits/mimii_due_pump_primary_v1.csv` (`2,700` train normal, `120` selection, `120` calibration). All four protected roles (`normal_validation_source` [300], `reserved_target_adaptation_normal` [9], `final_source_test` [360], `final_target_test` [600]) remain **100% sealed and unaccessed** under `argus-development-access-v2` (`data/splits/mimii_due_pump_development_v2.leakage.json`).
   - **DEMAND Environmental Noise** (`10.5281/zenodo.1227121`): 17 archives (272 channels) partitioned at the archive level into 10 training archives (160 channels) and 7 disjoint evaluation archives (112 channels).

2. **Source-Development Empirical Results (120-Recording Common Panel, 3 Paired Seeds):**
   - **Classical & Pretrained Baselines (`docs/day41_review.md`, `docs/panns_source_comparison.md`):**
     - `B0` 6-Feature Distance: `0.6267` macro ROC-AUC, `0.5658` pAUC@0.10, `10.00%` FPR, `26.67%` recall.
     - `B1` 166-Feature RBF OCSVM: `0.5925` macro ROC-AUC, `0.5833` pAUC@0.10, **`3.33%` FPR**, `23.33%` recall (low-false-alarm classical reference).
     - `B2` Shrinkage Mahalanobis: `0.6392` macro ROC-AUC, `0.5570` pAUC@0.10, `8.33%` FPR, `18.33%` recall.
     - `B3` Dense Autoencoder (23.6k params): `0.6258` macro ROC-AUC, `0.5439` pAUC@0.10, `8.33%` FPR, `15.00%` recall.
     - `B4` Frozen AudioSet PANNs MobileNetV1: `0.6108` macro ROC-AUC, `0.5746` pAUC@0.10 (`0.6100` after section fine-tuning; `0.6033` with 64-D PCA).
     - `B5` Compact Depthwise-Separable CNN (45,131 params, 7.83 MMACs/window) + Mahalanobis: `0.6475` clean / `0.6706` noise-trained macro ROC-AUC (`0.5819` / `0.5673` pAUC@0.10).
   - **Negative Ablations Faithfully Retained:** Non-mean temporal pooling (`max`, `top_2_mean`), per-section score standardisation (`results/experiments/b5_scoring_ablation_v1/`), and `Model P` section-center compactness (`docs/model_p_compactness_source_v1.md`) did not outperform the `mean:none` B5 control.
   - **Primary Breakthrough — Parent-Distinct Cosine 5-NN & Matched DEMAND Augmentation (`docs/b5_cosine_5nn_comparison.md`, `docs/b5_knn_noise_comparison.md`):**
     - Replacing unimodal Mahalanobis with parent-distinct Cosine 5-NN on the **exact same frozen clean B5 embeddings** raised clean ROC-AUC from `0.6475` to **`0.6978`** and pAUC@0.10 from `0.5819` to **`0.6447`** (`9.44%` FPR, `35.56%` recall).
     - Across the 4 unseen DEMAND noise tiers (`+12, +6, 0, -6 dB`), **DEMAND noise-trained B5 + Cosine 5-NN** raised mean noisy ROC-AUC from `0.6613` to **`0.7099`**, mean noisy pAUC@0.10 from `0.6115` to **`0.6367`**, and reduced mean noisy FPR from `35.00%` to **`24.86%`** (`53.47%` recall; clean AUC **`0.7300`**, clean pAUC **`0.6550`**).

3. **Edge Compression, Streaming Runtime & Monitoring MVP (`src/argus/edge/`, `src/argus/api/`):**
   - **Laptop Timing (`docs/b5_knn_deployment_v1.md`):** `13.83 ms` warm p50 end-to-end per 10-second recording on single-thread CPU.
   - **5-Variant ONNX / Static INT8 Compression Engine (`src/argus/edge/onnx_int8_deployment.py`, `scripts/run_b5_onnx_int8_parity.py`):** Compresses BN-folded B5 weights (>3.5×) and the 6.59 MiB FP32 Cosine 5-NN reference bank **4.00× to 1.65 MiB** (`QuantizedNormalNeighborBank`) with metric-drift verification ($\le 0.02$).
   - **Streaming Agent, Offline Outbox & Dashboard (`src/argus/edge/agent.py`, `src/argus/api/service.py`):** 16 kHz mono ring buffer with sequence-gap invalidation, $k$-of-$n$ episode debouncer (`false_alarms_per_hour`), crash-safe SQLite WAL outbox with exponential backoff, REST ingestion API (stdlib HTTP + native FastAPI mode), claim-boundary guard, and inline-SVG operator dashboard.

---

## Authoritative Governance & Audit Ledger

- [`docs/project_specification.md`](docs/project_specification.md) — authoritative PSD v3.0 contract (Edge Deployment Pivot)
- [`docs/decisions/ADR-009-edge-deployment-pivot.md`](docs/decisions/ADR-009-edge-deployment-pivot.md) — decision record freezing offline research and focusing on live Raspberry Pi deployment
- [`docs/roadmap_4month_edge_completion.md`](docs/roadmap_4month_edge_completion.md) — active 4-month week-by-week edge completion plan (`2026-12-20` to `2027-04-19`)
- [`docs/final_evaluation_protocol.md`](docs/final_evaluation_protocol.md) — prospective single-shot Gate 6 source/target evaluation plan (`NOT AUTHORISED / NOT EXECUTED`)
- [`docs/audits/provenance_day7_day8_day12_builder_drift_2026_12_14_v1/disposition.md`](docs/audits/provenance_day7_day8_day12_builder_drift_2026_12_14_v1/disposition.md) — historical receipt preservation & v2 development leakage sealing
- [`docs/dcase_task2_completion_plan.md`](docs/dcase_task2_completion_plan.md) — DCASE Task 2 literature mapping & completion roadmap
- [`docs/learning/PumpGuard_Edge_Complete_Project_Learning_Handbook.md`](docs/learning/PumpGuard_Edge_Complete_Project_Learning_Handbook.md) — 40-chapter study & viva handbook
- [`docs/requirements_traceability_matrix.md`](docs/requirements_traceability_matrix.md), [`docs/decision_log.md`](docs/decision_log.md), [`project/issues.json`](project/issues.json)
- Closed B5 admission & verification receipts: [`b5_input_admission_v3`](docs/audits/b5_input_admission_v3_2026_11_27/closure.json), [`b5_machine_waveform_verification_v1`](docs/audits/b5_machine_waveform_verification_v1/closure.json), [`b5_training_noise_verification_v1`](docs/audits/b5_training_noise_verification_v1/closure.json), [`b5_paired_fit_runner`](docs/b5_paired_fit_runner.md).

---

## Repository Layout

```text
configs/             Hash-pinned TOML/JSON data, model, leakage, and experiment specs
data/                Local raw audio (gitignored), manifests, and frozen split v1 + v2 receipts
docs/                PSD v2.1, ADRs, daily gate reviews, audit closures, and viva handbook
outputs/             Gitignored local caches, frozen .npz states, banks, and SQLite DBs
project/             Repository-local issue tracker (ARGUS-001 .. ARGUS-045)
results/             Tracked JSON/CSV/SVG experiment receipts and baseline tables
scripts/             Reproducible CLI entry points for experiments, parity checks, and servers
src/argus/           Production package (audio, data, features, models, evaluation, edge, api, governance)
tests/               Unit, integration, leakage, provenance, compression, and API contract tests
```

Raw datasets, extracted audio, binary caches, model weights (`.onnx`, `.pt`, `.npz`), and runtime databases must never be committed (`configs/repository_policy.toml`).

---

## Repository Acceptance & Quick Commands

Run the repository governance checker and test suite:

```powershell
python scripts/check_repository.py
python -m pytest -q
```

Key reproducible CLI entry points:

```powershell
# 1. Audit Gate 6 preconditions (refuses protected access by default)
python scripts/run_final_evaluation.py

# 2. Run 5-variant B5 + Cosine 5-NN ONNX/INT8 compression parity check
python scripts/run_b5_onnx_int8_parity.py

# 3. Run 60-second end-to-end Edge Stream -> Static INT8 B5+5NN -> Outbox -> Dashboard smoke
python scripts/run_edge_stream_demo.py

# 4. Launch live Monitoring API & Operator Web Dashboard on http://127.0.0.1:8000
python scripts/run_monitoring_server.py --host 127.0.0.1 --port 8000
```

---

## Python environment

The Day 1 and Day 14 reproducibility baseline pins Python 3.12.10 with NumPy 2.3.5, Pillow 12.3.0, and scikit-learn 1.9.0 (`requirements-lock.txt`), extended on Day 22 with CPU PyTorch 2.7.1 (`requirements-day22-cnn-lock.txt`). See [`docs/development_test_environment.md`](docs/development_test_environment.md).

Run these steps inside the intended project virtual environment, not the system Python. Install the locked runtime and CPU CNN distributions, then register this `src/`-layout project in the same interpreter without allowing pip to resolve transitive versions again:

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

## Active Focus (4-Month Edge Completion Plan — Dec 2026 to Apr 2027)

Offline model selection (`B0`–`B5`, `PANNs`, `Model P`, `Cosine 5-NN`, and matched `DEMAND` noise comparison) is **frozen** (`ADR-009`). Active milestones follow [`docs/roadmap_4month_edge_completion.md`](docs/roadmap_4month_edge_completion.md):

1. **Month 1 (Gate E1 — Live Audio & Calibration):** Machine-agnostic 2-second sliding scoring, 30–60s on-device "Learn Normal" calibration, and live microphone capture verified on laptop.
2. **Month 2 (Gate E2 — Pure ONNX & Live Dashboard):** PyTorch-free `onnxruntime` + `numpy` INT8 edge runner and auto-updating live operator web dashboard with offline outbox resync.
3. **Month 3 (Gate E3 — Raspberry Pi Deployment & Soak):** Standalone Raspberry Pi + USB mic `systemd` appliance, measured laptop-vs-Pi latency/RAM/CPU/thermal benchmarks, and 2–4 hour unattended soak test.
4. **Month 4 (Gates E4 & E5 — Real-Machine Validation & Defense):** Real running machine normal-operation stability and live disturbance-response traces, thesis finalization from saved receipts, backup demo video, and viva defense readiness.
