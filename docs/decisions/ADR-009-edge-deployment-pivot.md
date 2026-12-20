# ADR-009: Freeze Offline Research and Pivot Active Execution to Live Raspberry Pi Edge Monitoring

- **Date:** 2026-12-19
- **Status:** Accepted
- **Updates:** `docs/project_specification.md` (v2.1 → v3.0), `docs/decision_log.md` (`D-094`), `AGENTS.md`, `README.md`
- **Preserves:** Official department-submitted title (`D-024`), non-diagnostic safety claim boundary (PSD §6), zero-leakage governance invariants, and all completed source-development receipts (`B0`–`B5`, `PANNs`, `Model P`, `Cosine 5-NN`, `DEMAND` noise comparison).

---

## Context

By December 2026, the Argus repository had already completed and recorded a full offline model-selection ladder on the governed MIMII DUE Pump + DEMAND development pipeline:

- Classical, statistical, autoencoder, and pretrained baselines (`B0`, `B1`, `B2`, `B3`, `B4` PANNs MobileNetV1, `B5` Compact Depthwise-Separable CNN).
- Negative ablations faithfully retained (non-mean temporal pooling, per-section score standardisation, `Model P` compactness).
- Primary model-selection result: `B5` compact encoder (`45,131` parameters) + parent-distinct `Cosine 5-NN` + matched `DEMAND` noise training (`0.7300` clean / `0.7099` mean noisy ROC-AUC on the 120-recording source-development panel).
- Initial edge compression (`ONNX / Static INT8 + INT8 Bank`) and streaming-to-dashboard software modules.

Continuing to run further offline research matrices (e.g., cross-machine MIMII-DG benchmarks, DCASE 2026 two-channel stretch experiments, or additional ablation sweeps) would consume the remaining four months without delivering what matters most for an undergraduate Computer Systems Engineering FYP: a **real, working Raspberry Pi device running next to a live industrial machine and producing a real-time anomaly score**.

---

## Decision

1. **Freeze the offline research phase immediately.** No new offline ML experiments, hyperparameter sweeps, cross-machine dataset benchmarks, or two-channel stretch studies will be started. All existing recorded development results remain intact and serve as the quantitative **Model Selection & Justification** evidence in the thesis.
2. **Adopt a hybrid applied-edge direction (Plug-and-Play Live Pi Monitor + Frozen Selection Evidence).** All remaining execution focuses on delivering a complete, standalone, real-time Raspberry Pi acoustic anomaly monitoring appliance:
   - **Pure ONNX Runtime + NumPy edge inference** (removing PyTorch as a runtime requirement on the Raspberry Pi).
   - **Live microphone capture (`16 kHz` mono) with 2-second sliding-window score updates** so operators see real-time responsiveness on a running machine.
   - **On-device "Learn Normal" calibration (30–60 seconds)** so the Pi can be placed beside *any* rotating machine (motor, pump, fan, compressor), learn its local normal acoustic baseline into a local normal embedding bank, and compute a local quantile threshold automatically.
   - **Live auto-updating web dashboard** displaying current anomaly score, Normal / Inspect status, rolling score timeline, debounced inspection episodes, and Raspberry Pi health telemetry (CPU, RAM, temperature, latency, dropped frames).
   - **Offline resilience** via the existing crash-safe SQLite WAL outbox and systemd service packaging.
3. **Retain the official title and safety boundaries unchanged.** The department-submitted title (*Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring*) already covers live edge machine monitoring. The permitted operational claim remains strictly non-diagnostic:
   > *The observed machine sound is unusual relative to learned normal behaviour; inspection is recommended.*
4. **Retain all data-governance invariants.** Protected MIMII DUE roles (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`) remain sealed unless separately authorised; no metrics, hardware numbers, or live-machine results may ever be fabricated.
5. **Execute a 4-month completion plan (20 December 2026 – 19 April 2027)** governed by five engineering and field-validation gates (`Gate E1`–`Gate E5`), detailed in `docs/roadmap_4month_edge_completion.md`.

---

## Consequences

- **Positive:** Concentrates 100% of remaining engineering effort on a tangible, demonstrable Raspberry Pi hardware+software product while keeping the already-completed offline benchmarks as academic backing.
- **Positive:** Eliminates schedule risk from open-ended ML experimentation and heavy PyTorch ARM installations.
- **Trade-off / Limitation (stated honestly in thesis):** Because offline research is frozen at the completed source-development panel, no cross-machine MIMII-DG or DCASE 2026 two-channel benchmark claims will be made; real-machine evaluation will report measured operational latency, stability, false alarms per hour, and live score response without fabricating labelled physical fault recall.
