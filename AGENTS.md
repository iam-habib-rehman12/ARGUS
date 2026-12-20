# AGENTS.md — Argus FYP Project Instructions

## Project

**Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**
Undergraduate Final Year Project at MUET Jamshoro (`DGNR-AAD-PSD-001` v3.0, `ADR-009`).

Argus is an applied **plug-and-play Raspberry Pi live industrial acoustic anomaly monitor** backed by frozen offline model-selection evidence (`B0`–`B5`, `PANNs`, `Cosine 5-NN`, `DEMAND` noise comparison). Offline ML experimentation is **frozen** as of `2026-12-19`: do not propose or run new offline training sweeps, dataset expansions, or ablation studies. All active engineering focuses on the 4-month edge completion plan (`docs/roadmap_4month_edge_completion.md`): live `16 kHz` microphone capture, 2-second sliding anomaly scoring, 30–60s on-device "Learn Normal" calibration, PyTorch-free ONNX Runtime INT8 execution on Raspberry Pi, offline-resilient SQLite outbox sync, a live auto-updating operator dashboard, and safe real-machine validation.

## Highest-Priority Principles

1. **Real-time edge reliability and honest measurement come before speculative features.**
2. Preserve all frozen data-governance invariants: never contaminate splits or touch sealed MIMII DUE test roles.
3. Never fabricate datasets, samples, labels, metrics, experiments, hardware measurements, or real-machine claims.
4. Keep the deployed pipeline deterministic, configuration-driven, and reproducible on both laptop and Raspberry Pi.
5. Prefer a smaller, verified, demo-ready implementation over speculative complexity.
6. Offline ML research is frozen (`ADR-009`) — keep existing recorded benchmarks intact as model-selection justification and focus on live Pi deployment.

## Permanent Project Invariants

### 1\. Forbidden Data Roles

Never read, fit, calibrate thresholds, or evaluate against protected data roles during development:

* **Normal-Validation**: `normal\_validation\_source` is strictly held out.
* **Target-Adaptation**: `reserved\_target\_adaptation\_normal` is strictly held out.
* **Final-Test**: `final\_source\_test` and `final\_target\_test` are strictly protected.
The untouched final test set must never influence model selection, architecture tuning, or threshold calibration.

### 2\. The `development\_cache\_write` Lineage Check

Every feature extraction, log-mel cache, or dataset window must pass the lineage guard:

* All training inputs must originate strictly from `model\_train\_source\_normal` with verified provenance.
* Parent-recording identity, byte-level SHA-256 hashes, and sample bounds must be preserved.
* No cache or artifact may be written without explicit parent-lineage validation.

### 3\. Clean-Working-Tree Commit Rule

* Gate verification and committed-builder replays must execute from a clean working tree (`git status` contains no unstaged or dirty changes affecting the replay).
* Commit messages must follow project conventions (`feat:`, `test:`, `exp:`, `fix:`, `docs:`).
* Never commit raw datasets, credentials, `.env` files, or binary model exports (`.onnx`, `.pt`, `.pkl`).

## Non-Goals

Do NOT implement or claim:

* exact mechanical fault diagnosis without ground-truth physical labels;
* remaining useful life (RUL) prediction;
* guaranteed failure prevention or replacement of qualified human engineers;
* industrial or safety certification.

The system reports anomalous acoustic behavior and recommends inspection; it does not diagnose specific internal mechanical failures unless explicitly supported by verified data.

## Modular Codex Skills

Procedural, multi-step routines are maintained in `.codex/skills/` and loaded only when triggered:

* **Committed Replay**: `.codex/skills/committed-builder-replay/SKILL.md` (hash audits, clean-tree replay).
* **Gate Reviews**: `.codex/skills/daily-gate-review/SKILL.md` (daily markdown schema and acceptance).
* **Diagnostic Analysis**: `.codex/skills/diagnostic-mode/SKILL.md` (read-only investigations on train/selection).
* **Edge Profiling**: `.codex/skills/edge-profiling-gate/SKILL.md` (synthetic tensor, peak RAM, MACs, INT8 ops).
* **Noise Lineage**: `.codex/skills/noise-lineage-audit/SKILL.md` (parent-safe isolation of environmental noise).

## Research Integrity \& Definition of Done

Any report, metric, or notebook must clearly distinguish measured results from placeholders. Never claim improvements without recorded experiment tables. If an experiment yields negative or inconclusive results, record them faithfully.

A task is complete only when:

1. implementation is present and testable;
2. all relevant unit and integration tests pass;
3. no data leakage is introduced and permanent invariants are upheld;
4. configuration is reproducible and documentation is updated;
5. the change is focused and ready for review.

