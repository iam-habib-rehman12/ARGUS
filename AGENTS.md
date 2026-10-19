# AGENTS.md — Argus FYP Project Instructions

## Project

**Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**
Undergraduate Final Year Project at MUET Jamshoro.

Argus learns normal machine acoustic patterns, detects acoustically unusual behavior, evaluates robustness to ambient noise and generalization to unseen domains, and runs compact models on low-cost edge hardware backed by a lightweight FastAPI monitoring service.

## Highest-Priority Principles

1. **Evaluation validity comes before feature count.**
2. Prevent data leakage: machine-ID, recording, temporal, environmental, and split contamination.
3. Never fabricate datasets, samples, labels, metrics, experiments, hardware measurements, or claims.
4. Keep all experiments reproducible, hash-pinned, and configuration-driven.
5. Prefer a smaller, verified implementation over speculative complexity.
6. Treat Codex as an implementation assistant, not the researcher or decision-maker.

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

