# Argus single-shot final evaluation protocol

- Status: **PROPOSED — NOT AUTHORISED. NOT EXECUTED.**
- Gate: `PSD-G6` (first and only use of the protected final partition)
- Policy declaration: `configs/leakage/mimii_due_pump_final_v1.toml`
- Gate implementation: `src/argus/governance/final_evaluation_gate.py`
- Driver: `scripts/run_final_evaluation.py`
- Frozen state batch: `outputs/b5_paired_fit_launch_v1/frozen/freeze.json`
- Frozen cosine 5-NN deployment banks: `results/experiments/b5_knn_deployment_v1/manifest.json` (`outputs/b5_knn_deployment_v1/`) and `results/experiments/b5_knn_noise_v1/summary.json`
- Prepared: 2026-12-16 (revised before any Gate 6 authorization existed)

This document is the **reviewed plan** that a Gate 6 authorization must bind to
by SHA-256. Editing this file changes the digest and invalidates any existing
authorization. That is intentional.

## 1. What this evaluation does

Scores the protected final partition (`final_source_test`, n = 360;
`final_target_test`, n = 600) **exactly once** in a single simultaneous pass
across the pre-frozen 3-seed paired B5 states (`22082026`, `22082027`,
`22082028`), using the references, normal banks, and thresholds fitted strictly
on clean source development data before Gate 6:

1. **Primary Deployment Candidate Family (`cosine_5nn`, FP32 & Static INT8):**
   - Clean-trained B5 + parent-distinct Cosine 5-NN (`b5_knn_deployment_v1`
     banks and clean thresholds), evaluated in both native/exported FP32 and
     static calibrated INT8 (`QuantizedNormalNeighborBank` + static INT8 encoder);
   - DEMAND noise-trained B5 + parent-distinct Cosine 5-NN (`b5_knn_noise_v1`
     clean-fitted banks and clean thresholds), evaluated in FP32 and static INT8.
2. **Matched Parametric Reference Control (`mahalanobis`, FP32):**
   - Clean-trained and DEMAND noise-trained B5 + section-conditional Ledoit–Wolf
     shrinkage Mahalanobis (`freeze.json` centers, precisions, and clean
     thresholds).

It produces:

- source-domain (`final_source_test`, n = 360) and target-domain
  (`final_target_test`, n = 600) metrics per pre-frozen arm, scorer, precision,
  and seed;
- the source-minus-target **domain gap** (Δ_domain) for both co-primary
  endpoints (`roc_auc` and `standardized_pauc_max_fpr_0.1`);
- FP32-versus-INT8 target-domain metric drift (PSD §25 / `H5`);
- per-section breakdowns (`00`, `01`, `02`), including sections that perform
  weakly.

It does **not** retrain, refit references, recalibrate thresholds, select a
winning model post-hoc, tune an SNR, or sweep neighbor counts. Every pre-frozen
cell is reported unconditionally. It is a measurement, not a search.

## 2. Frozen inputs

| Element | Binding |
|---|---|
| Encoder states | `freeze.json` → 6 `.npz` files (3 seeds × clean control / DEMAND treatment), each SHA-256 pinned |
| Input normaliser | per-mel mean/scale inside each `.npz`; shared across arms per seed |
| Cosine 5-NN normal banks (primary) | parent-distinct 900-parent/section clean training banks (`b5_knn_deployment_v1` & `b5_knn_noise_v1`) + deterministic `QuantizedNormalNeighborBank` (`int8`) |
| Mahalanobis references (control) | per-section center + Ledoit–Wolf precision inside each `.npz` |
| Static INT8 activation scales | percentile scales calibrated strictly on `model_train_source_normal` (`b5_onnx_int8_parity_v1.toml`) |
| Thresholds | fitted strictly from the 60 clean `threshold_calibration_source` normals (`0.10` FPR cap); frozen prior to Gate 6 |
| Scoring & aggregation rule | `mean:none` — arithmetic mean of five 2-second window scores, no score standardisation |
| Rejected development alternatives | Model P center-compactness (`RETAIN_CLEAN_B5_CONTROL`), non-mean window pooling, PANNs fine-tuning/PCA |

The freeze is verified by `verify_paired_freeze`, which re-derives every
fingerprint and refuses any digest mismatch before scoring begins.

## 3. Roles and permissions

| Role | Permitted use |
|---|---|
| `final_source_test` (n = 360) | Score once for reporting; never fits anything |
| `final_target_test` (n = 600) | Score once for reporting; never fits anything |
| `normal_validation_source` (n = 300) | **Not used by this protocol** |
| `reserved_target_adaptation_normal` (n = 9) | **Not used by this protocol** |

Permissions are declared in the final policy file and enforced at runtime by
the gate module. The development policy (`argus-development-access-v2`)
continues to reject both final roles; that rejection is not modified.

## 4. Preconditions enforced by the gate

All of the following are re-derived independently at run time:

1. A structurally valid authorization record exists, naming this exact gate,
   declaring `gate6_passed: true`, `single_shot: true`, and
   `real_data_execution_enabled: true`.
2. The authorization's `protocol_digest` equals the SHA-256 of **this file**.
3. `HEAD` equals the authorization's `producing_commit`.
4. `git status --porcelain --untracked-files=all` is empty.
5. The v2 leakage report exists, is `argus-leakage-guard-v2`, passes, and
   records **no prior final access**.
6. The frozen Day 7 v1 leakage artifact still carries its original guard
   identity (preservation check).

Any single failure refuses execution and prints every failing check.

## 5. Single-shot accounting

- One execution. A second invocation is refused by the presence of a completed
  receipt at `outputs/final_evaluation_v1/`.
- A failed or partial run is **retained**, not silently retried.
- The receipt records: authorization identity, protocol digest, producing
  commit, environment, freeze digest, per-cell metrics, and the Δ_domain values.

## 6. Statistical scope

Metrics are **descriptive** for the fixed frozen models on the fixed protected
partition. The protocol makes no population-level generalisation claim, no
significance claim, and no multiplicity-corrected inference. Uncertainty
targets adopted in the D4/D5 record remain conditional on the fixed trained
models and realised mixtures.

Undefined cells (missing class in a section) are reported with an explicit
reason and are **not** dropped, imputed, or renormalised. A required undefined
cell blocks the affected aggregate.

## 7. Permitted claims after execution

- Observed anomaly-ranking performance of the frozen arms on the protected
  source and target partitions.
- The measured source-minus-target gap for both co-primary endpoints.
- Section-level heterogeneity, including weak or inverted sections.

## 8. Prohibited claims

- Mechanical fault diagnosis, root-cause attribution, or remaining useful life.
- Guaranteed failure prevention, or replacement of qualified engineers.
- Industrial or safety certification.
- "Unseen machine generalisation" beyond what the recorded split actually
  supports; recording/session/machine dependence remains incompletely verified.
- Any statement that the final partition informed model selection.

## 9. Known limitations carried into this evaluation

- Physical recording/session/machine lineage is incompletely established for
  both partitions.
- The Day 7/8/12 builder-module evolution is formally disposed in
  `docs/audits/provenance_day7_day8_day12_builder_drift_2026_12_14_v1/disposition.md`
  with preserved historical bytes and an active `argus-leakage-guard-v2` report
  at `data/splits/mimii_due_pump_development_v2.leakage.json`.
- Separate few-shot target-normal bank adaptation (`ADR-003`, using the 9
  recordings in `reserved_target_adaptation_normal`) remains excluded from this
  strict zero-shot `strict_source_only_dg` evaluation and may only be run as a
  separately labelled post-Gate-6 secondary protocol if authorized.
- Physical edge hardware latency and local normal-operation false-alarm
  measurements are reported separately under `EXP-10`.

## 10. Why this exists

Gate 6 requires a reviewed, lockable evaluation plan. Before this document,
none existed, and no code could accept a final-access operation. This protocol
and the accompanying gate module make the preconditions explicit and
machine-checkable so that a written authorization has something specific to
bind to.

Preparing this plan authorises nothing. Executing it requires a signed
authorization record at
`docs/audits/final_evaluation_v1/authorization.json` whose `protocol_digest`
matches this file.
