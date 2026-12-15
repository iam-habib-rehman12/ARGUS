# Argus single-shot final evaluation protocol

- Status: **PROPOSED — NOT AUTHORISED. NOT EXECUTED.**
- Gate: `PSD-G6` (first and only use of the protected final partition)
- Policy declaration: `configs/leakage/mimii_due_pump_final_v1.toml`
- Gate implementation: `src/argus/governance/final_evaluation_gate.py`
- Driver: `scripts/run_final_evaluation.py`
- Frozen state batch: `outputs/b5_paired_fit_launch_v1/frozen/freeze.json`
- Prepared: 2026-12-14

This document is the **reviewed plan** that a Gate 6 authorization must bind to
by SHA-256. Editing this file changes the digest and invalidates any existing
authorization. That is intentional.

## 1. What this evaluation does

Scores the protected final partition exactly once with the six frozen B5 states
(three paired seeds × clean-trained control and DEMAND-augmented treatment),
using the thresholds fitted during development. It produces:

- source-domain (`final_source_test`, n = 360) and target-domain
  (`final_target_test`, n = 600) metrics per arm and seed;
- the source-minus-target **domain gap** (Δ_domain) for both co-primary
  endpoints;
- per-section breakdowns, including sections that perform weakly.

It does **not** retrain, refit references, recalibrate thresholds, select a
model, tune an SNR, or compare candidate scorers. It is a measurement, not a
search.

## 2. Frozen inputs

| Element | Binding |
|---|---|
| Encoder states | `freeze.json` → 6 `.npz` files, each SHA-256 pinned in the freeze |
| Input normaliser | per-mel mean/scale inside each `.npz`; shared across arms per seed |
| Section references | per-section center + precision inside each `.npz` |
| Thresholds | fitted from 60 clean calibration normals; stored per arm/seed |
| Scoring rule | `mean:none` — arithmetic mean of five window scores, no standardisation |
| Rejected alternatives | cosine 5-NN (source-development only), Model P (failed its screen) |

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
- The Day 7/8/12 builder-module drift remains an open provenance finding; this
  evaluation does not depend on those three receipts.
- Three frozen-receipt smoke checks remain failing by design pending that
  finding's disposition.
- Real INT8 integer-runtime parity and physical edge measurements are outside
  this protocol.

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
