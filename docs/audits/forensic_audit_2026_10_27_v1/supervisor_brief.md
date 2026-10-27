# Supervisor Brief — Argus / PumpGuard Edge

**Date:** 2026-10-27  
**Audit:** `forensic-audit-2026-10-27-v1`  
**Repository:** `main` @ `bb6e8d7` (Day 40 work committed mid-audit; the Day 40 report still anchors to `a473eca`)  
**Prepared for:** FYP supervisor, Department of Computer Systems Engineering, MUET Jamshoro

---

## 1. Current state in one paragraph

The team has built a strong, auditable data and software foundation: a 4,209-recording MIMII DUE pump split, a hash-pinned 14,700-window log-mel cache, leakage guards, classical baselines B0–B3, a compact CNN B5, a DEMAND augmentation experiment, and 337 passing tests. The research evidence is much weaker than the engineering. No target-domain evaluation, no real quantisation run, no physical edge measurement, and no backend exist. The proposed domain-generalisation model has never been trained. The latest Day 40 report contains a result that is not what it claims to be.

---

## 2. The three findings that require your attention

### Finding 1 — Baseline B4 is not pretrained

The Day 40 report presents "pretrained YAMNet" and "pretrained PANNs" results. In fact, no pretrained weights were loaded. The code falls back to deterministic random initialisation when no checkpoint is configured, and the run metadata records `deterministic_frozen_init:seed_22082026`. There is no checkpoint on disk. The two encoders are also reduced topologies (199k and 1.24M parameters), not the published models.

**What this means:** the "compact CNN versus pretrained embeddings" comparison — a planned thesis claim — has not been made. The existing B4 rows can be kept only as a `B4-RandomFrozen` control.

### Finding 2 — The B4 table duplicates one model's results

A reporting join bug makes YAMNet and PANNs appear identical (`0.5600` selection AUC). The per-method artifact shows YAMNet is actually **0.4486** on selection and **0.4847** on calibration — below chance. This is a reporting defect, not a model defect, but the published table is wrong.

### Finding 3 — The B5 temporal-aggregation result was never produced

The report says BLK-001/BLK-002 are resolved. They are not. The exported window-score tables contain only B1, B3, B4-YAMNet, and B4-PANNs. B5 — the model the team intends to deploy — has **zero** window scores, and its code still collapses windows to a mean before writing results. The temporal-aggregation question is therefore untested on the primary model.

---

## 3. What is genuinely solid

- Data provenance and leakage controls are unusually good for an FYP. The split has 4,209 unique recordings, 4,209 unique hashes, and a documented lineage limitation (parent sessions unknown).
- B1 and B3 window scores reproduce the frozen recording scores bit-for-bit.
- The full test suite passes: 337 tests in 110 seconds.
- Negative results are recorded honestly: B3 does not beat B2; B5 does not beat B1 with statistical confidence.
- No protected role has been accessed. The final test remains sealed.

---

## 4. What the team should do next (one action)

**Repair the B5 window-score export and re-run the pre-registered 3×5×2 temporal-aggregation / standardisation ablation on B5 across 3 seeds × 2 arms × 5 conditions, from a clean committed tree, with the decision rule frozen before results.**

Why this one:

- It is the cheapest action that unblocks every downstream experiment.
- It corrects a false claim in the latest report.
- It produces the artifact needed to diagnose the Section 02 failure.
- It forces a committed, replayable run and a pre-registered decision.

It outranks the alternatives:

- **B4 pretrained rerun** is secondary and needs external weights and sign-off.
- **Model P training** is the core contribution but is blocked by an unfrozen scoring rule.
- **Noise ladder** is confounded until the clean-reference covariance protocol is fixed.
- **Hardware and dashboard** are downstream of a validated software MVP.

---

## 5. Decision requested from the supervisor

1. **Approve the correction of the Day 40 record** (B4 relabelled as random-init; B4 table regenerated; BLK-001/002 marked open for B5).
2. **Approve ADR-009** for the score-standardisation fit role. The choice is between:
   - Option A: fit the standardiser on `model_train_source_normal` (n≈900/section), threshold on `threshold_calibration_source`;
   - Option B: fit both on `threshold_calibration_source` (n=20/section), as PSD §14 permits.
   The audit recommends Option A for stability, with Option B reported as a diagnostic. Option B's calibration metrics are in-sample and its FPR is unstable.
3. **Confirm that Model P training, the noise ladder, quantisation on real audio, hardware purchase, and the dashboard remain paused** until the B5 scoring decision is signed.

---

## 6. Honest assessment of the thesis timeline

The project is not on a path to a defensible final test yet. The central question — does noise augmentation plus domain-generalised training plus compression generalise to unseen conditions on low-cost hardware? — currently has evidence for only the first clause, and that evidence is seed-fragile and confounded. The team has time to fix this, but only if it stops adding models and reports and starts closing the evaluation loop.

The next two weeks should produce **one** thing: a frozen B5 scoring rule with an auditable window-score artifact. Everything else waits.

---

## 7. Documents in this audit

- `whole_project_audit.md` — full evidence-based assessment
- `critical_findings.md` — confirmed, suspected, and missing evidence
- `immediate_action_decision.md` — the chosen action, procedure, and acceptance criteria
- `research_claim_evidence_matrix.csv` — 12 claims and their status
- `14_day_execution_plan.md` — dependency-aware schedule for three students
- `supervisor_brief.md` — this document

No source code, dataset, manifest, checkpoint, or frozen result was modified during the audit. The test suite was executed read-only; no experiment was launched.
