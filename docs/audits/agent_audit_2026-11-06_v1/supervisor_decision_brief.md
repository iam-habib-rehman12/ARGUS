# Supervisor Decision Brief: Project Argus (PumpGuard Edge)

**Date**: 2026-11-06  
**To**: Academic Supervisor, Department of Computer Systems Engineering, MUET Jamshoro  
**From**: Forensic Audit Team & ML Safety Architecture Review  
**Subject**: Forensic Status Audit, Defect Prioritization, and Immediate Decision Requirements  

---

## 1. Executive Summary & True Project State

Argus (PumpGuard Edge) possesses an exceptionally disciplined data governance framework. The zero-leakage protocol has successfully protected all 960 final test recordings and 300 validation normal recordings; the automated test suite stands at **343 / 343 passing unit and integration tests**; and frozen baseline score receipts reproduce bit-for-bit.

However, a critical gap exists between the **research claims** in project documentation and the **actual empirical artifacts** on disk:

1. **Model P Is Untrained**: The domain generalization mechanism (`SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss`) intended to form the project’s primary scientific contribution has never been trained or evaluated.
2. **Noise Augmentation Is Confounded**: The Day 37 experiment fitted its evaluation reference covariance on post-augmentation embeddings for the treatment arm while using clean embeddings for the control arm, confounding acoustic representation learning with test-time covariance adaptation.
3. **The B4 Baseline Flaw (Critical Integrity Defect)**: The "pretrained" B4 baselines (YAMNet and PANNs) used deterministic random weights without external AudioSet checkpoints. Furthermore, a dictionary join bug in `_build_baseline_summary_row` duplicated PANNs metrics over YAMNet, masking the fact that YAMNet achieved a below-chance selection AUC of `0.4486`.
4. **Premature Engineering Scope**: Physical edge hardware has not been benchmarked (profiling has been purely simulated on a host PC), and the FastAPI backend and dashboard do not exist.

The project is structurally healthy, well-tested, and fully recoverable within the proposed 22-week roadmap without budget overruns.

---

## 2. Three Critical Decisions Requiring Immediate Supervisor Sign-Off

### Decision 1: Ratification of ADR-009 (Score Standardisation Governance & Ablation Retention)
- **Context**: The Day 39 pre-registered scoring ablation (6,000 evaluated metric cells) demonstrated that score standardisation (`zscore`, `iqr`) failed to resolve the Section 02 ranking failure and inflated false positive rates above 10%. The formal recommendation is to retain unstandardized scores (`none`) with `mean` temporal aggregation.
- **Supervisor Action Required**: Formally sign `docs/decisions/ADR-009-score-standardisation-fit-role.md` approving **Option A**:
  - Restrict `PERMITTED_STANDARDIZER_FIT_ROLES` strictly to `("model_train_source_normal",)`.
  - Reconcile contradictory constants in `src/argus/evaluation/score_standardization.py` (DEF-006).
  - Ratify `mean + none` as the frozen scoring rule for all downstream experiments.

### Decision 2: Relabeling B4 Baselines as Random-Weight Architectural Controls
- **Context**: B4 cannot honestly be claimed as a "pretrained AudioSet transfer learning baseline" because no pretrained weights were loaded (DEF-002). Downloading and fine-tuning external multi-megabyte PyTorch checkpoints introduces out-of-domain weight provenance risks and CPU training bottlenecks.
- **Supervisor Action Required**: Authorize relabeling B4 across all documentation, tables, and thesis chapters as **"Frozen Random-Weight Feature Baselines (Untrained Topology Controls)"**. Concurrently approve the one-line dictionary key fix in `_build_baseline_summary_row` (`(method_id, section)`) to accurately report YAMNet's true selection AUC (`0.4486`).

### Decision 3: Experimental Freezes and Engineering Scope Moratorium
- **Context**: Students are at risk of premature expenditure (purchasing edge hardware before model selection) and premature software development (building web dashboards around an unfrozen model). Concurrently, essential Day 39/40 window export and ablation receipts sit uncommitted in the working tree.
- **Supervisor Action Required**:
  1. Authorize staging and committing `results/experiments/b5_window_export_v1/` and `results/experiments/b5_scoring_ablation_v1/`.
  2. Impose a formal moratorium: **Zero hardware purchases and zero web/dashboard code until Gate 3 (Week 9 Architecture Freeze)**.
  3. Direct Student C to utilize campus laboratory loaner hardware (Raspberry Pi 4 / 3B+) as the primary deployment target, reserving the PKR 35,000 budget ceiling as an emergency fallback.

---

## 3. The Single Next Action

> **Next Action**: Supervisor formally executes the sign-off block in `docs/decisions/ADR-009-score-standardisation-fit-role.md` approving Option A, thereby unlocking Sprint 1 (Week 1–2) for Student A and Student B to commit the baseline integrity patch and uncommitted ablation receipts.

*Rationale*: This action immediately resolves the top three P0 integrity defects (DEF-001, DEF-002, DEF-006, DEF-007), brings the repository into 100% committed-replay compliance, and clears the path for the clean-tree training of Model P.
