# Defect Prioritization & Decision Matrix

**Document Purpose**: Multi-criteria ranking and triage of top engineering and scientific defects identified in the Argus repository forensic audit.  
**Scoring Model**: Each defect is evaluated on a 1–5 integer scale across seven independent dimensions (maximum score = 35):
1. **Validity Impact (VI)**: Extent to which the defect invalidates thesis scientific claims (5 = fatal invalidation; 1 = cosmetic).
2. **Critical-Path Importance (CP)**: Necessity for enabling downstream tasks (5 = complete critical-path block; 1 = optional leaf).
3. **Information Gain (IG)**: Degree to which fixing the defect clarifies ambiguous project state (5 = high clarity; 1 = low clarity).
4. **Reproducibility Value (RV)**: Contribution to committed-replay and audit compliance (5 = essential for hash replay; 1 = low replay impact).
5. **Dependency Resolution (DR)**: Number and severity of downstream defects unblocked (5 = unblocks major tree; 1 = leaf defect).
6. **Implementation Cost (IC / Inverse Effort)**: Tractability of fix (5 = trivial <2 person-hours; 3 = moderate 4–8h; 1 = heavy >20h).
7. **Delay Risk (DRisk)**: Compounding schedule risk if deferred (5 = exponential schedule debt; 1 = negligible delay risk).

---

## 1. Prioritization Ranking Matrix

| Rank | Defect ID | Defect Title | VI | CP | IG | RV | DR | IC | DRisk | Total Score | Action Priority |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **1** | **DEF-001** | B4 comparison table duplicates PANNs rows for YAMNet | 5 | 5 | 5 | 5 | 4 | 5 | 5 | **34** | **Immediate (Week 1)** |
| **2** | **DEF-002** | B4 encoders use random-init weights without pretrained checkpoints | 5 | 5 | 5 | 5 | 4 | 4 | 5 | **33** | **Immediate (Week 1)** |
| **3** | **DEF-006** | Contradictory fit role definitions in `score_standardization.py` | 4 | 5 | 4 | 5 | 5 | 5 | 4 | **32** | **Immediate (Week 1)** |
| **4** | **DEF-007** | ADR-009 unsigned and misattributed as ADR-001 | 4 | 5 | 4 | 5 | 4 | 5 | 4 | **31** | **Immediate (Week 1)** |
| **5** | **DEF-005** | Contradictory noise effect direction in `evidence_audit.md` vs CSV | 5 | 4 | 5 | 4 | 3 | 5 | 4 | **30** | **Immediate (Week 1)** |
| **6** | **DEF-003** | Day 40 `report.json` git commit anchor lacks producing code | 4 | 4 | 4 | 5 | 4 | 5 | 4 | **30** | **Immediate (Week 1)** |
| **7** | **DEF-011** | Uncommitted B5 window export and scoring ablation artifacts | 4 | 4 | 4 | 5 | 4 | 4 | 4 | **29** | **Sprint 1 (Week 1-2)** |
| **8** | **DEF-004** | Day 37 noise augmentation confounded by asymmetric covariance | 5 | 5 | 5 | 4 | 4 | 2 | 4 | **29** | **Sprint 2 (Week 5-7)** |
| **9** | **DEF-008** | B5 parameter count inconsistent across documentation (45k/38k/34k) | 3 | 4 | 4 | 4 | 3 | 5 | 3 | **26** | **Sprint 1 (Week 1-2)** |
| **10** | **DEF-014** | Missing real-audio INT8 post-training quantization parity | 4 | 4 | 4 | 3 | 3 | 2 | 4 | **24** | **Sprint 3 (Week 9-11)** |

---

## 2. Tie-Break & Ranking Justifications

### DEF-005 vs. DEF-003 (Score: 30)
- **Resolution**: DEF-005 outranks DEF-003 because DEF-005 directly misrepresents experimental data in the primary research roadmap (claiming noise augmentation caused a regression when the committed CSV proves a positive gain). Correcting false empirical claims to supervisor and examiners takes precedence over metadata commit re-anchoring.

### DEF-011 vs. DEF-004 (Score: 29)
- **Resolution**: DEF-011 outranks DEF-004 on immediate execution priority because DEF-011 (committing the already generated B5 window export and scoring ablation artifacts) requires only 2 hours of git staging and validation, immediately securing the experimental proof that `mean + none` is the optimal scoring policy. DEF-004 (re-running the clean-reference noise ladder) requires 12 person-hours and training runs scheduled in Sprint 2.

---

## 3. Top 5 Defect Remediation Summaries

### 1. DEF-001: Fix B4 Baseline Table Join Bug
- **Root Cause**: `_build_baseline_summary_row` in `src/argus/models/pretrained_b4_development.py` indexed baseline summary dictionary by `section` rather than `(method_id, section)`.
- **Consequence**: PANNs metrics (selection AUC 0.5600) silently overwrote YAMNet metrics (true selection AUC 0.4486), creating false published comparisons.
- **Fix**: Update dictionary key to `(row["method_id"], row["section"])` and regenerate `frozen_baseline_comparison.csv`. Fix effort: 2.0 person-hours.

### 2. DEF-002: Re-label B4 Baselines as Deterministic Random Feature Projections
- **Root Cause**: No pretrained AudioSet weights were downloaded or integrated; `weights_provenance` was hardcoded to `deterministic_frozen_init:seed_22082026`.
- **Consequence**: Claiming these represent "pretrained YAMNet and PANNs transfer learning" is scientifically false.
- **Fix**: Update documentation, ADR, and report labels to designate B4 as "Random-Weight Frozen Feature Baselines (Untrained Topology Control)". Fix effort: 4.0 person-hours.

### 3. DEF-006: Reconcile Contradictory Fit Roles in `score_standardization.py`
- **Root Cause**: `threshold_calibration_source` is declared in `PERMITTED_STANDARDIZER_FIT_ROLES` (line 36) and simultaneously in `FORBIDDEN_FIT_ROLES` (line 44).
- **Consequence**: Ambiguity in data governance enforcement; potential leakage if calibration normals are used for standardizer fitting.
- **Fix**: In accordance with Option A of ADR-009, restrict `PERMITTED_STANDARDIZER_FIT_ROLES` exclusively to `("model_train_source_normal",)`. Fix effort: 1.5 person-hours.

### 4. DEF-007: Supervisor Ratification of ADR-009
- **Root Cause**: ADR-009 remains in "Proposed" status with an empty signature table; previous documents incorrectly cited ADR-001.
- **Consequence**: The mathematical rule for score standardisation fitting and the decision to retain unstandardized scores (`none`) lack formal architectural authority.
- **Fix**: Supervisor reviews and signs ADR-009 approving Option A (`model_train_source_normal` only) and the ablation conclusion (`none`). Fix effort: 2.0 person-hours.

### 5. DEF-005: Correct Noise Augmentation Reporting Direction in Roadmap
- **Root Cause**: `docs/roadmap_2026_10_to_2027_03/evidence_audit.md` (line 89) inverted the Day 37 augmentation numbers (`0.6456 vs 0.6396 clean`) and claimed negative delta (`-0.006 to -0.025`).
- **Consequence**: Readers are told augmentation degraded performance, whereas `snr_degradation_metrics.csv` proves positive gains across all SNR tiers (+0.0077 clean, +0.0259 0dB, +0.0458 -6dB).
- **Fix**: Edit `evidence_audit.md` to match the exact 3-seed means from `snr_degradation_metrics.csv`. Fix effort: 2.0 person-hours.
