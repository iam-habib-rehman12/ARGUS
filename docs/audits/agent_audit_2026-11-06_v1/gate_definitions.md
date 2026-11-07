# Argus Project Quality Gates & Acceptance Criteria

**Document Purpose**: Defines the mandatory quality gates, formal entry criteria, quantitative pass/fail decision rules, failure fallbacks, and required sign-off authorities governing the Argus FYP development lifecycle.

---

## Gate Summary Table

| Gate ID | Name | Scheduled Target | Key Artifacts | Required Sign-Off Authority |
|---|---|---|---|---|
| **Gate 0** | Baseline & Scoring Governance Alignment | End of Week 2 | B4 join fix, ADR-009 signed, committed Day 39/40 exports | Lead Supervisor & All Students |
| **Gate 1** | Model P Domain Generalization Evaluation | End of Week 5 | `results/experiments/model_p_v1/`, paired bootstrap report | Student A (ML Lead) & Supervisor |
| **Gate 2** | Clean-Covariance Noise Robustness Gate | End of Week 7 | `results/experiments/noise_ladder_clean_ref_v1/` | Student B (Data Lead) & Supervisor |
| **Gate 3** | Architecture & Scoring Rule Formal Freeze | End of Week 9 | ADR-010, Git release tag `v0.9-arch-freeze` | Lead Supervisor (Mandatory) |
| **Gate 4** | Real-Audio INT8 Quantization Parity | End of Week 11 | Real-audio quantization receipt, parity report | Student C (Edge Lead) & Student A |
| **Gate 5** | Physical Edge Deployment & Soak Benchmark | End of Week 13 | 60-min soak log, Raspberry Pi latency report | Student C (Edge Lead) & Supervisor |
| **Gate 6** | Pre-Final-Test Prospective Governance Audit | End of Week 15 | `scripts/check_leakage.py` PASS, clean git tree | Full Faculty Panel / Supervisor |
| **Gate 7** | Final Test Evaluation & Thesis Freeze | End of Week 17 | Final evaluation receipt, `v1.0-final-evaluation` tag | External Examiner & Supervisor |

---

## Detailed Gate Specifications

### Gate 0: Baseline & Scoring Governance Alignment (End of Week 2)
- **Objective**: Eliminate all baseline comparison defects and ratify score standardisation governance.
- **Entry Criteria**:
  1. DEF-001 (B4 join bug) patched and verified by test.
  2. B4 models formally relabeled as random-weight baselines in all config, doc, and report files (DEF-002).
  3. `score_standardization.py` contradictory constants reconciled to Option A (`model_train_source_normal` only).
  4. ADR-009 signed by supervisor.
  5. Untracked Day 39/40 window export and ablation scripts committed to git.
- **Quantitative Pass/Fail Rule**:
  - `pytest -q` passes 100% (minimum 343 tests).
  - In `frozen_baseline_comparison.csv`, YAMNet and PANNs selection AUCs are distinct ($0.4486 \ne 0.5600$).
  - `git status --porcelain` is clean (excluding deliberately ignored items).
- **Failure Fallback**: If tests break due to legacy baseline assertions, update fixtures to reflect correct YAMNet metrics. Do not proceed to Model P training until Gate 0 passes.
- **Sign-off Role**: Academic Supervisor.

---

### Gate 1: Model P Domain Generalization Experimental Gate (End of Week 5)
- **Objective**: Determine whether domain-generalised normal training improves anomaly detection over B5.
- **Entry Criteria**:
  1. 4-arm × 3-seed training runs completed deterministically.
  2. Window scores exported using committed scripts.
  3. All scoring executed strictly on permitted development splits (`model_selection_source` and `threshold_calibration_source`).
- **Quantitative Pass/Fail Rule**:
  - Model P is accepted if: Paired bootstrap 95% confidence interval of $\Delta \text{AUC}_{\text{selection}} (\text{Model P} - \text{B5})$ strictly excludes zero ($\text{CI}_{\text{lower}} > 0.0$).
  - Section 02 calibration AUC must not degrade below 0.38.
- **Failure Fallback**: If Model P fails to statistically beat B5, the project formally adopts B5 as the primary architecture. The negative result is documented defensively in Chapter 4 of the thesis.
- **Sign-off Role**: Student A (ML Lead) & Academic Supervisor.

---

### Gate 2: Clean-Covariance Noise Robustness Gate (End of Week 7)
- **Objective**: Establish true noise augmentation benefit independent of test-time reference covariance shift.
- **Entry Criteria**:
  1. Clean-reference noise ladder completed across 5 SNR tiers (clean, 12dB, 6dB, 0dB, -6dB).
  2. Both control and treatment arms evaluate against reference covariances fitted strictly on clean `model_train_source_normal` embeddings.
- **Quantitative Pass/Fail Rule**:
  - Augmentation treatment must demonstrate non-negative mean $\Delta \text{AUC}$ across all tested SNR levels: $\Delta \text{AUC}_{\text{SNR}} \ge 0.0$.
  - At $-6\text{ dB}$, $\Delta \text{AUC} \ge +0.02$.
- **Failure Fallback**: If augmentation fails to provide gain under clean covariance, report the empirical boundary where noise augmentation ceases to generalize. Augmentation hyperparameters are frozen at clean baseline.
- **Sign-off Role**: Student B (Data/DSP Lead) & Academic Supervisor.

---

### Gate 3: Architecture & Scoring Rule Formal Freeze (End of Week 9)
- **Objective**: Finalize and lock the exact mathematical pipeline before embedded engineering begins.
- **Entry Criteria**:
  1. Outcomes of Gate 1 (Model P vs B5) and Gate 2 (Noise augmentation) fully documented.
  2. Retained scoring rule confirmed as `mean + none` based on Day 39 ablation evidence.
  3. Operating threshold value selected and frozen on `threshold_calibration_source`.
- **Quantitative Pass/Fail Rule**:
  - ADR-010 signed by all team members and supervisor.
  - Repository tagged with immutable git release `v0.9-arch-freeze`.
- **Failure Fallback**: No ambiguity permitted; if disagreement exists, the model with lower parameter count and fewer hyperparameters (B5) is selected automatically.
- **Sign-off Role**: Lead Supervisor (Mandatory).

---

### Gate 4: Real-Audio INT8 Post-Training Quantization Parity (End of Week 11)
- **Objective**: Verify that INT8 quantization maintains numerical and decision integrity on real machine audio.
- **Entry Criteria**:
  1. Frozen model converted via BN folding and post-training static/per-channel INT8 quantization.
  2. Evaluated against real spectrograms from `model_selection_source`.
- **Quantitative Pass/Fail Rule**:
  - Output embedding cosine similarity: $\cos(\mathbf{z}_{\text{FP32}}, \mathbf{z}_{\text{INT8}}) \ge 0.995$.
  - Performance degradation: $|\Delta \text{AUC}| = |\text{AUC}_{\text{FP32}} - \text{AUC}_{\text{INT8}}| \le 0.020$.
- **Failure Fallback**: If INT8 degrades AUC by $>0.02$, apply per-channel weight scaling or fallback to FP16 / dynamic quantization.
- **Sign-off Role**: Student C (Edge Lead) & Student A (ML Lead).

---

### Gate 5: Physical Edge Deployment & Hardware Soak (End of Week 13)
- **Objective**: Prove real-time execution and thermal stability on low-cost physical edge hardware.
- **Entry Criteria**:
  1. Model deployed to physical Raspberry Pi 4 / 3B+ (lab loan).
  2. Standalone audio frame inference pipeline operational on ARM64 Linux.
- **Quantitative Pass/Fail Rule**:
  - Latency: 95th percentile inference latency $p_{95} \le 350\text{ ms}$ per 2.0-second audio frame (real-time factor $\le 0.175$).
  - Memory: Peak RSS $\le 35\text{ MB}$.
  - Soak Stability: 60 minutes continuous looping inference with zero crashes, zero memory leaks, and CPU temperature $< 75^\circ\text{C}$.
- **Failure Fallback**: If Raspberry Pi 3B+ exceeds latency limit, migrate deployment target to Raspberry Pi 4 loaner.
- **Sign-off Role**: Student C (Edge Lead) & Academic Supervisor.

---

### Gate 6: Pre-Final-Test Prospective Governance Audit (End of Week 15)
- **Objective**: Certify complete zero-leakage compliance before breaking prospective test data seal.
- **Entry Criteria**:
  1. All software, backend API, and dashboard code fully tested and committed.
  2. Git working tree 100% clean (`git status` empty).
  3. Pre-test evaluation plan and single-shot evaluation script reviewed and locked.
- **Quantitative Pass/Fail Rule**:
  - `python scripts/check_leakage.py` returns `PASS` with zero protected records accessed.
  - Zero unstaged, untracked, or dirty files in working tree.
  - Written and signed authorization from FYP supervisor permitting test set execution.
- **Failure Fallback**: If any dirty files or potential leakage paths exist, access is strictly aborted. The test split is never unsealed until Gate 6 is signed.
- **Sign-off Role**: Full Faculty Examination Panel / Lead Supervisor.

---

### Gate 7: Final Test Evaluation & Thesis Freeze (End of Week 17)
- **Objective**: Execute prospective single-shot final benchmark and lock all research results.
- **Entry Criteria**:
  1. Gate 6 formally passed and signed.
  2. Single-shot script `run_final_test_evaluation.py` executed exactly once in supervisor presence.
- **Quantitative Pass/Fail Rule**:
  - Final metrics recorded on `final_source_test` and `final_target_test`.
  - Zero post-hoc parameter adjustments or re-runs permitted under any circumstance.
  - All metrics, receipts, and confusion matrices committed and tagged `v1.0-final-evaluation`.
- **Failure Fallback**: Final test metrics are reported faithfully regardless of outcome. In the event of target-domain degradation, the thesis analyzes domain shift bounds without claiming unmeasured generalisation.
- **Sign-off Role**: Lead Supervisor & External Examiner.
