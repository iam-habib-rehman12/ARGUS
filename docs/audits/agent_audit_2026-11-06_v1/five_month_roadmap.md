# Argus / PumpGuard Edge — Five-Month Research & Engineering Roadmap

**Planning Horizon**: 2026-11-06 to 2027-04-09 (22 Weeks)  
**Budget Ceiling**: PKR 50,000 (Target: PKR 25,000–35,000; hardware purchase deferred to Week 9)  
**Hardware Strategy**: Campus lab loaner Raspberry Pi 4 / 3B+ as primary; commercial purchase only if lab equipment is unavailable.  
**Team Structure**:
- **Student A (ML & Statistics Lead)**: Model P training, loss functions, statistical inference, paired bootstrap.
- **Student B (Data, DSP & Governance Lead)**: Split invariants, noise pipeline, feature caches, committed receipts, leakage audits.
- **Student C (Edge & Systems Lead)**: INT8 quantization parity, ARM edge benchmarking, FastAPI service, monitoring dashboard.

---

## 1. 22-Week Master Work Breakdown Structure

| Week | Task | Owner | WP_ID | Defect_Dep | Files | Deliverable | Acceptance Criteria | Runnable Verification Command | Effort | Top Risk | Review Gate |
|---|---|:---:|:---:|:---:|---|---|---|---|:---:|---|:---:|
| **W01** | Baseline integrity patch & ADR-009 sign-off | A / B | WP-1.2 | DEF-001, DEF-002, DEF-006, DEF-007 | `src/argus/models/pretrained_b4_development.py`, `src/argus/evaluation/score_standardization.py`, `docs/decisions/ADR-009-score-standardisation-fit-role.md` | B4 join fix committed, B4 relabeled as random-weight baselines, contradictory fit constants removed, ADR-009 signed | B4 comparison table has distinct YAMNet/PANNs rows; `PERMITTED_STANDARDIZER_FIT_ROLES` contains only `model_train_source_normal`; pytest passes | `pytest -q && python -c "from argus.evaluation.score_standardization import PERMITTED_STANDARDIZER_FIT_ROLES; assert len(PERMITTED_STANDARDIZER_FIT_ROLES)==1"` | 12 h | Breaking legacy baseline test assertions; resolve via fixture update | Gate 0 |
| **W02** | Day 39/40 artifact commit & documentation alignment | B | WP-1.2 | DEF-003, DEF-005, DEF-008, DEF-010, DEF-011 | `docs/roadmap_2026_10_to_2027_03/evidence_audit.md`, `results/experiments/b5_window_export_v1/`, `results/experiments/b5_scoring_ablation_v1/` | Untracked Day 39/40 window export and ablation committed; evidence_audit.md corrected to positive noise delta; param count unified to 45,131 | Git working tree clean; replayed B5 development score SHA matches Day 37 frozen value | `git status --porcelain | grep -v '?' && python scripts/check_repository.py` | 10 h | Git tracking of large score CSVs; ensure LFS/size limits respected | Gate 0 |
| **W03** | Model P training driver & loss integration | A | WP-2.1 | DEF-007 | `src/argus/models/due_demand_b5.py`, `scripts/run_model_p_experiment.py`, `configs/experiments/model_p_v1.toml` | 4-arm training driver integrating `SectionBalancedBatchSampler` and `SectionCenterCompactnessLoss` | Smoke training on seed 22082026 completes 2 epochs deterministically without gradient explosion | `pytest tests/models/test_model_p_training.py -q` | 18 h | Unstable center loss gradient dynamics; clamp center margin | Gate 1 |
| **W04** | Model P 4-arm 3-seed experimental execution | A | WP-2.1 | — | `results/experiments/model_p_v1/` | Complete 4-arm × 3-seed training runs (Control, Sampler, Center, Combined); window scores exported | 12 trained checkpoints; all scores computed strictly on `model_selection_source` and `threshold_calibration_source` | `python -c "import pandas as pd; df=pd.read_csv('results/experiments/model_p_v1/development_scores.csv'); assert len(df)==12*120"` | 20 h | Long training time on CPU laptops (~1.5h/run = 18h total); batch overnight | Gate 1 |
| **W05** | Model P statistical evaluation & ablation report | A / B | WP-2.1 | DEF-012, DEF-013 | `results/experiments/model_p_v1/experiment_report.md`, `decision.json` | Paired bootstrap analysis (n=10,000) comparing Model P vs B5; Section 02 per-role breakdown | Decision signed: does Model P achieve statistically significant AUC gain (CI excludes 0) over B5? | `python -c "import json; d=json.load(open('results/experiments/model_p_v1/decision.json')); assert 'retained_model' in d"` | 14 h | Model P fails to beat B5; fallback policy activates B5 as primary | Gate 1 |
| **W06** | Clean-covariance noise ladder protocol & script | B | WP-2.2 | DEF-004 | `configs/experiments/noise_ladder_clean_ref_v1.toml`, `scripts/run_noise_ladder.py` | Config and script enforcing clean-only reference covariance in both control and augmented arms | Covariance reference fitted strictly on clean `model_train_source_normal` embeddings; verified by assertion | `pytest tests/experiments/test_noise_ladder_protocol.py -q` | 14 h | Accidental reference fitting on augmented batch; assert input flags | Gate 2 |
| **W07** | Clean-covariance noise ladder execution & audit | B / A | WP-2.2 | DEF-004 | `results/experiments/noise_ladder_clean_ref_v1/`, `docs/noise_ladder_audit.md` | 3-seed noise ladder across clean, 12dB, 6dB, 0dB, -6dB; paired bootstrap CI per tier | Empirical proof establishing true noise augmentation benefit independent of covariance shift | `python -c "import pandas as pd; df=pd.read_csv('results/experiments/noise_ladder_clean_ref_v1/snr_metrics.csv'); assert set(df['snr_db'])=={12,6,0,-6,'clean'}"` | 16 h | Augmentation gain diminishes under clean covariance; report honestly | Gate 2 |
| **W08** | **Buffer Week 1**: Midterm exam buffer & architecture review | All | — | — | — | Midterm academic buffer; team audit of Gate 0–2 experimental receipts | All pending gate reviews signed; working tree clean; test suite passing | `pytest -q && git status --porcelain` | 6 h | Exam schedule delays; absorbs accumulated drift | Gate 2 |
| **W09** | Architecture freeze ADR & git release tag | All | WP-2.3 | — | `docs/decisions/ADR-010-architecture-freeze.md` | Formal sign-off choosing final architecture (B5 or Model P); git tag `v0.9-arch-freeze` | Signed ADR detailing architecture, hyperparameter set, scoring rule (`mean + none`), and threshold | `git tag -l | grep "v0.9-arch-freeze"` | 8 h | Indecision between B5 and Model P; strict pre-registered rule decides | Gate 3 |
| **W10** | Real-audio INT8 post-training quantization driver | C | WP-3.1 | DEF-014 | `src/argus/edge/real_audio_quantization.py`, `scripts/evaluate_real_int8_parity.py` | Quantization pipeline computing cosine similarity and delta AUC on real development audio | Fake-quantized and BN-folded model evaluated on `model_selection_source` audio spectrograms | `pytest tests/edge/test_real_audio_int8_parity.py -q` | 18 h | Divergence on dynamic range; implement per-channel weight scaling | Gate 4 |
| **W11** | Real-audio INT8 parity verification & acceptance | C / A | WP-3.1 | DEF-014 | `results/edge/real_audio_int8_parity_report.json` | Receipt documenting cosine similarity >= 0.995 and absolute delta AUC <= 0.02 on real audio | Quantization acceptance criteria met; INT8 model export saved to disk | `python -c "import json; r=json.load(open('results/edge/real_audio_int8_parity_report.json')); assert r['cosine_sim']>=0.995 and r['delta_auc']<=0.02"` | 12 h | High AUC degradation (>0.02); calibrate quantization scale on 200 normal clips | Gate 4 |
| **W12** | Edge deployment test harness on lab hardware | C | WP-3.2 | DEF-015 | `scripts/edge/benchmark_hardware.py`, `src/argus/edge/runtime.py` | Embedded inference runtime running on Raspberry Pi 4 / 3B+ (lab loan) | Model executes standalone on ARM64 Linux; receives WAV buffer and emits score | `python scripts/edge/benchmark_hardware.py --dry-run` | 20 h | Missing ARM system dependencies; prepare minimal Docker/wheels | Gate 5 |
| **W13** | Edge hardware soak test & latency profiling | C | WP-3.2 | DEF-015 | `results/edge/hardware_benchmark_receipt.json`, `docs/edge_performance_report.md` | 60-minute continuous inference soak test; measured latency p50, p95, p99, peak RSS, CPU temp | Latency p95 <= 350 ms per 2s frame; peak RSS <= 35 MB; zero memory leaks over 60 min | `python -c "import json; r=json.load(open('results/edge/hardware_benchmark_receipt.json')); assert r['p95_latency_ms']<=350 and r['soak_status']=='PASS'"` | 16 h | Thermal throttling causing latency spike; test with passive heatsink | Gate 5 |
| **W14** | Minimal FastAPI backend & SQLite event service | C | WP-3.3 | DEF-015 | `src/argus/api/main.py`, `src/argus/service/database.py`, `tests/api/test_api.py` | Microservice with `/health`, `/score`, `/events` endpoints; SQLite WAL persistence | 100% test coverage on API routes; response time <= 20 ms (excluding model inference) | `pytest tests/api/ -q` | 18 h | Overcomplicating API with auth/cloud sync; strictly scope to local endpoints | Gate 5 |
| **W15** | Single-page monitoring dashboard UI & Pre-final audit | C / B | WP-3.3 | DEF-015, DEF-016 | `src/argus/dashboard/`, `docs/audits/pre_final_test_governance_audit.md` | Lightweight browser UI showing real-time machine health, anomaly alerts, event log; signed pre-final audit | Clean-tree check passes; zero leakage confirmed; formal authorization signed for final test | `python scripts/check_leakage.py && git status --porcelain` | 16 h | Scope creep into complex frontends; use minimal vanilla HTML/Chart.js or Streamlit | Gate 6 |
| **W16** | **Single-shot final test evaluation** | All | WP-4.1 | — | `scripts/run_final_test_evaluation.py`, `results/final_test/` | Single-shot execution against `final_source_test` and `final_target_test`; Δ_domain computed | Executed exactly once under supervisor witness; zero threshold re-tuning; receipts committed | `python -c "import os; assert os.path.exists('results/final_test/final_evaluation_receipt.json')"` | 12 h | Target domain degradation; document honestly as domain shift bound | Gate 7 |
| **W17** | **Buffer Week 2**: Post-test audit & thesis data freeze | All | — | — | `docs/final_evaluation_report.md`, `git tag v1.0-final-evaluation` | Comprehensive data freeze; final results tables generated directly from frozen JSON receipts | All thesis tables match frozen hashes; git tag `v1.0-final-evaluation` applied | `git tag -l | grep "v1.0-final-evaluation"` | 8 h | Discrepancy between script tables and text; enforce automated generator | Gate 7 |
| **W18** | Thesis Chapter 3 (Methodology & Signal Processing) | A / B | WP-5.1 | — | `thesis/chapters/chapter3_methodology.md` | Complete methodology chapter: Log-Mel frontend, DUE-DEMAND augmentation, Model P formulation | Supervised review; zero hallucinated equations; exact parameter counts cited | Examiner reading check | 20 h | Inaccurate architectural description; cross-check with code | Post-Gate |
| **W19** | Thesis Chapter 4 (Experimental Results & Discussion) | A / B | WP-5.1 | — | `thesis/chapters/chapter4_experiments.md` | Results chapter: baselines B0–B5, noise ladder, Model P ablation, final test outcomes | Faithful reporting of negative/inconclusive findings (Section 02, scoring ablation) | Examiner reading check | 22 h | Temptation to smooth negative results; enforce strict scientific candor | Post-Gate |
| **W20** | Thesis Chapter 5 (Edge Hardware, System & Conclusion) | C / All | WP-5.1 | — | `thesis/chapters/chapter5_edge_system.md`, `thesis/chapters/chapter1_2.md` | Edge benchmarking, INT8 parity, FastAPI architecture, thesis conclusion and future work | All thesis chapters compiled into cohesive draft for departmental committee review | Final draft compilation check | 20 h | Formatting/template mismatch with MUET guidelines; verify early | Post-Gate |
| **W21** | Demonstration rehearsal & edge rig packaging | C / All | WP-5.2 | — | `deploy/package_edge_demo.sh` | Portable live demo rig: Raspberry Pi + USB mic + local dashboard demonstrating live inference | Continuous live demonstration running stably without failure for 30 minutes | Live demo dry run | 14 h | Hardware connectivity failure during viva; prepare offline audio replay fallback | Post-Gate |
| **W22** | Final viva defense preparation & archive lock | All | WP-5.2 | — | `docs/defense_presentation.pdf`, `results/archive_manifest.sha256` | Presentation slide deck, demonstration script, frozen SHA-256 archive of repository | Full team mock defense; all claims defensible against hostile examination | Supervisor sign-off on defense deck | 12 h | Examiner challenging random B4 baseline; defensive proof script ready | Post-Gate |

---

## 2. Critical Dependency Graph

```mermaid
flowchart TD
    subgraph SPRINT1["Phase 1: Baseline Integrity & Uncommitted Work (Weeks 1-2)"]
        W1["W01: Fix B4 Bug & Sign ADR-009 (Gate 0)"]
        W2["W02: Commit Day 39/40 Ablations & Fix Docs (Gate 0)"]
        W1 --> W2
    end

    subgraph SPRINT2["Phase 2: Core Research Experiments (Weeks 3-8)"]
        W3["W03: Model P Training Driver"]
        W4["W04: Model P 4-Arm 3-Seed Execution"]
        W5["W05: Model P Evaluation & Ablation (Gate 1)"]
        W6["W06: Clean-Covariance Noise Ladder Config"]
        W7["W07: Noise Ladder Execution & Audit (Gate 2)"]
        W8["W08: Buffer Week 1 (Midterm Review)"]
        
        W2 --> W3
        W3 --> W4
        W4 --> W5
        W5 --> W6
        W6 --> W7
        W7 --> W8
    end

    subgraph SPRINT3["Phase 3: Architecture Freeze & Edge Validation (Weeks 9-15)"]
        W9["W09: Architecture Freeze ADR & Tag (Gate 3)"]
        W10["W10: Real-Audio INT8 Quantization Driver"]
        W11["W11: Real-Audio INT8 Parity Audit (Gate 4)"]
        W12["W12: Edge Deployment Harness (Raspberry Pi)"]
        W13["W13: Hardware Soak & Latency Profiling (Gate 5)"]
        W14["W14: FastAPI Backend & SQLite Service"]
        W15["W15: Monitoring UI & Pre-Final Audit (Gate 6)"]
        
        W8 --> W9
        W9 --> W10
        W10 --> W11
        W11 --> W12
        W12 --> W13
        W13 --> W14
        W14 --> W15
    end

    subgraph SPRINT4["Phase 4: Single-Shot Evaluation & Thesis (Weeks 16-22)"]
        W16["W16: Single-Shot Final Test Execution (Gate 7)"]
        W17["W17: Buffer Week 2 (Post-Test Audit)"]
        W18["W18: Thesis Chapter 3 (Methodology)"]
        W19["W19: Thesis Chapter 4 (Experiments)"]
        W20["W20: Thesis Chapter 5 & Compilation"]
        W21["W21: Edge Demo Packaging & Rehearsal"]
        W22["W22: Viva Defense & Archive Lock"]
        
        W15 --> W16
        W16 --> W17
        W17 --> W18
        W17 --> W19
        W18 --> W20
        W19 --> W20
        W20 --> W21
        W21 --> W22
    end
```

---

## 3. Explicit "Do Not Start Yet" Prohibitions

To prevent wasted effort and scientific invalidation, the team is strictly barred from initiating the following tasks until their explicit gating dependencies are satisfied:

1. **DO NOT purchase edge hardware before Week 9 (Gate 3 Architecture Freeze)**:
   - *Rationale*: Buying single-board computers before confirming whether Model P or B5 is the chosen model risks purchasing under-powered or unnecessary equipment. Lab loaners must be explored first.
2. **DO NOT write FastAPI or Dashboard code before Week 14 (Post-Gate 5)**:
   - *Rationale*: Building web interfaces around an unquantized or unbenchmarked model creates speculative software debt. The model and scoring rules must be frozen and profiled first.
3. **DO NOT access or evaluate protected final test splits before Week 16 (Gate 6 Sign-Off)**:
   - *Rationale*: Accessing `final_source_test` or `final_target_test` before Gate 6 permanently contaminates the prospective evaluation and invalidates the FYP.
4. **DO NOT launch new hyperparameter searches or architectural variants after Week 9 (Gate 3)**:
   - *Rationale*: Feature and architecture freeze is mandatory to preserve development discipline and focus team effort on deployment, testing, and thesis writing.

---

## 4. Negative-Result Policy & Academic Defense Strategy

Scientific research carries inherent risk of negative outcomes. The project is explicitly architected to produce a rigorous, first-class thesis regardless of whether novel techniques outperform baselines:

### Scenario A: Model P Fails to Outperform B5
- **Empirical Threshold**: Paired bootstrap 95% confidence interval of $\Delta \text{AUC}_{\text{selection}} (\text{Model P} - \text{B5})$ includes or falls below 0.0.
- **Action**: Retain B5 as the primary operational architecture. Freeze B5 in ADR-010.
- **Thesis Defense**: Present the negative result as an in-depth empirical study on acoustic domain generalization. Analyze why section-balanced sampling and center compactness loss fail on MIMII DUE pump harmonics (e.g. machine operating pitch drift creating non-convex cluster distributions). A well-instrumented negative result with paired statistical tests scores higher with external examiners than speculative claims.

### Scenario B: Clean-Covariance Noise Ladder Shows Reduced Gain
- **Empirical Threshold**: 3-seed mean $\Delta \text{AUC}$ under noise augmentation is $< +0.01$ when evaluated against a clean-fitted reference covariance.
- **Action**: Report the true delta faithfully in Chapter 4.
- **Thesis Defense**: Highlight that prior literature findings on noise augmentation often confound acoustic representation learning with test-time covariance adaptation. Argus provides the first rigorous, clean-reference ablation in the MIMII DUE literature.

### Scenario C: Raspberry Pi 3B+ Exceeds Latency Budget (> 350 ms)
- **Empirical Threshold**: Frame processing latency exceeds 350 ms per 2-second audio frame.
- **Action**: Re-benchmark with 50% hop size, INT8 weight quantization, or switch to Raspberry Pi 4 loaner.
- **Thesis Defense**: Characterize the exact computational boundary and memory-bandwidth saturation points of ARM Cortex-A53 vs Cortex-A72 for real-time edge audio inference.
