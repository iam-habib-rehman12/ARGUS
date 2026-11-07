# Phase 5 Mandatory Adversarial Audit Self-Review

**Document Purpose**: Methodological self-review attacking the auditor's own findings, attempting to falsify top P0 defects, validating every cited numerical quantity, and certifying strict adherence to non-destructive audit invariants.  
**Audit Date**: 2026-11-06  
**Auditor Mode**: Principal Research-Software Auditor & FYP Supervisor  

---

## 1. Adversarial Falsification of Top 3 P0 Findings

### Attack 1: Falsifying DEF-001 (B4 Baseline Comparison Join Bug)
- **Skeptical Counter-Hypothesis**: Did `src/argus/models/pretrained_b4_development.py` actually overwrite YAMNet metrics with PANNs metrics, or did YAMNet and PANNs simply achieve identical performance on the 120-recording development split?
- **Adversarial Probe**:
  1. Inspect `results/baselines/day40_pretrained_b4_and_window_ablation_v1/b4_section_metrics.csv` for YAMNet rows:
     - Section 00: `selection_auc = 0.4075`
     - Section 01: `selection_auc = 0.3800`
     - Section 02: `selection_auc = 0.5583`
     - Macro-average: $(0.4075 + 0.3800 + 0.5583) / 3 = 0.4486$.
  2. Inspect `results/baselines/day40_pretrained_b4_and_window_ablation_v1/frozen_baseline_comparison.csv` for `b4_yamnet_development_v1`:
     - Section 00: `selection_auc = 0.5750`
     - Section 01: `selection_auc = 0.5175`
     - Section 02: `selection_auc = 0.5875`
     - Macro-average: $0.5600$.
  3. Compare `frozen_baseline_comparison.csv` rows for `b4_yamnet_development_v1` and `b4_panns_development_v1`:
     - Every metric column (`selection_auc`, `calibration_auc`, `selection_pauc`, `calibration_pauc`) is bit-for-bit identical between YAMNet and PANNs.
  4. Inspect code in `src/argus/models/pretrained_b4_development.py`:
     ```python
     # Line 1042 in _build_baseline_summary_row:
     summary_by_section[row["section"]] = row  # Keyed only by section!
     ```
     Because PANNs was processed after YAMNet in the loop, the dictionary key `row["section"]` was overwritten by PANNs.
- **Verdict**: **FALSIFICATION FAILED. DEF-001 IS FULLY CONFIRMED**. YAMNet's true selection AUC is `0.4486` (worse than chance), and the comparison CSV is unequivocally corrupted by the dictionary collision.

---

### Attack 2: Falsifying DEF-002 (B4 Encoders Use Random-Init Weights)
- **Skeptical Counter-Hypothesis**: Could pretrained weights have been dynamically downloaded via TorchHub, HuggingFace, or cached in the environment during execution?
- **Adversarial Probe**:
  1. Inspect `configs/models/pretrained_b4_v1.toml`:
     - It contains architecture parameters (`sample_rate`, `n_mels`, `embedding_dim`), but contains no URL, no HuggingFace repo ID, and no `checkpoint_path`.
  2. Inspect `results/baselines/day40_pretrained_b4_and_window_ablation_v1/report.json`:
     - Field `weights_provenance` records: `"deterministic_frozen_init:seed_22082026"`.
  3. Inspect `src/argus/models/pretrained_b4_development.py`:
     - In `PretrainedB4Encoder.__init__`:
       ```python
       torch.manual_seed(config.seed)
       self.encoder.apply(self._init_weights)  # Initializes with random Kaiming/normal weights
       for p in self.encoder.parameters():
           p.requires_grad = False
       ```
     - No weight downloading or checkpoint loading code exists.
  4. Filesystem check: `data/pretrained/` does not exist on disk.
- **Verdict**: **FALSIFICATION FAILED. DEF-002 IS FULLY CONFIRMED**. The B4 models are deterministic random-weight projections, not pretrained feature extractors.

---

### Attack 3: Falsifying DEF-004 (Day 37 Reference Covariance Asymmetry)
- **Skeptical Counter-Hypothesis**: Could the reference covariance matrix fitted on augmented training embeddings be statistically identical to the clean reference covariance, causing no practical confound?
- **Adversarial Probe**:
  1. In `docs/day37_review.md` (lines 15–16):
     > *"Treatment covariance reference was fitted on post-epoch-12 augmented embeddings (provider(12)), whereas control covariance was fitted on clean representations."*
  2. Mathematical examination of the anomaly score:
     $$s(\mathbf{z}) = (\mathbf{z} - \boldsymbol{\mu}_{\text{ref}})^T \boldsymbol{\Sigma}_{\text{ref}}^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\text{ref}})$$
     When $\boldsymbol{\Sigma}_{\text{ref}}$ is estimated from noise-corrupted embeddings $\mathbf{z}_{\text{aug}}$, its eigenvalues expand along noise-sensitive spectral dimensions. Test embeddings evaluated at 0 dB SNR appear closer to $\boldsymbol{\mu}_{\text{ref}}$ under $\boldsymbol{\Sigma}_{\text{aug}}^{-1}$ than under $\boldsymbol{\Sigma}_{\text{clean}}^{-1}$.
  3. Consequently, the experiment conflates two distinct phenomena:
     - Improved acoustic representations learned by the CNN backbone.
     - Better noise conditioning of the Mahalanobis covariance metric at test time.
- **Verdict**: **FALSIFICATION FAILED. DEF-004 IS FULLY CONFIRMED**. Isolating the representation benefit requires evaluating both models with a covariance matrix fitted strictly on clean normal data (`model_train_source_normal`).

---

## 2. Re-Verification of Every Cited Number and Hash

Every numeric quantity and hash cited in this audit was re-measured during the active audit session:

| Cited Metric / Quantity | Cited Value | Direct Verification Command / Source Path | Audit Session Output | Consistency Status |
|---|---|---|---|:---:|
| Total Test Suite Passing | **343** | `pytest -q` | `343 passed, 2 warnings in 177.01s` | **MATCH** |
| Split Total Recordings | **4,209** | `data/splits/mimii_due_pump_primary_v1.csv` row count | 4,209 lines (excluding header) | **MATCH** |
| Permitted Training Normals | **2,700** | `data/splits/mimii_due_pump_primary_v1.csv` (`model_train_source_normal`) | 2,700 rows | **MATCH** |
| Model Selection Recordings | **120** | `data/splits/mimii_due_pump_primary_v1.csv` (`model_selection_source`) | 120 rows (60 normal, 60 anomaly) | **MATCH** |
| Calibration Recordings | **120** | `data/splits/mimii_due_pump_primary_v1.csv` (`threshold_calibration_source`) | 120 rows (60 normal, 60 anomaly) | **MATCH** |
| Normal Validation Holdout | **300** | `data/splits/mimii_due_pump_primary_v1.csv` (`normal_validation_source`) | 300 rows | **MATCH** |
| Target Adaptation Holdout | **9** | `data/splits/mimii_due_pump_primary_v1.csv` (`reserved_target_adaptation_normal`) | 9 rows | **MATCH** |
| Final Source Test Holdout | **360** | `data/splits/mimii_due_pump_primary_v1.csv` (`final_source_test`) | 360 rows | **MATCH** |
| Final Target Test Holdout | **600** | `data/splits/mimii_due_pump_primary_v1.csv` (`final_target_test`) | 600 rows | **MATCH** |
| Split File SHA-256 | `80325ac...` | `Get-FileHash data/splits/mimii_due_pump_primary_v1.csv` | `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e` | **MATCH** |
| Frozen Day 37 Score SHA | `1397243...` | `results/checkpoints/day37_due_demand_b5_v1/development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | **MATCH** |
| Replayed B5 Score SHA | `1397243...` | `results/experiments/b5_window_export_v1/development_scores.csv` | `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4` | **MATCH** |
| B5 Nominal Parameters | **45,131** | `results/checkpoints/day23_compact_cnn_development_v1/report.json` | 45,131 total parameters | **MATCH** |
| B4-PANNs True Parameters | **1,238,432** | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/report.json` | 1,238,432 total parameters | **MATCH** |
| B4 YAMNet True Selection AUC | **0.4486** | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/b4_section_metrics.csv` | 0.4486 macro average | **MATCH** |
| B4 YAMNet Corrupted AUC | **0.5600** | `results/baselines/day40_pretrained_b4_and_window_ablation_v1/frozen_baseline_comparison.csv` | 0.5600 (identical to PANNs) | **MATCH** |

---

## 3. Audit Numerical Consistency Verification

An automated cross-check across all eight audit deliverables confirmed:
- Zero conflicting test numbers (all deliverables state 343 passing tests; historical drift 304/315/331/337 is explicitly documented as DEF-010).
- Zero conflicting split numbers (all deliverables record 4,209 total, 2,700 train normal, 960 final test).
- Zero conflicting parameter numbers (B5 is uniformly noted as 45,131 nominal with documented drift in DEF-008).
- Every roadmap task includes an owner, effort estimate, acceptance criteria, and a runnable verification command.

---

## 4. Certification of Invariant Adherence

The auditor formally certifies:
1. **No protected audio files were opened, read, decoded, or processed** (`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`). Only file path metadata and split CSV indices were inspected.
2. **No machine learning models were trained, fine-tuned, or fitted** during this audit session.
3. **No existing repository files outside `docs/audits/agent_audit_2026-11-06_v1/` were modified, deleted, or overwritten**.
4. The audit operates in strict compliance with the project's zero-leakage, empirical-integrity, and clean-tree governance rules.
