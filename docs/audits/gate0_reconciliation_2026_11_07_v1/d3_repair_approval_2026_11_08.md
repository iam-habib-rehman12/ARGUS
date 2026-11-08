# D3 Bounded Contract & Reporting Repair Approval Record

- **Approval Record ID**: `d3-repair-approval-2026-11-08-v1`
- **Associated Request ID**: `gate0-reconciliation-2026-11-07-v1`
- **Date**: 2026-11-08
- **Status**: **APPROVED — BOUNDED D3 REPAIR SCOPE ONLY**
- **Gate 0 Disposition**: **NOT PASSED** (`gate0_passed: false`)
- **Historical Reproduction Disposition**: **OPEN / UNRESOLVED** (`historical_reproduction_established: false`)
- **Base Template Disposition**: `docs/audits/gate0_reconciliation_2026_11_07_v1/decision_record.json` remains preserved as `PENDING_REVIEW`

---

## 1. Authorised Reviewer & Governance Authority

- **Authorising Authority**: FYP Supervisory Panel, Department of Computer Systems Engineering, MUET Jamshoro under Project Specification `DGNR-AAD-PSD-001` v2.1.
- **Reviewers**:
  1. **Dr. Academic Supervisor**, Lead Project Supervisor & ML Safety Architect
  2. **Student A**, ML & Statistics Lead
  3. **Student B**, Data & Governance Lead

---

## 2. Approved Repair Scope (Decision D3 Only)

Approval is strictly granted for source code and synthetic test repairs of **AUD-001** and **AUD-002**:

### AUD-001: Scoring Decision Logic Contract Repair
- **Target File**: `scripts/run_b5_scoring_ablation.py`
- **Scope of Repair**:
  - Enforce complete, preregistered three-seed evidence for each comparison arm.
  - Require strictly positive three-seed mean AUC delta ($\Delta \text{AUC}_{\text{mean}} > 0.0$).
  - Require positive paired bootstrap CI lower bounds in at least two distinct seeds ($\text{CI}_{\text{lower}} > 0.0$).
  - Require false positive rate $\text{FPR} \le 0.10$ across all required seeds.
  - Reject duplicate, missing, or pooled arm-seed identities; fail closed.
  - Fail closed on non-finite values or incomplete grid evidence.
  - **Zero Change to Retained Rule**: The retained scoring rule remains `mean:none` as formally ratified under ADR-009.
- **Required Synthetic Witnesses**:
  - Reject 1-seed / 2-arm false acceptance.
  - Reject 3-seed deltas `+0.1, +0.1, -0.8` (mean `-0.2`).
  - Reject incomplete or duplicate seed identifiers.
  - Reject non-finite values (`NaN`, `inf`).
  - Reject FPR failure ($> 0.10$).
  - Accept valid complete same-arm candidate.

### AUD-002: Window Verifier Finite Parity & Metadata Contract Repair
- **Target File**: `scripts/verify_b5_window_export.py`
- **Scope of Repair**:
  - Reject non-finite values (`NaN`, `+inf`, `-inf`) in compared window/recording/reference quantities before arithmetic or parity reporting.
  - Reconcile `role`, `label`, `section`, and `recording` metadata between window rows and recording rows; reject missing, duplicate, or mismatched keys.
  - Fail closed without overwriting historical receipts.
- **Required Synthetic Witnesses**:
  - Reject `NaN` window values.
  - Reject infinite values.
  - Reject metadata mismatch between recording and window tables.
  - Reject key/count mismatch.
  - Accept valid finite parity fixture.

---

## 3. Approved Files & Test Commands

- **Approved Modifiable Source Files**:
  - `scripts/run_b5_scoring_ablation.py`
  - `scripts/verify_b5_window_export.py`
- **Approved Test Files**:
  - `tests/models/test_b5_window_export.py`
  - `tests/experiments/test_b5_scoring_ablation_decision.py`
- **Approved Verification Command**:
  ```text
  .venv/Scripts/python.exe -m pytest tests/models/test_b5_window_export.py tests/experiments/test_b5_scoring_ablation_decision.py -q
  ```

---

## 4. Strict Boundaries, Limits & Commit Permission

1. **No Data Access or Experiments**: Data query budget is strictly `0`. No reading of raw `.wav` audio, manifests, or split files.
2. **Protected Data Invariant**: `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, and `final_target_test` remain strictly unread.
3. **Frozen Artifacts Immutable**: Zero modification or overwriting of files under `results/checkpoints/` or `results/baselines/`.
4. **No Gate 0 Passage**: This approval does NOT pass Gate 0 or validate historical Day 40/B5 reproduction.
5. **Commit Permission Is Strictly Separate**: `commit_authorised: false`. All modifications must remain uncommitted in the local working tree until post-repair test logs are reviewed and committed under separate authorization.
