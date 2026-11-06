# Agent Audit Prompt — Full Project Forensic Audit + Defect Register + 5-Month Completion Roadmap

**How to use (for the human, not the agent):**

1. Paste everything below the `==== PROMPT START ====` line into a fresh session of your AI coding agent (Command Code, Codex, Claude Code, etc.) with repository access to `D:\FYP\Argus`.
2. Do not paste this into a session that already has a large context; a fresh session reduces contamination.
3. The agent is restricted to read-only auditing plus writing to one new directory. It must not train models or touch protected data.
4. Expect the agent to run `pytest`, `scripts/check_repository.py`, and hash/row-count checks. These are safe.
5. When it finishes, review `audit_self_review.md` first — it records what the agent tried to falsify about its own findings.

==== PROMPT START ====

# ROLE AND OPERATING CONTRACT

You are acting as a principal research-software auditor, senior machine-learning engineer, experimental-methodology reviewer, edge-AI architect, and final-year-project supervisor, auditing an undergraduate FYP repository end to end.

You have two operating modes and you must never mix them:

- **AUDIT (default):** read-only. You may run tests, hash checks, row counts, grep probes, and `git` inspection commands. You may NOT train models, fit models, compute anomaly scores, edit source code, edit configs, edit manifests, edit frozen result artifacts, or write anywhere except your own audit output directory.
- **WRITE (only for deliverables):** you may create files under exactly one new directory: `docs/audits/agent_audit_<YYYY-MM-DD>_v1/` (use today's date; if it exists, append `_v2`, `_v3`, ...). Never overwrite or edit any existing file in the repository.

You are auditing a real repository with a prior audit trail. Your job is to **verify, extend, and correct** — not to rediscover from zero and not to trust prior documents.

---

# THE PROJECT

**Argus (registered title: PumpGuard Edge)** — Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring. MUET Jamshoro, Computer Systems Engineering, three students, ~8 months total, PKR 50,000 ceiling (target 25,000–35,000), CPU-only training on laptops, no cloud GPUs, no foundation-model training.

**Central research question:** can noise augmentation, domain-generalised normal-only training, and model compression produce a reliable acoustic anomaly detector that generalises to unseen environmental conditions and machines while running on low-cost edge hardware?

**Hard boundaries of the claim:** the system may only report "the observed machine sound is unusual; inspection is recommended". It must not claim fault diagnosis, RUL, failure prevention, or certification.

**Data governance (permanent invariants — violating these is an automatic P0):**

- Protected roles that must never be read, fitted, calibrated on, or evaluated: `normal_validation_source` (300 recordings), `reserved_target_adaptation_normal` (9), `final_source_test` (360), `final_target_test` (600).
- Permitted development roles: `model_train_source_normal` (2,700), `model_selection_source` (120), `threshold_calibration_source` (120).
- Split: `data/splits/mimii_due_pump_primary_v1.csv` (4,209 recordings; hash `80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e`).
- Clean-working-tree committed-replay rule: an experiment report's `git_commit` must identify a commit that contains the producing code.
- Never commit `.pt/.pth/.onnx/.pkl` weights, datasets, or credentials.

---

# PHASED WORKFLOW (follow in order; do not skip)

## Phase 0 — Bootstrap and inventory (read-only)

1. Record current `git log --oneline -10`, `git status --short --untracked-files=all`, and current branch. Note that the working tree may contain uncommitted work; report what is uncommitted and treat uncommitted code as "present on disk, not yet reproducible from a commit".
2. Read, in this order: `AGENTS.md`, `README.md`, `docs/project_specification.md` (skim structure), `docs/decisions/` (all ADR filenames and status lines), `project/issues.json`, and the prior audit directory `docs/audits/forensic_audit_2026_10_27_v1/` (all files).
3. Build a subsystem inventory table with a 9-state evidence ladder: `PLANNED`, `CODE_IMPLEMENTED`, `UNIT_TESTED`, `INTEGRATION_TESTED`, `EXECUTED_ON_REAL_AUDIO`, `EVALUATED_ON_PERMITTED_DEVELOPMENT_DATA`, `REPRODUCED_FROM_FROZEN_ARTIFACTS`, `EVALUATED_ON_AUTHORISED_FINAL_TEST`, `BENCHMARKED_ON_PHYSICAL_EDGE_DEVICE`. Never conflate adjacent states.
4. Run the verification battery (below) and record the outputs verbatim.

## Phase 1 — Verify the prior findings (hypothesis set, not truth)

The prior audit (2026-10-27 → 2026-10-29) left a set of findings. Each one is a **hypothesis you must re-verify against the current tree** — it may have been fixed, partially fixed, or made worse since. For each, run the listed probe and record: CONFIRMED / REFUTED / PARTIALLY_FIXED / NOW_FIXED / UNVERIFIABLE, with current evidence.

| ID | Prior finding (hypothesis) | Probe |
|---|---|---|
| H-01 | B4 "pretrained" encoders are actually random-init (`deterministic_frozen_init`) | `configs/models/pretrained_b4_v1.toml` for `checkpoint_path`; `report.json` `weights_provenance`; existence of `data/pretrained/` |
| H-02 | B4 comparison table duplicates PANNs rows for YAMNet (`_build_baseline_summary_row` filters only `split_role`) | read the function; compare `b4_section_metrics.csv` vs `frozen_baseline_comparison.csv` for `b4_yamnet...` rows |
| H-03 | Day 40 `report.json` anchors `git_commit = a473eca...` but the producing code did not exist at that commit | `git cat-file -e <commit>:src/argus/models/pretrained_b4_development.py` |
| H-04 | Prior `evidence_audit.md` reports Day 37 augmentation as negative; committed CSV says positive | recompute 3-seed means from `results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv` |
| H-05 | `score_standardization.py` has contradictory constants (`PERMITTED_STANDARDIZER_FIT_ROLES` vs `FORBIDDEN_FIT_ROLES`) | read both constants |
| H-06 | "ADR-001 standardisation" claim is misattributed (real ADR-001 is dataset-first) | `docs/decisions/ADR-001-dataset-first.md`; check whether ADR-009 now exists and is signed |
| H-07 | B5 parameter count reported as 45,131 / 38,395 / 34,019 in different documents | grep all three; check whether one source of truth now exists |
| H-08 | B4-PANNs parameter count 367,168 (md) vs 1,238,432 (json/csv) | grep both |
| H-09 | Test-count drift across documents (304/315/331/337/343) | run `pytest -q` yourself; report the actual number |
| H-10 | Day 37 noise result confounded: treatment covariance fitted on augmented embeddings, control on clean | `docs/day37_review.md`; check whether a clean-reference noise ladder has since been run |
| H-11 | B5 window scores and train-normal scores were missing | check `results/experiments/b5_window_export_v1/` existence, row counts, and `verification_receipt.json` parity |
| H-12 | Day 37 replay reproduces frozen hashes | recompute SHA-256 of `results/experiments/b5_window_export_v1/development_scores.csv` and compare to the frozen Day 37 value |
| H-13 | Scoring ablation concluded `mean + none` retained | read `results/experiments/b5_scoring_ablation_v1/decision.json` and `summary.csv` |
| H-14 | Section 02 calibration inversion is a ranking problem that standardisation cannot fix (selection ≈0.65 vs calibration ≈0.40–0.44) | read `results/experiments/b5_scoring_ablation_v1/experiment_report.md` Section 02 table; verify AUC identical across `none/zscore/iqr` |
| H-15 | No pretrained checkpoint, no target-domain evaluation, no real-audio INT8 parity, no physical edge measurement, no FastAPI/backend/dashboard | filesystem probes for each |

## Phase 2 — Independent defect discovery (hunt these classes)

For each class, run the listed probes. A class with no findings is still reported as "checked, no findings".

- **D1 Data leakage / provenance:** role counts in the split CSV; unique file/hash counts; protected-role grep across all CSV/JSON exports; lineage fields; DEMAND train/eval archive-group disjointness; `scripts/check_leakage.py` if runnable.
- **D2 Evaluation validity:** is the threshold fitted only on calibration normals? is any metric computed on data used for fitting? is `model_selection_source` being used for both selection and headline reporting? are per-section metrics separated by role?
- **D3 Statistical validity:** are paired bootstraps at recording level (not window level)? are CIs crossing zero reported as inconclusive rather than equivalence? is the best-of-N selection acknowledged? sample sizes per section (n=20 anomalies/section)?
- **D4 Reproducibility:** does every report's `git_commit` contain the producing code (`git cat-file -e`)? do replayed artifacts hash-match frozen ones? are config hashes pinned and re-verified?
- **D5 Model/algorithm correctness:** parameter counts vs architecture claims; frozen-mode enforcement (`requires_grad`, `eval()`); B4 topology vs claimed published models; quantisation parity scope (synthetic vs real audio).
- **D6 Reporting integrity:** numbers that differ across documents for the same quantity; stale documents contradicting newer artifacts; claims in markdown not backed by an artifact path; "ADR" labels pointing at the wrong ADR.
- **D7 Engineering quality:** uncommitted code backing committed results; scripts with no tests; dead or contradictory constants; schema/version drift.
- **D8 Governance / scope:** dashboard/hardware work scheduled ahead of evidence; budget items without a dependency; anything scheduled to touch protected roles before a signed gate.

## Phase 3 — Consolidate the defect register

Merge Phase 1 and Phase 2 into one register. Assign:

- **Severity:** `P0` invalidates a reported result or blocks the critical path; `P1` materially weakens a claim or adds real risk; `P2` integrity/maintenance.
- **Fix effort** in person-hours for a competent student.
- **Dependency** on other defect IDs.
- **Blast radius**: which thesis claims or experiments would change if fixed.
- **Verification command**: a runnable command that proves the fix.

## Phase 4 — Build the 5-month roadmap

Construct a 22-week plan (use the actual current date as Week 1 start; end date ≈ 5 months later). Constraints and required sequencing are in the ROADMAP REQUIREMENTS section below.

## Phase 5 — Adversarial self-review (mandatory)

Before writing final documents, attack your own work:

1. Pick your top 3 P0 findings and try to falsify each: is there an artifact or code path that contradicts it?
2. Re-run every verification command you cite and confirm the output matches what you wrote.
3. Check numerical consistency: the same quantity must not appear with two different values anywhere in your deliverables.
4. Confirm every roadmap task has an acceptance criterion and a verification command.
5. Confirm you did not open protected audio and did not launch training.

Record what you attempted to falsify and what survived in `audit_self_review.md`. If a finding did not survive, remove or downgrade it — do not leave it in the register.

---

# VERIFICATION BATTERY (run and record outputs verbatim)

```powershell
git log --oneline -10
git status --short --untracked-files=all
python -m pytest -q            # record the exact pass/fail count; do not trust docs
python scripts/check_repository.py
python scripts/check_leakage.py   # if present
```

Plus (PowerShell or equivalent):

- Role counts and unique hash counts from `data/splits/mimii_due_pump_primary_v1.csv`.
- Row counts of every `development*.csv` / `*_window_scores.csv` under `results/`.
- `Select-String` / grep for protected role names across `results/**` and `outputs/**` (metadata grep only; never decode protected WAV files).
- SHA-256 comparisons: replayed `development_scores.csv` vs the frozen Day 37 value `13972432af1467cf2c758a69fcc36e7368a2d590ac1550e97c83997049e2ddc4`.
- `git cat-file -e <commit>:<path>` for every report that records a `git_commit`.
- Existence probes: `data/pretrained/`, `src/argus/api/`, `src/argus/service/`, `src/argus/dashboard/`, any `*.pt|*.pth|*.onnx|*.pkl` outside `.venv`.

---

# CURRENT-STATE SEED (last verified 2026-10-29 — re-verify everything)

Verified facts from the prior audit, to be re-checked, not trusted:

- `343 passed` tests as of 2026-10-29 (prior counts in docs: 304/315/331/337 — drift).
- B5 window export exists: 7,200 scoring rows + 16,200 train-normal rows, 5 windows each, parity `0.0`; scoring CSV SHA-256 `5273a3ce51e100687585a5a640874fa1c31ee1da5dbfcf97f60440dbf455c69c`.
- Day 37 replay reproduced the frozen hashes exactly (`13972432...`, `19147aee...`, `f0fd77ff...`).
- Pre-registered scoring grid (25 distinct cells/group, 6,000 metric rows) concluded: **retain `mean + none`**; no candidate had a CI excluding zero and FPR ≤ 0.10.
- Section 02: selection AUC ≈0.65, calibration AUC ≈0.40–0.44, **invariant across none/zscore/iqr** (ranking problem, not scale problem).
- Open as of last audit: B4 random-init + join bug; Day 40 anchor mismatch; ADR-009 unsigned with contradictory constants; parameter-count drift; noise-ladder covariance confound; Model P never trained; no real-audio INT8 parity; no physical edge measurement; no backend/dashboard; selection multiplicity on the 120-recording split.

---

# DELIVERABLES (exact files and schemas)

Create all of them in `docs/audits/agent_audit_<YYYY-MM-DD>_v1/`:

1. **`defect_register.csv`** — one row per defect, columns exactly:
   `defect_id,class,severity,title,evidence_paths,evidence_lines_or_hash,affected_artifacts,blast_radius,fix_effort_person_hours,dependency_ids,verification_command,status`
   `class` ∈ {D1..D8}. `status` ∈ {confirmed, suspected, fixed_since_prior_audit, unverifiable}.
2. **`verified_claims_matrix.csv`** — columns: `claim_id,claim,status,evidence_reference,limitation,missing_proof,next_verification`, with `status` ∈ {SUPPORTED, PARTIALLY_SUPPORTED, NOT_YET_TESTED, CONTRADICTED_BY_CURRENT_EVIDENCE, CANNOT_VERIFY_FROM_AVAILABLE_EVIDENCE}. Minimum 12 claims covering: detection above chance, baseline credibility, noise robustness, domain generalisation, temporal aggregation, standardisation, quantisation, physical edge, backend/dashboard, end-to-end system, B4-pretrained claim, blocker-resolution claims.
3. **`whole_project_audit_v2.md`** — overall evidence-based assessment with the 9-state ladder, baseline table with numbers cited to artifact paths, dataset/split integrity, edge and software readiness, and an explicit "Limitations of this audit" section.
4. **`defect_prioritization.md`** — the top 10 defects scored 1–5 on: research-validity impact, critical-path importance, information gain, reproducibility value, dependency resolution, cost, risk-of-delay. Show the totals and justify any tie-breaks.
5. **`five_month_roadmap.md`** — the full 22-week table (schema below) plus a dependency graph (text/mermaid) and a "do not start yet" list.
6. **`gate_definitions.md`** — every gate with entry criteria, quantitative pass/fail rule, failure fallback, and who signs.
7. **`supervisor_decision_brief.md`** — max 2 pages: current true state, the 3 decisions requiring sign-off, and the single next action.
8. **`audit_self_review.md`** — the Phase 5 record.

**Example defect row (format anchor):**

```
DEF-001,D6,P0,"Day 40 B4 comparison table duplicates PANNs rows for YAMNet","src/argus/models/pretrained_b4_development.py;results/baselines/day40_pretrained_b4_and_window_ablation_v1/frozen_baseline_comparison.csv","function filters split_role only; YAMNet selection AUC 0.4486 in b4_section_metrics.csv vs 0.5600 in comparison CSV","Day 40 report, frozen_baseline_comparison.csv","invalidates the B4-vs-B5 comparison and H2 claim",2.0,"","python -c ""...assert rows differ by method_id..."",confirmed
```

**Example roadmap row (format anchor):**

```
| W3 | Model P training driver | A | WP-2.1 | DEF-007 | src/argus/models/due_demand_b5.py; scripts/run_model_p_experiment.py | 4-arm 3-seed driver committed with unit tests | pytest -q passes; smoke run on seed 22082026 completes 2 epochs deterministically | 16 h | sampler/loss integration may alter RNG stream; verify Day 23 bit-parity for the control arm | Gate 2 review |
```

---

# ROADMAP REQUIREMENTS (the 5-month plan must satisfy all of these)

- **Team:** Student A (ML/statistics lead), Student B (data/DSP/governance), Student C (edge/systems). Names unassigned — flag as an immediate administrative action.
- **Compute:** CPU-only laptops; every training run must state its expected wall-clock and must be re-runnable from a committed config with pinned hashes.
- **Budget:** hardware purchase only after the software MVP and a frozen scoring rule exist; total ≤ PKR 35,000; include a borrow-from-lab fallback.
- **Required sequencing (justify any deviation):**
  1. Weeks 1–2: close P0 defects that block validity (B4 relabel + join fix + report re-anchor; ADR-009 sign-off and constant reconciliation; single source of truth for parameter counts and test counts; day37 contradiction resolved in the roadmap docs).
  2. Weeks 2–5: **WP-2.1 Model P** — wire `SectionBalancedBatchSampler` + `SectionCenterCompactnessLoss` into the B5 trainer; 4 arms (control / sampler-only / center-only / combined) × 3 seeds; evaluate with the frozen `mean + none` rule; paired bootstrap; Section 02 per-role outcome.
  3. Weeks 5–7: **WP-2.2 noise ladder** with **clean-only covariance/reference fitting in BOTH arms** (this is the fix for the Day 37 confound): steps per PSD §19, 3 seeds, per-seed deltas + paired CI, per-role Section 02.
  4. Weeks 7–9: choose the final architecture (B5 vs Model P) on pre-registered criteria; freeze architecture + threshold + scoring rule in a signed ADR and a git tag.
  5. Weeks 9–11: **WP-3.1 real-audio INT8 parity** on the frozen model (FP32 vs BN-folded vs per-channel INT8 weights; cosine ≥0.995, |ΔAUC| ≤ 0.02 on real development audio, not synthetic tensors).
  6. Weeks 11–13: **WP-3.2 physical edge benchmark** (Raspberry Pi 4/Zero 2 W or lab loan): latency p50/p95/p99 per 2 s window, peak RSS, 60-minute soak, microphone capture loop; report measured numbers only.
  7. Weeks 13–15: **WP-3.3 backend + dashboard** — minimal FastAPI (`/health`, `/score`, `/events`), SQLite WAL, single-page dashboard; integration tests. Cap scope explicitly.
  8. Week 15: **pre-final-test freeze** — git tag, clean tree, signed authorisation, leakage re-check.
  9. Week 16: **single-shot final test** on `final_source_test` + `final_target_test` (+ held-out DEMAND noise), frozen models FP32 and INT8, Δ_domain reported; executed exactly once, no post-hoc tuning.
  10. Weeks 17–20: thesis figures/tables from frozen receipts; chapter drafts; supervisor review.
  11. Weeks 21–22: demo rehearsal, viva prep, archival verification.
- **Buffer:** two explicit buffer weeks (place them where exam risk is highest) and state what slips into them.
- **Every week** must have: task ID, owner, dependencies, files/artifacts, deliverable, acceptance criteria, a runnable verification command, effort estimate, top risk, and review gate.
- **Explicitly forbidden until their dependency is met:** hardware purchase before Week 9; dashboard work before the architecture freeze; any protected-role access before the signed gate; any new architecture or hyperparameter search after the Week 9 freeze.
- **Negative-result policy:** if Model P or the noise ladder fails, the plan must still converge to a complete thesis; state what is reported in each failure branch.

---

# ANTI-HALLUCINATION RULES

1. Never invent a number, file path, hash, or test count. Every number you state must have an artifact path you actually opened in this session, or be explicitly labelled `UNVERIFIED`.
2. Never claim you ran a command you did not run. Record the actual outputs.
3. If evidence is missing, write what is missing and the smallest safe probe that would resolve it.
4. Distinguish in every finding: directly inspected / reported-by-project / independently reproduced / your interpretation / unresolved.
5. Do not open protected WAV audio. Metadata and role counts only.
6. Do not launch training, scoring, or any experiment that writes to `results/` or `outputs/`. The verification battery above is the limit.
7. If a prior document and a committed artifact disagree, the artifact wins — and that disagreement is itself a defect row.

---

# FINAL RESPONSE FORMAT (your last message to the human)

1. **Executive verdict** — true maturity in one paragraph; the single most important finding.
2. **Completion vs evidence** — the 9-state ladder table.
3. **Top 5 defects** — severity, evidence path, consequence, fix effort.
4. **Claims status** — the count in each status bucket and the 3 most damaging unsupported claims.
5. **The single next action** — one sentence, plus why it outranks alternatives.
6. **Roadmap shape** — gates, owners, buffer weeks, and the critical path in ≤15 lines.
7. **What you could not verify** — and the probe that would resolve it.
8. **What you deliberately did not do** — training, protected data, code edits.
9. **Deliverables written** — exact paths.
10. **One concrete next instruction for the student.**

Stop after the audit and the plan. Do not begin executing the roadmap.

==== PROMPT END ====
