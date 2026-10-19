# Day 34 review — controlled noise experiment readiness

> **Superseded:** on 2026-10-04 the project owner reaffirmed MIMII DUE as the
> primary dataset and approved proceeding under a bounded, recording-level
> protocol that states the unknown parent-session lineage as a limitation.
> The audit below remains the historical status on 2026-10-03. See
> `docs/decisions/ADR-008-mimii-due-primary.md` and
> `docs/due_demand_experiment_plan.md`. No real-data augmentation run has
> occurred.

- Date: 2026-10-03 (Asia/Karachi)
- Gate: **not authorized to execute or freeze a dataset experiment**
- Scope: reviewed existing protocols and receipts only; no audio, model, score,
  threshold, or final-test data was accessed.

## Question → audit → evidence → conclusion

**Question.** Can the project responsibly freeze and run a controlled
noise-augmentation comparison now?

**Audit.** Reconciled the Day 33 split-lineage evidence, the prospective
noise-augmentation protocol, and the noise-source registry/admission decision.

**Evidence.** The frozen split has unique recording IDs and byte hashes, but
parent-recording/session lineage is unknown for every row. The leakage receipt
marks this not evaluable. More importantly, the current
`docs/noise_augmentation_experiment_protocol.md` explicitly says to refuse a
real-data comparison while lineage remains unknown. The DEMAND admission
review remains `withheld_pending_manual_review`; its 272 files are unassigned,
and the registry says real training augmentation is not authorized. The only
noise execution receipts so far are synthetic software fixtures: Day 30 tests
the SNR pipeline and Day 31 tests pipeline-to-B5 wiring, not MIMII performance.

The previous `p=0.5` and `[-6, 0, 6, 12] dB` values are identified in the
existing protocol as software-test candidates, not selected scientific
settings. The primary augmentation policy is still unselected. Freezing these
as a real experiment now would silently make research-design decisions and
would not clear the lineage or source-admission gates.

**Conclusion.** No dataset experiment configuration is frozen or executable
today. Do not train the clean/augmented pair, inspect development audio for
this experiment, or access either final-test role. Keep Day 30/31 conclusions
limited to deterministic synthetic software validation; they do not establish
robustness or model improvement.

## Human decisions/evidence needed to reopen the gate

1. Resolve parent/session lineage from authoritative metadata, or approve and
   document a conservative isolation rule that is consistent with the
   project's evaluation policy. Do not infer identity from filenames, section
   labels, or unequal hashes.
2. Name a legally cleared noise source and record its source-use permissions,
   or explicitly decide whether the intended claim is limited to a controlled
   synthetic perturbation. Synthetic-only evidence must not be called real
   environmental-noise robustness.
3. Once those prerequisites are resolved, prospectively approve the actual
   SNR/probability schedule, paired seed list, noisy evaluation conditions,
   score aggregation, and threshold policy before any model run.

These are research/source-governance decisions, not coding tasks Codex can
resolve on the user's or supervisor's behalf. No hardware purchase is needed
for this gate.

## Acceptance checks

- [x] Readiness status agrees with the frozen split and source-admission
  evidence.
- [x] Smoke-test SNR/probability candidates are not silently promoted to a
  research treatment.
- [x] DEMAND remains unadmitted and optional; no external or raw audio is read.
- [x] No split, model, experiment result, threshold, or primary-test artifact
  is changed.
- [x] The experiment remains blocked with concrete reopening requirements.

## Checks run

- Repository smoke tests: 34 passed.
- Repository policy check: PASS; 340 tracked/untracked candidate paths.
- `python -m json.tool project/issues.json`: PASS.
- `git diff --check`: PASS.

## Next gate

Resume preregistration only after the required lineage/isolation and
noise-source/claim decisions are recorded. Then freeze one experimental
variable, paired seeds, unchanged B5/features/splits, clean validation,
separate noisy development conditions, and the metric/threshold plan. The
primary final test remains untouched.
