# Supervisor decision request — Source-only development and first target test

**Status:** Prepared for review on 2026-12-03. Decision pending.

Argus has a completed clean-source comparison on the same 120 MIMII DUE pump
recordings. B1 OCSVM has the lowest observed clean false-positive rate
(3.33%) and macro pAUC of 0.5833. The clean-trained B5 records pAUC of 0.5819
and recall of 36.11% at 15.56% FPR. Under reserved DEMAND noise, noise training
raises mean ROC-AUC by 2.17 percentage points, changes pAUC by −0.15 points,
reduces FPR from 42.64% to 23.06%, and reduces recall from 58.19% to 40.00%.
Clean section `00` loses 8.33 points of pAUC. These are descriptive development
results. [Common baseline comparison](../../day41_review.md) · [Controlled B5 protocol](../../b5_paired_fit_runner.md)

PSD Gate 2 expects an early source/target comparison before advanced domain
generalisation. The pump split assigns the available target test recordings to
the protected final partition. PSD Gate 6 governs that partition's first use.
[PSD scope-control gates](../../project_specification.md#33-scope-control-gates) · [Frozen split](../../split_protocol.md)

## Requested decision

Approve a narrow sequencing qualification for `PSD-G2` that permits one
preregistered source-only development ablation and defers the first target
measurement to the separately signed `PSD-G6` final evaluation. Keep the
existing split assignments and the strict source-only protocol. If Gate 2
requires earlier target evidence, record the independently governed benchmark
or cohort that can supply it and the rule permitting its use.

If the qualification is accepted, propose one Model P change, the existing
section-center compactness term at one fixed weight, against a matched
ordinary-training B5 control. Before fitting, freeze the seed list, training
and feature contract, augmentation, scorer and allowed data roles. Record the
co-primary ROC-AUC and standardized pAUC endpoints, the clean-section guard,
the allowed FPR/recall trade-off, the reporting and uncertainty rules, and the
stopping condition. Confirm the remaining noise-ladder scope and whether the
single published YAMNet baseline is feasible within the schedule. A separate
run approval must then identify the exact data and execution scope.

| Item to record | Supervisor disposition |
|---|---|
| Gate 2/6 sequence and first target evidence | Pending |
| Bounded source-only ablation and baseline control | Pending |
| Clean pAUC guard and frozen-threshold FPR/recall criteria | Pending |
| Noise ladder and genuine B4 feasibility scope | Pending |
| Non-author reviewer and final reproduction owner | Pending |
