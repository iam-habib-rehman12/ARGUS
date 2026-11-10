# PumpGuard Edge: D4 primary-claim decision worksheet

**AI RECOMMENDATIONS ONLY. NOT ADOPTED. NOT FROZEN. NOT AUTHORISED FOR EXECUTION.**

This worksheet advances the unresolved primary-claim decision in the existing D4 protocol, sections 7 and 9 [P1]. It does not start or complete a numbered experimental day. ADR-005 assigns day numbering to the mentor roadmap [P6]; a later document or calendar date does not pass a prerequisite gate. The existing protocol and approval records remain unchanged.

## 1. Review scope and state

**DI** = directly inspected source/documentation or Git metadata; **REC** = AI recommendation, not adoption; **P** = proposed design requiring a responsible research decision; **U** = unresolved. No experimental result or independent reproduction is reported here.

```json
{
  "schema_version": 1,
  "document_id": "d4-primary-claim-decision-worksheet-2026-11-09-v1",
  "record_kind": "ai_decision_worksheet_not_authorisation",
  "status": "DRAFT_RECOMMENDATIONS_ONLY",
  "project_display_name": "PumpGuard Edge",
  "repository_path": "D:/FYP/Argus",
  "prepared_date": "2026-11-09",
  "review_checkpoint_commit": "ac629e98637f2524740fbbd413ad13b24b2e85ef",
  "source_hash_capture_utc": "2026-11-09T05:59:01.4245022+00:00",
  "clean_at_source_capture": true,
  "reviewer": {
    "label": "GPT Sol (conversation-designated AI reviewer)",
    "independence": "DISCLOSED_SELF_REVIEW",
    "prior_implementation_and_draft_involvement": true,
    "institutional_authority_authenticated": false
  },
  "documentation_preparation_only": true,
  "is_authorisation": false,
  "institutional_approval_granted": false,
  "numbered_day_advanced": false,
  "gate0_passed": false,
  "protocol_frozen": false,
  "run_enabled": false,
  "experiment_execution_authorised": false,
  "authorised_data_query_budget": 0,
  "approved_future_query_allowance": null,
  "commit_authorised": false,
  "model_tests_run": false,
  "data_or_model_processing_performed": false,
  "retained_scoring_rule": "mean:none",
  "recommended_metric_option": "A",
  "recommendation_adopted": false,
  "protected_roles_excluded": [
    "normal_validation_source",
    "reserved_target_adaptation_normal",
    "final_source_test",
    "final_target_test"
  ],
  "attributable_research_disposition": {
    "decision_evidence_reference": null,
    "decision_maker_identity_and_authority": null,
    "decision_date": null,
    "adopted_metric_option": null,
    "adopted_estimand_and_weighting": null,
    "benefit_margins_and_clean_harm_limits": null,
    "uncertainty_and_multiplicity_contract": null,
    "implementation_route_and_carry_forward_recipe": null,
    "amendments_or_rejections": null
  }
}
```

**DI:** both [P1] and [P2] are tracked at the current review checkpoint, with unchanged recorded content hashes. Their earlier preparation-start descriptions remain historical snapshot facts; this worksheet neither rewrites them nor ratifies any commit. The clean-at-capture statement is not a claim that the working tree remains clean after adding this file.

**Scope:** documentation and source-metadata inspection only. No dataset, manifest/split rows, waveform, cache, checkpoint or archived score table is opened or hashed. No fitting, training, recalibration, builder, experiment or model-test execution is included. Existing AI recommendations do not substitute for institutional approval where required [P2, P4].

## 2. Scored alternatives and one recommendation

**DI:** the legacy declaration names both `roc_auc` and `standardized_pauc_max_fpr_0.1` as primary metrics [P3, evaluation]. It does not itself specify a joint success test, section/condition weighting or a prospective multiplicity contract [P1, section 7].

The scores below are **qualitative AI reviewer judgments, not measured model results, probabilities or estimates of improvement**. Each criterion uses an ordinal 1-5 scale, with 5 most favourable. Their simple sum ranks decision compatibility only.

| Option | Proposed metric roles | Preserves declared roles | Keeps low-FPR performance primary | Minimises retrospective endpoint changes | Total | AI disposition |
|---|---|---:|---:|---:|---:|---|
| A | Retain ROC-AUC and standardised pAUC as co-primary | 5 | 5 | 5 | 15 | APPROVE as the recommendation for attributable adoption, not as an adopted protocol |
| B | Standardised pAUC primary; ROC-AUC secondary | 1 | 5 | 2 | 8 | DEFER; requires an explicit scientific rationale and amendment |
| C | ROC-AUC primary; standardised pAUC secondary | 1 | 2 | 2 | 5 | DEFER; demotes the declared low-FPR endpoint and requires an explicit amendment |

**REC: recommend Option A.** It preserves the declared endpoints and prevents an improvement in one metric from silently cancelling deterioration in the other. Option A does not mean that either metric passing is sufficient, or that the metrics should be averaged into one score.

This review is **not outcome-blind**: historical development findings were already known during the wider audit. Prespecifying a new analysis before new execution does not erase that exposure. The recommendation is grounded in the existing metric declaration, not in which historical endpoint looks favourable. The reused selection cohort remains development evidence, not a fresh validation set [P1, section 7].

## 3. Proposed estimand for review, not an adopted analysis

**P question:** under matched clean-reference fitting, does the treatment improve both declared discrimination metrics on average across the fixed synthetic-noise grid, while meeting a predeclared clean-performance guard?

If adopted, each arm must retain its own encoder and reference fitted from the same eligible clean training-normal windows. Retain `mean:none`, the five-window recording mean, metric definitions and the normal-only threshold policy in [P1, sections 2-6; P5]. No reference sharing, score-standardiser fitting or per-SNR threshold refit is introduced.

### Proposed comparison and weighting

Use the carry-forward sets in [P1] only as **proposals**: paired seeds `22082026`, `22082027`, `22082028`; sections `00`, `01`, `02`; and the four noisy conditions `demand_snr_+12db`, `demand_snr_+6db`, `demand_snr_+0db`, `demand_snr_-6db`. Keep `clean` separate from the noisy average.

For each metric, seed, condition and section, calculate the metric on the same eligible labelled selection parent recordings for the two arms, then subtract control from treatment. Pair complete recording identities and within-seed/condition mixtures; do not assume mixture identity across different seeds or SNRs.

```text
d[m,s,c,h] = metric_m(treatment scores[s,c,h]) - metric_m(control scores[s,c,h])
D_noisy[m] = mean_over_seeds(mean_over_noisy_conditions(mean_over_sections(d[m,s,c,h])))
D_clean[m] = mean_over_seeds(mean_over_sections(d[m,s,clean,h]))
```

Here `m` identifies one of the two separate metrics, `s` a paired seed, `c` a condition and `h` a section. Metric calls use the corresponding common labels; the expressions above are mathematical definitions, not executable code.

**P:** equal weights at each averaging layer make this an average over the declared stress grid and known sections, not an estimate weighted by industrial noise prevalence. This is a proposed macro-average of within-section metric differences, **not** an AUC of pooled scores, an average of the two endpoints, or an automatically inherited legacy estimator. It needs explicit adoption and separately scoped implementation if accepted.

All seed/condition/section cells and their two-arm differences must remain visible, including adverse Section 02 results. A positive macro-average can hide a harmful section or SNR; it cannot support an every-section or every-condition robustness claim. Do not renormalise weights after dropping an undefined, missing or unfavourable cell. An undefined required metric blocks the proposed aggregate until the frozen handling rule is satisfied; no class counts or sparse-group adequacy have been verified here.

### Proposed claim and clean-harm guard

**P logical form:** a joint benefit statement would require the adopted lower uncertainty bound for **each** `D_noisy[m]` to exceed its prespecified benefit margin, **and** the adopted clean-performance guard to pass. The benefit margins, clean-harm limits and uncertainty rule are all unset. Zero is not silently substituted for a missing margin.

A guard on `D_clean[m]` would protect only the corresponding macro-average. If the intended claim requires protection for every section, its section-specific guards and uncertainty treatment must also be fixed before outcomes are viewed. The responsible research reviewer must choose the scope; this worksheet does not select a convenient one after inspection.

Thresholded FPR, precision, recall, F1 and confusion matrices remain secondary reports, with undefined values and reasons retained. ROC/pAUC benefit does not guarantee acceptable operating-point FPR. Any operational FPR stop/go requirement must be separately specified before freeze, not copied from AUD-001's different scoring-candidate rule. Conservative calibration on clean normals is not a guarantee of selection/noisy-condition FPR at most 0.10 [P1, sections 4 and 7].

### Uncertainty and multiplicity consequences

- **P:** compare arms using paired parent-recording vectors carrying all seeds and conditions together. Preserve common labels and section membership. Five windows are not five independent outcomes; three seeds on one cohort are not three independent datasets.
- **U:** recording/session grouping, section/class stratification, reused noise-parent dependence, sparse/undefined cases, replicate count, RNG, interval method and coverage must be justified and adopted. A recording bootstrap is not automatically valid under unresolved parent/session dependence. Conditional uncertainty for fixed models/realised mixtures does not quantify future training-seed or environment variability.
- **P:** a single, fully prespecified conjunctive claim that requires *both* co-primary endpoints to pass can use intersection-union logic. Valid component tests at a common level can control that conjunctive claim without automatically requiring a two-endpoint Bonferroni split. This is a logical design observation, **not** validation of an available bootstrap procedure or a significance claim on reused development data.
- **U:** separate endpoint, condition, section, seed, model or alternative-analysis claims create additional multiplicity decisions. Marginal intervals are not simultaneous confidence coverage. A primary/secondary hierarchy also needs a frozen testing/reporting rule; choosing one primary does not make the remaining analyses unrestricted.
- **STOP:** do not infer a valid hypothesis-test p-value merely from the fraction of uncentred bootstrap treatment-minus-control replicates below zero, select the best seed/SNR, or import AUD-001's acceptance rule. Past adaptive exposure is not repaired by a newly declared confidence level or multiplicity correction [P1, sections 7-8; P5].

## 4. Attributable decision worksheet and stop/go

The following are decision prompts, **not completed approvals**. Record the responsible review in a new attributable disposition; do not fill historical templates or backdate an approval.

| Required decision | Concrete proposal to accept, amend or reject | Current state |
|---|---|---|
| Metric roles | Option A: retain both declared primary metrics; no compensating one-metric pass | U: recommendation only |
| Estimand and weighting | Separate noisy macro-deltas for each metric, equal seed/noisy-condition/section weights; clean analysed separately | U: new analysis-plan proposal, not an inherited or implemented estimator |
| Benefit and harm | Set explicit benefit margins and clean-harm limits; decide average-only versus per-section guard scope and any operating-point FPR guard | U: no numerical criteria adopted |
| Inference contract | Specify pairing/dependence assumptions, grouping, sparse-case handling, RNG/replicates, interval/test method, coverage and complete claim family | U: no procedure or error-control guarantee adopted |
| Implementation route | Carry forward [P1]'s recommendation for a fresh prospectively identified paired execution, not unverified checkpoint reuse | U: route, recipe and producing identity not adopted |
| Remaining authority/access prerequisites | Preserve [P1, sections 5, 8-9]: D1-D5 dispositions, noise admission and staged access, query accounting, permitted-stage lineage/hash closure, verified implementation and separate execution permission | U: no gate passage or allowance granted |

**STOP:** a metric-role decision alone does not freeze the protocol. Missing margins, weights, valid uncertainty/sparse-case rules, required dispositions or permissions remain blockers. All prospective data hashes/counts and execution bindings in [P1] stay unset. The current authorised query budget remains **zero**; the historical query count remains **unknown**, not zero.

**Bounded interpretation:** any later allowed comparison is source-development evidence under the specified synthetic mixtures. It does not establish unseen-target/environment generalisation, historical reproduction, final-test performance, mechanical fault diagnosis, actual INT8 execution or physical edge performance. No maturity state beyond documentation preparation advances here.

## 5. Evidence bindings and validation boundary

The following SHA-256 values bind reviewed **working-copy source/configuration/document bytes** at the stated checkpoint, not datasets or generated model artifacts. Legacy execution flags and data paths in [P3] are inert historical declarations; they are not a runnable prospective configuration or access grant. [P1]'s own source bindings retain their original snapshot meanings.

```json
[
  {"id":"P1","path":"docs/audits/d4_protocol_preparation_2026_11_09_v1/protocol_draft.md","sha256":"d6117ec409a101909cb35fd418ec5c99aaeb4053555d8fa72f599365ac2b357e"},
  {"id":"P2","path":"docs/audits/gate0_ai_review_2026_11_09_v1/recommendation_record.json","sha256":"27b29780f0b6a4a8e2c966e95ae9ab7ab495c0d37153c9e4a7acf24972712418"},
  {"id":"P3","path":"configs/experiments/due_demand_b5_augmentation_v1.toml","sha256":"070a9ef6426615fea36cd8ac1a668a44a42d3a706db763e10b6fd2bb49cc74aa"},
  {"id":"P4","path":"docs/audits/gate0_reconciliation_2026_11_07_v1/decision_request.md","sha256":"becc584edf2138b2744de12ec6c9a65f6c3b0a8220226220d94b66e98116c62a"},
  {"id":"P5","path":"docs/decisions/ADR-009-score-standardisation-fit-role.md","sha256":"89a9756d21f02d519a784ca32b9d542ed2f8c9e923cc2f942487f4970108a241"},
  {"id":"P6","path":"docs/decisions/ADR-005-roadmap-controls-day-numbering.md","sha256":"99eb5c81f3a9528d4e83d48b0d8168bd99aadc59f0decdda0b7c4df63b2f8e06"},
  {"id":"P7","path":"docs/audits/project_status_2026_11_07_v1/audit.md","sha256":"b80a384ff9a06ceb0326850d754c94fb6286caca01e4b679f8fae54c72da5a2c"}
]
```

Document validation is limited to JSON structure, internal choice/claim consistency, citation and parent-hash bindings, retained permission/role safeguards and Git preservation scope. It is not clean-tree gate verification, a model-test rerun, dataset-lineage acceptance or experimental evidence. The earlier 47 synthetic repair-test passes remain previously observed evidence, not tests run for this worksheet [P2, prior_test_evidence].

**One next instruction:** have the responsible research reviewer record an attributable adoption, amendment or rejection of the section 4 design package, beginning with recommended Option A; keep execution permission separate and withheld.
