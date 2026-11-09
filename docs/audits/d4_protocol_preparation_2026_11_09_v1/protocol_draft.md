# PumpGuard Edge: D4 matched-reference B5 protocol draft

**DRAFT ONLY. NOT FROZEN. NOT AUTHORISED FOR EXECUTION.**

This document prepares the D4 proposal requested in the conversation. It does not pass Gate 0, adopt institutional decisions, grant data access, implement a driver, authorise fitting or create commit permission. Existing approval records remain unchanged. The AI drafter previously helped implement AUD-001/AUD-002; this is disclosed implementation involvement, not independent experimental validation.

## 1. Scope and machine-readable preparation state

The JSON below is documentation metadata, **not an executable experiment configuration**. Preparation follows the request to start the previously identified documentation-only D4 step. No broader permission is inferred.

```json
{
  "schema_version": 1,
  "document_id": "d4-matched-reference-b5-protocol-draft-2026-11-09-v1",
  "record_kind": "documentation_only_protocol_draft_not_authorisation",
  "status": "DRAFT_NOT_FROZEN_NOT_AUTHORISED_FOR_EXECUTION",
  "project_display_name": "PumpGuard Edge",
  "repository_path": "D:/FYP/Argus",
  "prepared_date": "2026-11-09",
  "review_basis_commit": "e9d0194fde4170b55d85720ad3866c8e15e14b89",
  "preparation_checkpoint_commit": "e9d0194fde4170b55d85720ad3866c8e15e14b89",
  "source_hash_capture_utc": "2026-11-09T04:59:26.8275385+00:00",
  "checkpoint_rechecked_utc": "2026-11-09T05:34:30.7340923+00:00",
  "preparation_start_clean": false,
  "pre_existing_untracked_files": [
    "docs/audits/gate0_ai_review_2026_11_09_v1/recommendation_record.json"
  ],
  "documentation_preparation_only": true,
  "is_authorisation": false,
  "institutional_approval_granted": false,
  "gate0_passed": false,
  "protocol_frozen": false,
  "run_enabled": false,
  "experiment_execution_authorised": false,
  "authorised_data_query_budget": 0,
  "commit_authorised": false,
  "model_tests_run_during_preparation": false,
  "data_or_model_processing_performed": false,
  "retained_scoring_rule": "mean:none",
  "legacy_carry_forward_proposal": {
    "adopted_for_prospective_execution": false,
    "arm_labels": ["due-b5-unaugmented-v1", "due-b5-demand-augmented-v1"],
    "paired_seeds": [22082026, 22082027, 22082028],
    "fixed_epochs": 12,
    "augmentation_probability": 0.5,
    "training_snr_db": [-6.0, 0.0, 6.0, 12.0],
    "evaluation_conditions": ["clean", "demand_snr_+12db", "demand_snr_+6db", "demand_snr_+0db", "demand_snr_-6db"],
    "declared_primary_metrics": ["roc_auc", "standardized_pauc_max_fpr_0.1"],
    "calibration_maximum_normal_fpr": 0.1,
    "recording_window_count": 5,
    "reference_fitting_unit": "training_window_embedding",
    "reference_input_condition_for_both_arms": "clean_unaugmented_training_normal",
    "reference_estimator": "section_conditional_LedoitWolf_assume_centered_false_store_precision_true"
  },
  "protected_roles_excluded": [
    "normal_validation_source",
    "reserved_target_adaptation_normal",
    "final_source_test",
    "final_target_test"
  ],
  "decisions_required_before_freeze": {
    "implementation_route_and_carry_forward_recipe": null,
    "primary_claim_estimand_and_condition_section_weighting": null,
    "success_and_clean_harm_criteria": null,
    "uncertainty_resampling_replicates_rng_and_sparse_group_policy": null,
    "multiplicity_family_and_adjustment": null,
    "query_unit_debit_retry_and_inspection_rules": null,
    "noise_admission_authority_and_access_staging": null,
    "governing_gate_and_historical_acceptance_dispositions": null,
    "protocol_freeze_approval_evidence": null
  },
  "data_closure_not_performed": {
    "source_manifest_sha256": null,
    "eligible_split_sha256": null,
    "audio_lineage_audit_sha256": null,
    "clean_feature_cache_sha256": null,
    "training_noise_manifest_sha256": null,
    "evaluation_noise_manifest_sha256": null,
    "noise_parent_disjointness_receipt_sha256": null,
    "eligible_training_parent_count": null,
    "eligible_calibration_normal_parent_count": null,
    "eligible_selection_parent_count": null
  },
  "implementation_and_execution_bindings": {
    "prospective_experiment_id": null,
    "producing_code_commit": null,
    "prospective_configuration_sha256": null,
    "environment_lock_sha256": null,
    "synthetic_implementation_verification_receipt_sha256": null,
    "new_immutable_output_destination": null,
    "execution_approval_evidence": null,
    "historical_selection_query_count": null,
    "approved_future_query_allowance": null
  },
  "generated_artifact_hashes_available_only_after_authorised_generation": {
    "model_hashes": null,
    "reference_hashes": null,
    "threshold_hashes": null,
    "execution_receipt_sha256": null
  }
}
```

The prior AI recommendation record is already an **untracked local file** at preparation start. Its SHA-256 is preserved in [S14]. This documentation work is not a clean-tree gate verification or committed-builder replay.

Evidence labels used below: **DI** = inspected source/configuration/documentation; **PR** = project-recorded historical description, not reproduced here; **P** = prospective proposal needing adoption; **U** = unresolved. Source/configuration declarations do not prove dataset membership, runtime execution or historical authorisation.

## 2. Research question and the change being isolated

**P:** Under the same clean-reference fitting policy, how do the fixed unaugmented and DEMAND-augmented B5 encoders differ on the reused source-development cohort under the predeclared acoustic conditions?

**DI:** The legacy control embeds clean training windows with its own trained encoder and fits section references. The treatment instead fits references from an extra `provider(12)` view after the twelve training epochs. Training requests provider epochs 0 through 11. The extra view uses augmentation probability 0.5, so it is not necessarily an all-noisy matrix. The old contrast therefore changes both training augmentation and reference-fitting input conditions. [S3], [S6: control reference block 859-868 and treatment block 928-940], [S8: training provider loop].

**Required D4 invariant:** each arm fits its own reference from its own encoder's embeddings of the **same eligible clean training-normal windows**, using the same estimator and policy. Matched policy does **not** mean shared numerical covariance, a borrowed control reference, pooled encoder spaces, or identical learned BatchNorm statistics.

The intended future implementation delta is confined to the treatment reference-input pass. It does not estimate how much the historical confound changed old results, repair historical producing-code provenance, or create an independent selection cohort. Historical outputs stay unchanged. [S10], [S12 sections 4 and 6], [S15 section 4.2].

## 3. Declared baseline and proposed carry-forward recipe

The following values are **DI legacy declarations and P carry-forward choices**, not a frozen new run. The exact source/configuration bytes are bound in section 11.

| Element | Declared contract to preserve if adopted |
|---|---|
| Comparison | Two arms only: unaugmented control and DEMAND-augmented treatment. A future run needs a distinct prospective experiment identity; old output identities must not be reused to imply historical compliance. |
| Seeds and training | Paired seeds 22082026, 22082027 and 22082028; 12 fixed epochs; no early stopping or searches. |
| Encoder | Existing compact CNN configuration: float32 1 x 198 x 64 log-mel input, depthwise-separable encoder, 128-dimensional pre-classifier embedding and three section classes. Use the complete model configuration [S4], not a hand-reconstructed architecture. |
| Objective and optimiser | Normal-only section-identity cross-entropy; AdamW, learning rate 0.001, weight decay 0.0001, batch size 64; remaining settings by [S4]. These are declarations, not measured training outcomes. |
| Input normalisation | One per-mel mean/population-standard-deviation normaliser fitted on clean training windows/time frames and shared across arms. This preprocessing normaliser is distinct from score standardisation. |
| Training augmentation | Probability 0.5; SNR values -6, 0, +6 and +12 dB sampled uniformly per parent/epoch; augment the full parent before fixed two-second windows. |
| Evaluation | `clean` plus `demand_snr_+12db`, `demand_snr_+6db`, `demand_snr_+0db`, `demand_snr_-6db`. Clean means unaugmented DUE input, not proven noise-free audio. |
| SNR definition | RMS of the original DUE waveform versus RMS of the added DEMAND component. Do not reinterpret this as verified total ambient SNR. |
| Reference estimator | Per known section: `LedoitWolf(assume_centered=False, store_precision=True)` over individual 128-dimensional training-window embeddings; retain location and precision. |
| Score | Squared Mahalanobis distance to the recording/window's known-section reference. Score each window, then average exactly five window scores per parent recording. Do not score a mean embedding or fit covariance to recording means. |
| Execution settings | Declared CPU, one thread and deterministic algorithms by [S4]. This is not a hardware-performance claim or confirmation of the installed environment. |

Sources: [S3-S8]. Keep architecture, preprocessing, training schedule, estimator, fitting unit and aggregation unchanged unless a separately reviewed protocol revision expressly changes the question. No Model P, alternative model, score-standardiser, extra seed, new SNR tier or hyperparameter search is included.

**P route recommendation:** prefer a fresh, prospectively identified paired execution once separately authorised. Reusing historical checkpoints is not an approved shortcut: it requires traceable producing identity, an explicit reuse decision and the same query/interpretation limits. No checkpoint is opened during this preparation. The route remains unresolved in the metadata.

## 4. Role, lineage and calibration contracts

| Role | Permitted purpose only in a later separately authorised implementation/execution |
|---|---|
| `model_train_source_normal` | Normal-only encoder fitting, input-normaliser fitting and clean section-reference fitting. Never include selection, calibration, target or anomaly records in these fits. |
| `threshold_calibration_source` | Fit each scalar threshold using source-domain normal recordings only. Never fit references or score-standardiser location/scale parameters. |
| `model_selection_source` | Frozen comparison/scoring, with explicit prior-exposure disclosure. Never fit the model, normaliser, reference or threshold on these records. |

`normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test` and `final_target_test` remain unread during development. The legacy TOML's `validation_role`, `same_clean_validation` and source-to-target wording are not permission to use those roles. The prospective design must not introduce validation-based checkpoint selection. [S1], [S3], [S11-S14].

Before any later feature/cache/window write, the appropriate lineage guard, including `development_cache_write` where applicable, must validate parent identity, byte-level SHA-256 and sample bounds. Preserve inherited roles, sections and labels, verify split disjointness, and reject missing or ambiguous provenance. Existing paths or cached outputs are not proof of validation. Actual eligible counts and data hashes are deliberately unset here.

**ADR-009 is retained:** `mean:none` means no score-standardiser fitting. In particular, no calibration-fit standardiser processing or diagnostic replay is introduced. Input preprocessing normalisation does not change that restriction. [S11].

**DI/P calibration carry-forward:** fit one threshold per arm and seed from the same clean calibration-normal parent identities, then reuse that arm/seed threshold across all evaluation conditions. Different numerical thresholds across arms are expected because their scores differ; the fitting policy and eligible parents must match. [S6: `_fit_normal_threshold` and evaluation], [S9].

The existing conservative algorithm uses `score >= threshold`, permits `floor(0.1 * n + 1e-12)` empirical calibration false positives, and chooses the lowest qualifying candidate from sorted distinct normal scores plus the finite `nextafter(max_score, +inf)` candidate. It rejects empty, duplicate, non-source, non-normal, wrong-role or non-finite calibration inputs. This is a finite-sample empirical calibration contract, **not** a guarantee that selection/noisy-condition FPR is at most 0.10. Do not replace it with an unspecified quantile, tune it on noisy outcomes or refit per SNR. [S9: `fit_conservative_normal_threshold`, `threshold_metrics_binary`].

**P minimum calibration reporting:** normal-only fit diagnostics and threshold provenance. Calibration anomalies or noisy-calibration analyses must not tune decisions; any additional diagnostic scoring needs explicit predeclaration and query accounting. Calibration diagnostics are not held-out performance.

## 5. Noise authority, pairing and staged access

**Required:** isolate environmental noise before windowing at original parent/session and archive-group level. Training and evaluation sets must have empty intersections of parent IDs, archive IDs and file digests. Preserve parent file hash, archive group, channel/crop provenance, sample bounds and inherited noise role. Different byte hashes alone do not establish independence of aliases, re-encodings or related channels. No manifest parsing, audio hashing or lineage audit execution occurs in this draft. [S2].

**DI legacy pairing:** both arms receive the same noisy feature matrix for a given seed/SNR. Selection is keyed by `(seed, snr_idx + 100, record_id, 0)`, and window placement follows parent/window lineage order. Mixtures are not guaranteed to be identical across different seeds or SNRs. [S6: noisy evaluation around 1096-1158].

**P minimal carry-forward:** preserve within-seed/condition arm pairing, the fixed condition order and the deterministic mixture-selection policy. Reconcile input identities and byte/provenance bindings before comparing arm scores. Do not silently change to a shared mixture map across all seeds: that is a separate design choice, not required to fix the reference-input confound. Record RNG streams and realised mixture identities; do not treat seed-dependent noise draws as additional independent datasets.

**U staged-access dependency:** [S3] declares evaluation-noise role `augmentation_noise_eval_only` with access `after_full_final_batch_freeze_only`. D5 must identify the controlling admission record and define that freeze stage and any permitted metadata preflight. Do not open evaluation-noise manifests or audio early merely to populate this draft's hash fields. Do not equate this phrase with permission to open protected machine final-test roles.

If complete input closure before execution conflicts with that access timing, stop and obtain an explicit staged-freeze/verification disposition. Scientific choices must remain frozen before outcomes are viewed; later permitted binding of generated artifacts must not become an opportunity to change hypotheses. This draft neither resolves the conflict nor proves the historical noise use was unauthorised. Archive-group holdout must not be relabelled as verified unseen-environment generalisation. [S12 section 6], [S14-S16].

## 6. Future implementation contract, not an implemented driver

The following is a prospective sequence, not an execution instruction:

1. Satisfy the approved staged preflight, role/lineage checks and query reservation at the point each access becomes permissible.
2. Train the fixed paired arms on the same eligible source-normal parents under the adopted recipe; preserve paired initialisation/order semantics. Training augmentation is the intended model-training difference.
3. Freeze each arm's encoder. With `eval()` and `no_grad()`, embed the same clean training-window cohort through each arm's **own** encoder. Do not request `provider(12)` for treatment reference fitting.
4. Fit separate known-section window-embedding references under the same Ledoit-Wolf policy. No shared covariance across encoder spaces and no evaluation-time updates.
5. Score clean calibration normals, aggregate five window scores per recording and fit the separate arm/seed thresholds under section 4.
6. Only after the applicable batch freeze and evaluation-access permission, score the complete frozen selection grid using paired inputs; preserve seed/arm/condition/role/section/parent identities.
7. Reconcile identities and finite values before calculating paired differences, report all required cells and debit the approved ledger for attempts and inspections.
8. Write new immutable artifacts and receipts; retain failures and adverse/inconclusive results without silently adding runs or changing the plan.

**Do not run the legacy experiment TOML or `run_due_demand_b5_comparison()` as this protocol.** The TOML contains historical enabled/executed flags, and the legacy loader/runner can access audio, lineage, caches and training while retaining the unmatched treatment reference pass. `run_b5_scoring_ablation.py` is likewise not a new matched-reference driver. This draft creates neither a run configuration nor source changes. [S3], [S6], [S11], [S14].

Future implementation requires a separately bounded scope, a distinct prospective identity, deterministic pairing checks and synthetic contract verification before data execution. Preserve existing source/configuration versions and historical outputs rather than rewriting them to appear compliant.

## 7. Measurement, uncertainty and claim limits

**DI baseline declarations:** [S3] names both ROC-AUC and McClish-standardised pAUC at maximum FPR 0.10 as primary metrics, with thresholded FPR, precision, recall, F1 and confusion matrices as secondary metrics. Keep both declared metrics visible; do not choose a historically favourable one or SNR after inspecting outcomes. The new primary/co-primary claim, aggregation, condition/section weighting and harm/success rule remain unfrozen.

Raw pAUC and its McClish-standardised form are different quantities. Preserve their definitions and labels from [S9: `partial_roc_auc_binary`]. Higher anomaly score means more unusual acoustic behaviour, not a mechanical fault diagnosis.

**P reporting/inference proposal requiring adoption:**

- Calculate metrics from parent-recording scores for each seed, arm and condition; show section-specific results without discarding weak sections. Display paired treatment-minus-control differences, with clearly labelled descriptive seed summaries.
- Never count five windows as five independent recording outcomes or treat three seeds over one reused cohort as three independent datasets. Preserve full pairing rather than pooling `3 x N` rows into an independent sample.
- Consider paired parent-recording bootstrap inference, with the same sampled recording identities carried through both arms and their complete seed/condition score vectors. Section/class stratification, physical/session grouping and dependence from reused noise parents must be justified before freeze.
- Distinguish uncertainty conditional on the fixed trained models and realised mixtures from uncertainty over future seeds or environments. Bootstrap replicate count, RNG, grouping, sparse-stratum handling and any cross-seed inference remain unset.
- If multiple inferential claims are intended, freeze the complete multiplicity family and adjustment. Do not inherit AUD-001's scoring-candidate acceptance rule as the primary hypothesis test for this different experiment.
- Preserve explicitly undefined secondary metrics and their reason fields; do not substitute zero or silently drop cells. Missing classes in a required ROC/pAUC cell block that comparison pending the predeclared sparse-data rule. Undefined-metric reporting must have a verified contract before execution. [S9], [S14-S15].

`model_selection_source` is previously exposed development data. New training or a prospective plan does not make it a fresh independent validation set. Interpret any eventual result as a bounded source-development comparison under the specified synthetic-noise conditions. Do not claim final-test performance, target-domain generalisation, causal mechanical diagnosis, universal noise robustness or physical edge readiness. Historical reproduction remains open.

## 8. D5 query ledger and future artifact schema

**Current allowance: zero. Historical selection-query count: unknown, not zero.** No query is reserved, spent or granted by this document.

**P:** use an append-only ledger that distinguishes attempted runs, score generation, outcome inspection/reanalysis, calibration and inferential comparisons. Include failures, partial runs and retries. Each entry should bind the applicable authorisation, protocol/code/configuration identity, data role, arm/seed/condition, cohort/mixture identity, purpose, debit rule, outputs and stop/go outcome. Freeze what constitutes a query and how repeated inspections/dependent metrics are counted before execution.

The proposed two-arm, three-seed, five-condition selection grid has **30 planned scoring cells**. This is design arithmetic, not a sample count, independent-query count, executed experiment or authorised budget. Calibration/fitting exposure, repeated analysis and other accesses must be accounted for separately under D5. Metric-row totals cannot be used to reset historical exposure or create an allowance.

**P future reporting schema:** include `protocol_id`, `run_id`, `arm_id`, `model_seed`, `evaluation_condition`, `split_role`, `section`, `parent_record_id`, reference-fit role/input condition, aggregation/standardisation identifiers, and model/reference/threshold/preprocessing hashes. Window records additionally retain parent SHA-256, window index and sample bounds. Actual class/parent counts come from later authorised validation, not from hard-coded expectations copied into this draft.

The current Section 02 ablation report pools arm and fit-role identities. Do not reuse it as an identity-preserving report without a separately authorised correction. [S14: remaining reporting limitation]. Each future receipt must bind the producing commit, configuration and environment, approved inputs and their permitted-stage verification, model/reference/threshold outputs, comparison completeness, failures, query ledger and authorisation evidence. The destination must be new and immutable; no output directory or artifact is created now.

## 9. Freeze decisions and stop/go contract

| Decision or binding | Current disposition | Required before the relevant next stage |
|---|---|---|
| Implementation route and recipe | U; fresh prospective paired execution recommended, not adopted | Responsible research decision; exact prospective identity and recipe. |
| Primary/co-primary claim and weighting | U; historical metric suite identified | Scientific claim/estimand, weighting, success/harm criteria and multiplicity rule fixed before new outcome access. |
| Uncertainty and sparse/undefined cases | U; paired parent-level approach proposed | Exact resampling/dependence treatment, replicate/RNG settings and failure semantics. |
| Noise authority and staged freeze | U; old access restriction remains visible | Controlling admission decision, parent-safe scope and permitted timing of metadata/content access. |
| Data and lineage closure | Not performed; all prospective counts/hashes unset | Explicitly authorised verification at the permitted stage; no reuse of unverified legacy pins. |
| Query contract and allowance | U; current authorised budget 0 | Ledger definition, exposure accounting, debit/retry rules and a bounded authorisation. |
| Implementation and environment | New matched-reference driver not implemented | Separately authorised code scope, reviewed producing commit, configuration/environment binding and verification receipts. |
| Governance and freeze evidence | AI recommendation only; Gate 0 unpassed | Applicable D1/D2/D3/D4/D5 dispositions and attributable freeze approval. No automatic waiver of historical reproduction requirements. |
| Artifact and execution bindings | U | New immutable destination and separate execution permission; generated hashes recorded only after authorised generation. |

**STOP** for missing permission or mandatory bindings; role/lineage/hash mismatch; noise-parent overlap or unresolved dependence; non-finite inputs; duplicate/missing identities or cells; unequal arm inputs; forbidden fitting; protocol drift; exhausted/undefined query accounting; or an undefined required endpoint without its frozen handling rule.

A reviewable draft may contain explicit unresolved fields. A frozen design cannot leave required scientific choices undecided. An executable protocol additionally needs permitted-stage input closure, verified implementation, an eligible clean checkout and separate execution permission. Neither this draft nor a future freeze alone permits data access, model fitting, institutional sign-off or commits.

**One next action:** review the freeze-decision table and record the responsible research/authority dispositions, beginning with the primary/co-primary claim and adopted implementation route. Do not start implementation or execution from this draft.

## 10. Preparation checks and preservation boundary

Only source/configuration/documentation and Git metadata were inspected. The noise-lineage skill's invariants were read; its manifest/audio audit procedure was **not executed**. No model was imported or run, and no dataset, waveform, split row, cache, checkpoint or archived score table was opened or hashed.

Preparation adds this Markdown document only. It preserves the pre-existing untracked AI recommendation record, all tracked source/configuration files, approval templates, prior addendum and historical artifacts. Model tests and experiments were not rerun. Document validation checks metadata, citations, configuration carry-forward declarations, source/document hash bindings and file scope; it is not experimental evidence or gate acceptance.

## 11. Source/configuration/document bindings

The following hashes bind **inspected working-copy source/configuration/document bytes**, not prospective datasets. Legacy data paths/digests and execution flags contained inside old configurations are declarations only and were not transferred into the unset prospective data closure fields. [S14] is a pre-existing untracked local recommendation record; it is not represented as part of commit `e9d0194` or as an approval.

```json
[
  {"id":"S1","path":"AGENTS.md","sha256":"231335f66ecf451170ca1630b5d7af81e3f2f6acc7aa914b9d380577adceab61","binding":"tracked_worktree_at_capture"},
  {"id":"S2","path":".codex/skills/noise-lineage-audit/SKILL.md","sha256":"aca39eb0322cc1f7a3f4123d38b0de2bb182c5e8d88722661bde2e1275c0d5fd","binding":"tracked_worktree_at_capture"},
  {"id":"S3","path":"configs/experiments/due_demand_b5_augmentation_v1.toml","sha256":"070a9ef6426615fea36cd8ac1a668a44a42d3a706db763e10b6fd2bb49cc74aa","binding":"tracked_worktree_at_capture"},
  {"id":"S4","path":"configs/models/compact_cnn_v1.toml","sha256":"db73d84fbc43590aa2748f4c33fbf5c8c3fc0210837cf2ee025ba6adbfb0b2ca","binding":"tracked_worktree_at_capture"},
  {"id":"S5","path":"configs/preprocessing/mimii_due_pump_features_v1.toml","sha256":"2b764ffad795e7bb6447126243ed349613bf92435f33aa2cc8661e663832cc11","binding":"tracked_worktree_at_capture"},
  {"id":"S6","path":"src/argus/models/due_demand_b5.py","sha256":"6e1d241b35fee0c6debf5036b50986582847dc9e460bc23eb7923ca63b3719b2","binding":"tracked_worktree_at_capture"},
  {"id":"S7","path":"src/argus/models/compact_cnn.py","sha256":"bdf5b3bfac13f2e38a7f6b02a763c0362c06209a84d76bd8082d3b2b250e5e63","binding":"tracked_worktree_at_capture"},
  {"id":"S8","path":"src/argus/models/compact_cnn_development.py","sha256":"fb01df9f14182c40475242befc250aa185bac97980da6690858a97794b0de1b2","binding":"tracked_worktree_at_capture"},
  {"id":"S9","path":"src/argus/evaluation/metrics.py","sha256":"b1a83ff4bb23506d2fb22d3d883acab92b043cd91ca24ade2c7f5d7aeab96fba","binding":"tracked_worktree_at_capture"},
  {"id":"S10","path":"docs/day37_review.md","sha256":"9d65151b9bea30ef9b9529efa6d795081984049fa4657af377162b1de7a45c31","binding":"tracked_worktree_at_capture"},
  {"id":"S11","path":"docs/decisions/ADR-009-score-standardisation-fit-role.md","sha256":"89a9756d21f02d519a784ca32b9d542ed2f8c9e923cc2f942487f4970108a241","binding":"tracked_worktree_at_capture"},
  {"id":"S12","path":"docs/audits/gate0_reconciliation_2026_11_07_v1/decision_request.md","sha256":"becc584edf2138b2744de12ec6c9a65f6c3b0a8220226220d94b66e98116c62a","binding":"tracked_worktree_at_capture"},
  {"id":"S13","path":"docs/audits/gate0_reconciliation_2026_11_07_v1/d3_repair_approval_2026_11_08.json","sha256":"f9377f70905182fe3bf69e3549987487a687f492e32b577111c14dcd12ad6469","binding":"tracked_worktree_at_capture"},
  {"id":"S14","path":"docs/audits/gate0_ai_review_2026_11_09_v1/recommendation_record.json","sha256":"27b29780f0b6a4a8e2c966e95ae9ab7ab495c0d37153c9e4a7acf24972712418","binding":"pre_existing_untracked_worktree_file"},
  {"id":"S15","path":"docs/audits/project_status_2026_11_07_v1/audit.md","sha256":"b80a384ff9a06ceb0326850d754c94fb6286caca01e4b679f8fae54c72da5a2c","binding":"tracked_worktree_at_capture"},
  {"id":"S16","path":"docs/project_specification.md","sha256":"08af7a7e47177fb7c6169ac804c3eae3e38b54229b7a3ebccf7b89ee2a520425","binding":"tracked_worktree_at_capture"}
]
```
