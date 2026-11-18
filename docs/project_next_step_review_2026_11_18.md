# Argus project and roadmap review — 18 November 2026

**Recommendation: make the already adopted fresh B5 clean-versus-noise comparison scientifically executable.** Complete one bounded readiness milestone that ends in a concrete go/no-go decision for that experiment. The approved selection-metadata read is its first enabling task; its output must lead to a decision about evidence and claim scope.

This is the highest-value next step because it addresses an unresolved research question using the training, augmentation, reference fitting and evaluation machinery already implemented. It establishes a trustworthy control before adding Model P, and provides a candidate-selection basis for later compression and deployment.

## Review basis

Reviewed the project specification, both five-month roadmaps, current issue/status records, relevant historical audits, November research decisions, November 18 export result, and package/configuration/script/test inventories. Three additional AI source reviews covered roadmap dependencies, implementation coverage and evaluation validity. This is a technical assessment, not independent scientific reproduction.

The observed checkout is `main` at `b8e32c7`, with substantial modified and untracked research work. No data file, real sidecar, actual producer/execution receipt, waveform, feature cache, checkpoint or score table was opened for this review. No tests or experiments were run. Existing verification counts are evidence from their recorded scope, not a new whole-project test result.

The prospective authority is [PSD v2.1](D:/FYP/Argus/docs/project_specification.md:3), with a March 2027 core research/MVP freeze and April–May deployment, thesis and defence. The October and November roadmaps are planning snapshots. Later attributable decisions supersede their incompatible recipes or completion assumptions.

## What the project has actually achieved

| Area | Supported present state | Remaining material gap |
| --- | --- | --- |
| Data and leakage controls | Governed acquisition, manifests, split rules, waveform verification, derivative lineage and deterministic feature/cache builders exist. Current development guards are stronger than historical permission declarations. | Physical recording/session/machine dependence is incompletely established; allowed inputs for the new experiment still need complete admission. |
| Classical, autoencoder and clean B5 baselines | Implemented research cores and historically recorded source-development evaluations; frozen scoring is `mean:none`. | Historical producing-code/reproduction limitations remain. Source development does not demonstrate unseen-domain transfer. |
| B4 | Frozen topology controls and reporting/provenance repairs exist. | Current random-frozen controls are not evidence of genuine pretrained AudioSet transfer. A legitimate pretrained comparison is still a baseline gap. |
| Fresh matched-reference B5 comparison | Generated tests cover paired training, full-parent augmentation, clean references, fixed calibration and the complete section/condition grid. | The fresh real-data driver, input/noise admission, exact inference procedure and execution closure remain unfinished. |
| Model P | Section-balanced sampling and compactness components are implemented and tested. | A governed integrated component ablation and measured result are missing; the baseline/source-target gate disposition remains relevant. |
| Compression and edge | BatchNorm folding, simulated quantization and analytical profiling exist. | Actual exported integer-runtime parity and physical-device preprocessing/inference/RAM/soak measurements are missing. |
| Monitoring product | Intended architecture and requirements are documented. | No operational capture/inference/event runtime, FastAPI/SQLite service or live dashboard was found in the conventional source inventory. |
| Reproducibility | Extensive source/environment bindings and focused generated checks exist. The latest export verification passed 268 tests. | That focused result does not establish current complete-suite acceptance or a clean committed replay of the research additions. |

Supporting sources: [November status audit](D:/FYP/Argus/docs/audits/project_status_2026_11_07_v1/audit.md:35), [development access policy](D:/FYP/Argus/docs/development_access_policy_v2.md:11), [generated noisy-selection implementation](D:/FYP/Argus/docs/matched_reference_noisy_selection.md:14), and [export result](D:/FYP/Argus/docs/b5_selection_sidecar_export_result.md:52).

Two important implementation details constrain claims. The quantization helper copies dequantized values into floating-point modules, and its trace uses the folded FP32 model ([weights](D:/FYP/Argus/src/argus/edge/quantization_parity.py:237), [trace](D:/FYP/Argus/src/argus/edge/quantization_parity.py:336)). These are useful simulation checks, but do not establish deployed integer execution. B4 explicitly permits a deterministic initialization path when no checkpoint is supplied ([encoder builder](D:/FYP/Argus/src/argus/models/pretrained_embeddings.py:242)); a model name or source URL alone cannot establish pretrained transfer.

## Why the roadmap needs a dependency update

The [October roadmap](D:/FYP/Argus/docs/roadmap_2026_10_to_2027_03/roadmap.md:16) still describes window exports and the B4 runner as missing. The [November 6 roadmap](D:/FYP/Argus/docs/audits/agent_audit_2026-11-06_v1/five_month_roadmap.md:17) includes older repair/ADR assumptions and proceeds to Model P. Later records establish implemented repairs and adopted scoring, while retaining historical reproduction limitations. Following their calendar position literally would start downstream work before the present research dependencies are closed.

The roadmap documents also use different gate numbering, endpoint rules, bootstrap proposals, deadlines and edge targets. Those values cannot all be treated as current acceptance criteria. Use the PSD and explicitly superseding decisions, identify each gate by its framework, and distinguish planning targets from frozen experiment rules.

The issue tracker marks the historical noise comparison `done`. That records a completed historical task; it does not resolve the fresh matched-reference comparison or prove that the earlier result isolates augmentation benefit. The current B5 documentation correctly keeps that new experiment disabled.

The most useful near-term roadmap correction is therefore:

1. Close the fresh B5 comparison's research readiness and perform its separately authorized controlled run.
2. Close remaining baseline and source/target gate requirements; then evaluate a small, explicit Model P component ablation.
3. Freeze the supported candidate and scoring policy; verify actual exported-runtime parity.
4. Measure the physical edge runtime, then complete the monitoring service and dashboard.
5. Perform the properly authorized locked final evaluation and thesis evidence freeze.

This is a recommended dependency order, not a new authorization or a replacement of the PSD's protected-data rules. Public provenance investigation, source review and preparation for later engineering work can proceed alongside the critical path without adding experimental factors.

## Preserve the choices already made

The [November 11 decision record](D:/FYP/Argus/docs/audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json:2) already adopts:

- Two B5 arms: clean training and the existing noise-augmented recipe.
- Three fixed paired seeds, 12 epochs, augmentation probability 0.5, and training SNRs −6/0/6/12 dB.
- Five evaluation conditions: clean, +12, +6, 0 and −6 dB.
- Each encoder's own references fitted on the same clean training windows; `mean:none` scoring and clean normal-only threshold calibration.
- Co-primary ROC-AUC and standardized pAUC, equal fixed cell weighting, positive noisy lower bounds, and separate clean section/endpoint guards.
- FPR as a reported secondary measure, with no additional comparison pass/fail guard.
- Uncertainty limited to the fixed trained models and realized mixtures.

The exact statistical method remains unadopted. In particular, the [20,000-replicate/eight-bound proposal](D:/FYP/Argus/docs/b5_uncertainty_admission_contract.md:40) is a proposal, not an execution default. The older prose table that lists FPR and uncertainty target as unresolved is superseded on those items by the decision record. Reopening them would create unnecessary work.

## The next work package and its stopping condition

**Deliverable: one reviewed B5 experiment-readiness decision, supported by the actual structural report and an exact execution plan.**

1. **Finish the approved metadata stage.** Bind the completed sidecar's exact path, known digest and producer provenance to the existing one-attempt read grant. Verify the admission guard with generated tests, then read once and deliver the returned immutable report. There is already approval for this limited read; another producer-location question or duplicate approval is unnecessary. The administrative export attempt is spent and cannot be reused.

2. **Resolve what can be inferred.** Record all six section/class support cells, unknowns and declared contradictions. Assess available authoritative provenance for recording/session/machine relationships. Do not create independent units from unique file IDs. The exporter deliberately sets every recording/session/machine/unit identity to null ([source](D:/FYP/Argus/src/argus/governance/selection_sidecar_export.py:100)); the read can validate support and report unknowns, but cannot discover those identities or validate the proposed bootstrap by itself.

3. **Make a bounded research disposition.** If evidence supports the required independent units, settle the method, claim family, sparse-cell handling and validation plan before outcome access. If evidence remains insufficient, prepare an explicit proposal for a descriptive fixed-development comparison and its limitations. That would require an attributable amendment of the adopted inferential success rule; until then, its confidence-bound criteria remain unevaluated. Avoid an open-ended cycle of metadata utilities that cannot supply the missing scientific evidence.

4. **Close the actual input and noise scope.** Specify permitted training, calibration and selection inputs, parent hashes/sample bounds, noise-pool isolation, mixture pairing, and the effective noise-access stage. The selection-only export supplies no training/calibration admission and does not authorize another shared-table read or noise access. Generated sharing of views across seeds must not become a real-run policy accidentally.

5. **Prepare one reproducible execution checkpoint.** Review the relevant uncommitted source/configuration changes, run the appropriate current regressions, bind the environment and immutable destination, and establish a clean producing checkpoint under the applicable commit/execution scope. Record exact attempted-run/scoring/inspection/failure accounting and the remaining gate dispositions. Preserve historical records and unrelated edits.

The milestone is complete when the decision explicitly says either **ready for the separately authorized fresh comparison** or **not ready, with the exact unsupported claim or missing binding and its concrete disposition**. A successful sidecar parse alone is insufficient. The next empirical deliverable, once ready, is the complete two-arm, three-seed, five-condition comparison with every section and both endpoints retained.

## Why this takes priority

| Candidate next step | Value now | Decision |
| --- | --- | --- |
| B5 readiness decision followed by the controlled comparison | Uses the existing implementation to address the documented augmentation/reference confound and establish a defensible experimental control. | **Primary next milestone.** |
| Clean source checkpoint alone | Necessary for reproducibility and useful alongside readiness work, but cannot supply missing dependence or noise-admission evidence. | Supporting work. |
| Genuine pretrained B4 | Closes a real baseline gap; it does not resolve the current B5 comparison's confound or admission. | Subsequent baseline task. |
| Model P now | Adds factors, runs and selection decisions before the existing control experiment is ready. | Follow the prerequisite closure. |
| Physical edge/INT8 work | Essential for the final system; strongest after a supported candidate and scoring policy are frozen. | Subsequent engineering milestone. |
| FastAPI/dashboard | Provides a visible prototype while leaving the main empirical question unanswered. The PSD says product work must not delay research. | Later integration task. |

The project does not need a guaranteed positive result. [PSD minimum scientific success](D:/FYP/Argus/docs/project_specification.md:800) is valid, reproducible, honest evidence, including negative findings. The recommended step moves toward that outcome while preserving the protected-data boundaries and existing decisions.
