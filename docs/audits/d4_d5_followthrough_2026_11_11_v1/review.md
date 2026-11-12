# D4/D5 adopted choices and implementation follow-through

The current user adopted a fresh paired run under the existing recipe and the
previous D4 weighting/benefit/clean-harm proposals on 2026-11-11. The
[decision record](decision_record.json) preserves both exact questions and answers,
the source-document bindings and the distinction between adoption and pending work.
The predecessor documents remain historical evidence with unchanged bytes.

## Adopted design

| Item | Current disposition |
|---|---|
| Endpoints | ROC-AUC and McClish-standardised pAUC at maximum FPR 0.10 remain co-primary; both must satisfy the joint criterion. |
| Execution route | Fresh prospective paired comparison; existing three seeds, 12 epochs, augmentation probability 0.5 and training SNRs -6/0/6/12 dB. |
| Noisy estimand | For each endpoint, equally average within-section treatment-minus-control metric differences across fixed seeds, noisy conditions and sections. Preserve every cell. |
| Noisy benefit | Zero margin for each endpoint; each eventual adopted lower uncertainty bound must be strictly above zero. |
| Clean harm | Zero tolerated decrease for each endpoint, guarded separately per section after averaging fixed paired seeds; each eventual adopted lower bound must be at least zero. |
| Reference/scoring policy | Own encoder embeddings of the same clean training windows, separate references, shared clean-training input normalizer and retained `mean:none`. |

These are adopted design choices, not measured performance or institutional
approval. The numerical rules depend on an uncertainty procedure that is still
unset. Zero benefit margins do not define a practical industrial effect size.
Failure of a clean lower bound alone does not demonstrate harm.

## Concrete implementation delivered

The [generated waveform bridge](../../matched_reference_augmentation_bridge.md)
closes the identity-provider-to-augmentation gap without reading dataset material.
It verifies WAV parent bytes and sample counts, validates lineage before features,
mixes full training parents, preserves ordered windows and fits both references on
clean training features after paired training. Synthetic fixtures support software
verification only. Real-data orchestration and noisy selection scoring remain pending.

The user's instruction to start this work supplies the current bounded development
authorization. It is not interpreted as adoption of unasked statistical choices,
unsealing protected roles or permitting an experiment/commit.

## Remaining D4/D5 dependencies

| Required decision/binding | Why it remains unresolved |
|---|---|
| Uncertainty target and dependence | Physical/session grouping and reused-noise-parent dependence are not established. Windows and seeds cannot be counted as independent datasets. |
| Resampling, sparse cases and complete claim family | Exact coverage, replicates/RNG, stratification and undefined-cell handling must follow the adopted target and verified dependence structure. Joint testing does not automatically give simultaneous coverage for separate claims. |
| Operating-point FPR guard | Co-primary ranking metrics and clean guards do not specify an operational false-alarm acceptance rule. |
| Effective noise authority/access stage | The controlling noise-admission record and meaning of `after_full_final_batch_freeze_only`, including permitted metadata preflight, need an explicit disposition. No real evaluation-noise metadata is opened here. |
| Query accounting | Define attempted-run, scoring, inspection, calibration, retry and reanalysis debits before granting a bounded allowance. Historical exposure remains unknown. |
| Gate authority/historical acceptance | Applicable D1/D2 dispositions and producing-code/reproduction limitations are not closed by synthetic tests. |
| Real implementation/execution closure | Permitted-stage input verification, producing commit, configuration/environment identity, new immutable destination and separate execution authority remain required. |

The governing freeze checklist remains the predecessor
[protocol draft, section 9](../d4_protocol_preparation_2026_11_09_v1/protocol_draft.md).
The current amendment supersedes its unresolved route/weighting/margin/clean-guard
fields only; all other constraints remain visible.

Protocol freeze and Gate 0 remain unpassed. Current real-data query allowance is
zero. All four protected roles remain untouched. The next research decision is the
uncertainty target and operating-point guard, accompanied by the noise-access
staging needed to verify dependence before an exact procedure can be frozen.

Codex implemented and reviewed this work. This is disclosed AI self-review; no
independent non-author reproduction or institutional authority is claimed.
