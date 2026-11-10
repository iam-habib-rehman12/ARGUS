# D4 research disposition and AI review

**Option A adopted by the current user. Remaining design choices unresolved; protocol freeze deferred.**

The user explicitly selected ROC-AUC and McClish-standardised pAUC at maximum FPR 0.10 as co-primary and designated the LLM as reviewer on 2026-11-10. The [decision record](disposition_record.json) preserves the exact replies and distinguishes that adoption from the AI recommendations below. Both endpoints must satisfy an eventual joint benefit rule; improvement in one cannot compensate for failure in the other.

The reviewer is Codex, an AI technical reviewer with documentation involvement disclosed. The predecessor AI review disclosed implementation involvement. This is self-review; no institutional authority or independent reproduction is claimed. The review is already exposed to historical development findings, as documented in the [prior worksheet](../d4_primary_claim_review_2026_11_09_v1/decision_worksheet.md).

The D4 identifier here belongs to `gate0-reconciliation-2026-11-07-v1`; the older five-month roadmap uses D4 for a different target-domain decision. This record advances the current documentation decision without advancing a numbered experimental day.

| Item | Review disposition | Adoption state |
|---|---|---|
| Metric roles | Approve Option A: both declared endpoints remain co-primary, with a conjunctive benefit requirement | Adopted by the user |
| Noisy estimand | Retain the worksheet's separate endpoint macro-deltas, with equal weights over paired seeds, noisy conditions and sections; report every cell | Recommendation only |
| Benefit margins | Propose `0.0` for each endpoint, with each adopted lower uncertainty bound strictly above zero | Recommendation only |
| Clean harm | Propose zero tolerated decrease for each endpoint, guarded separately in every declared section after averaging the fixed seeds; each adopted lower bound must be at least zero | Recommendation only |
| Uncertainty and multiplicity | Defer the exact procedure until recording/session and noise-parent dependence, staged access, sparse cases and the complete claim family are resolved | Unresolved |
| Implementation route | Prefer a fresh paired execution under the unchanged carry-forward recipe and matched clean-reference policy | Recommendation only; no implementation or execution grant |

The zero benefit margins ask whether there is any positive average difference on this fixed development stress grid. They do not establish a practically meaningful effect size. The zero clean-harm limits avoid inventing an acceptable loss, while section guards prevent an average from hiding an adverse section. These are explicit, conservative proposals. They may yield an inconclusive result. Failure of an uncertainty bound does not itself demonstrate harm; failure to detect harm does not establish noninferiority. No numerical value is adopted merely because it appears in this review.

For endpoint `m`, the proposed noisy comparison remains:

```text
d[m,s,c,h] = metric_m(treatment[s,c,h]) - metric_m(control[s,c,h])
D_noisy[m] = mean_s(mean_noisy_c(mean_h(d[m,s,c,h])))
D_clean_section[m,h] = mean_s(d[m,s,clean,h])
```

These definitions compare metrics from the same labelled selection parents within each section and condition. They are not an AUC of pooled scores. Every required cell must be present and defined; weights cannot be renormalised after discarding an unfavourable or undefined cell. The complete sparse-case handling rule remains unset. A positive noisy average would support only an average-over-grid claim; section-specific noisy results still need to remain visible.

An exact confidence level, bootstrap count or RNG seed would not resolve unknown dependence. The eventual method must preserve paired parent-recording vectors across both arms and all fixed seeds/conditions, address physical/session and reused-noise-parent dependence, and specify its uncertainty target. Windows and training seeds are not independent datasets. Intersection-union logic for one conjunctive claim does not provide simultaneous confidence coverage for separate endpoint or section claims. Reused selection data remains development evidence under any chosen procedure.

The proposed guards do not guarantee operational FPR. A responsible disposition must state whether an operating-point FPR guard is required and, if so, specify it prospectively. AUD-001's scoring-candidate acceptance rule does not supply the test for this experiment.

The [protocol draft](../d4_protocol_preparation_2026_11_09_v1/protocol_draft.md), sections 5, 8 and 9, still requires effective noise authority, the evaluation-noise access stage, query accounting, permitted-stage lineage/hash closure, a bounded implementation scope, synthetic verification and separate execution permission. Metadata access needed to resolve dependence must first be permitted under that staged-access disposition. Existing enabled legacy configurations must not be run as the prospective protocol.

`mean:none` and all four protected roles remain unchanged. Gate 0 is unpassed, the protocol is unfrozen, current data-query allowance is zero, and historical query count is unknown. The user decision recorded here does not grant institutional approval, data access, execution or commit permission. Earlier decision templates and historical outputs are preserved.

Document validation checks JSON structure, the exact user evidence, adoption/recommendation separation, unchanged safeguards, eight source-document SHA-256 bindings and the two-file preservation scope. This is documentation verification only; no model tests, lineage audit, data query, gate verification or committed replay is reported.

The next decision is to adopt, amend or reject the remaining numerical and design recommendations. The exact uncertainty contract and authority/access prerequisites must then be resolved before separately scoped implementation can begin, as required by the existing protocol's section 9.
