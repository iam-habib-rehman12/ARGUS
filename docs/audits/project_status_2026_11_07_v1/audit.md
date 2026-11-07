# Argus whole-project status audit

Audit ID: `project-status-2026-11-07-v1`  
Date: 2026-11-07  
Audited HEAD: `4df53fd6a388afa23ec5c34ee703093fbdeffe26`  
Type: read-only project-status, validity and implementation audit, with allowlisted synthetic development checks. This is not an experiment or a committed-builder replay.

## 1. Executive verdict

**Argus has an implemented offline acoustic-anomaly research pipeline and recorded source-development results. It is not yet a demonstrated noise-robust, domain-generalised, deployed edge-monitoring system.**

The strongest completed work is data/frontend infrastructure, classical and compact-CNN development baselines, saved B5 window exports, evaluation machinery, and several focused integrity repairs. The missing evidence is causal noise benefit under matched references, an integrated/evaluated Model P, genuine pretrained transfer, authorised unseen-domain/final evaluation, real exported-INT8 runtime parity, physical edge measurements, and an operational capture/backend/dashboard system.

No completion percentage is assigned. Code, tests, recorded execution, reproduction, final evaluation and hardware measurements are different maturity states.

## 2. Snapshot and evidence rules

The checkout was dirty before this audit. These existing changes were preserved, not committed or overwritten:

- `docs/audits/forensic_audit_2026_10_27_v1/day40_correction_note.md`
- `scripts/verify_b5_window_export.py`
- `tests/models/test_b5_window_export.py`

The current B5 receipt-safety changes therefore cannot be attributed to committed HEAD. The Day 40 preventive provenance guard is committed at HEAD. Audit outputs are new files in this directory and do not establish a clean replay tree.

Evidence labels:

- **DI: directly inspected** source/config/document/metadata or Git-object presence. Inspecting a metric proves what the receipt says, not that the experiment was independently reproduced.
- **PR: project-reported** execution, metric, approval, reproduction or hardware history recorded in artifacts.
- **RV: independently checked in this audit** the explicitly scoped synthetic tests/counterexamples and analytical architecture count below. No neural experiment was reproduced.
- **I/U: interpretation/unresolved** maturity assessment, prioritisation or evidence not established.

Protected recording roles remained outside this audit: `normal_validation_source`, `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`. No audio, materialized feature/log-mel cache, checkpoint, split/manifest CSV rows, recording/window score CSV rows or final-evaluation outputs were opened. Historical aggregate source-development reports were inspected without fitting or recalibration. Historical false-access flags are recorded assertions, not access-monitor evidence.

## 3. What has been done

| Workstream | Defensible accomplished state | Evidence and qualification |
|---|---|---|
| Data provenance and role controls | DI: permission, recording-identity and derivative-lineage validators implemented. PR: dataset/split audits accepted. | `src/argus/data/leakage.py:52-105,445-522,537-659`; `data/splits/mimii_due_pump_primary_v1.leakage.json`, aggregate `recording_checks`. Physical-machine/session independence remains incompletely known. |
| Waveform/DSP/log-mel frontend | DI: PCM16/mono/16-kHz policy, verified raw-byte decoding, two-second non-overlapping windows and frozen mel conventions implemented. PR: real-audio smoke/rebuild evidence. | `src/argus/audio/waveform.py:177-239,415-437`; `src/argus/features/logmel.py:140-180,279-382`; `docs/decision_log.md:39-42`. Not rerun here. |
| Development caches | DI: pinned source hashes and parent-role checks exist. PR: Day 21 cache built and rerun. | `src/argus/features/logmel_cache.py:323-349,413-486`; `results/checkpoints/day21_logmel_cache_v1/report.json`. Its reported 14,700 tensors are cache inventory, not evidence of research effectiveness. Cache contents were not read. |
| Handcrafted classical baselines and dense AE | DI: statistical-sanity, Mahalanobis, RBF OCSVM and dense-AE modules/config/test definitions exist; B1/B3 window integration inspected. PR: source-development baseline evaluations. | `src/argus/models/{statistical_sanity,mahalanobis,ocsvm,autoencoder}.py`; `src/argus/models/pretrained_b4_development.py:528-556`; corrected comparison CSV cited below. Individual cores were not exhaustively line-audited. Use method IDs: B1/B2 names disagree across documents. |
| Clean B5 compact CNN | DI: normal-only section-identity training, embedding/covariance scoring and fixed architecture. PR: Day 23 source-development execution and replay. | `src/argus/models/compact_cnn.py:135-228,621-810`; `configs/models/compact_cnn_v1.toml`; `docs/day23_review.md:71,89-92`. Pretext section accuracy is not anomaly-detection accuracy. |
| B4 controls | DI: reduced random-frozen YAMNet/PANNs topology controls and method-aware table repair. PR: source-development metrics. | `src/argus/models/pretrained_embeddings.py:144-176,235-292`; `pretrained_b4_development.py:253-352`. This is not AudioSet pretrained transfer. |
| Paired B5/DEMAND study | DI: three-seed augmentation/evaluation implementation and hash references. PR: real source-development execution and noise-tier results. | `src/argus/models/due_demand_b5.py:790-955`; `results/checkpoints/day37_due_demand_b5_v1/report.json`. Treatment and control change reference covariance as well as training augmentation. |
| B5 window export and aggregation study | DI: K=5 exporter/verifier and scoring-grid code. PR: separate export/ablation receipts and retention of `mean:none`. RV: export-helper/receipt-safety tests in this audit. | `scripts/verify_b5_window_export.py:96-205,226-231`; `results/experiments/b5_scoring_ablation_v1/{provenance,decision}.json`. Saved-score receipt parity was measured earlier in this session, not rerun in this audit. |
| Evaluation and governance | DI: ROC/pAUC, conservative calibration-normal thresholds, temporal reducers and paired bootstrap. Approved Option A recorded in ADR-009; train-normal-only standardizer fitting enforced. | `src/argus/evaluation/{metrics,temporal_aggregation,confidence_intervals,score_standardization}.py`; `docs/decisions/ADR-009-score-standardisation-fit-role.md:24-36,77-83`. Approval-text inspection does not authenticate external signatures. |
| Preventive source provenance | DI/RV: Day 40 early clean-tree/commit/builder-byte guard and code-only failure tests. | `pretrained_b4_development.py:940-980,1393-1399`; selected `Day40CommittedBuilderTest`. Historical Day 40 reproduction is still open. |
| Model P building blocks | DI: section-balanced sampler and center-compactness loss, with test definitions. | `src/argus/models/domain_generalization.py:55-294`; `tests/models/test_domain_generalization.py`. No integrated four-arm driver/config/receipt was found in the bounded inventory. |
| Edge preparation | DI: profiling, BN folding, quantization simulation and export utilities, with synthetic test definitions. | `src/argus/edge/{profiling,quantization_parity}.py`; `tests/models/{test_edge_profiling,test_quantization_parity}.py`. No deployed integer-runtime or physical-device evidence follows from this. |

Detailed, non-collapsing stages are recorded in `maturity_matrix.csv`.

## 4. What the recorded results actually support

### 4.1 Frozen source-development comparison

**PR, not newly recalculated:** `results/baselines/day40_pretrained_b4_and_window_ablation_v1/frozen_baseline_comparison.csv:2-13`. Each row has its own frozen experiment origin. These are reused selection-development data, not final or independent population estimates.

| Method | Selection ROC-AUC | Selection standardized pAUC@0.1 |
|---|---:|---:|
| Shrinkage Mahalanobis | 0.6306 | 0.5482 |
| RBF OCSVM | 0.5947 | 0.5819 |
| Dense autoencoder | 0.6186 | 0.5102 |
| Random-frozen YAMNet topology | 0.4486 | 0.5029 |
| Random-frozen PANNs topology | 0.5600 | 0.5424 |
| Frozen Day 23 compact CNN | 0.6292 | 0.5863 |

The corrected B4 rows are distinct. That repair does not establish pretrained superiority, statistical ranking superiority or historical model reproduction.

### 4.2 Paired B5 augmentation

**PR:** `results/checkpoints/day37_due_demand_b5_v1/report.json`, `seed_summaries[].control/treatment.clean_selection_*`.

| Seed | Control clean AUC | Treatment clean AUC | Control clean pAUC | Treatment clean pAUC |
|---|---:|---:|---:|---:|
| 22082026 | 0.6292 | 0.6589 | 0.5863 | 0.5453 |
| 22082027 | 0.6347 | 0.6353 | 0.5804 | 0.5716 |
| 22082028 | 0.6558 | 0.6486 | 0.5819 | 0.5731 |
| Recorded-summary mean | 0.6399 | 0.6476 | 0.5828 | 0.5634 |

Clean AUC improves slightly in the mean, but pAUC decreases in every treatment seed. The corrected noise summary contains mixed tier effects, not universal improvement. More importantly, clean control references versus augmented treatment references confound the causal augmentation comparison (`due_demand_b5.py:859-868,928-940`; `docs/day37_review.md:15-16`). This supports descriptive development results, not isolated representation benefit or established domain generalisation.

### 4.3 Scoring retention

**PR:** `results/experiments/b5_scoring_ablation_v1/decision.json` records `selected_rule=mean:none` and no passing replacement. Displayed paired intervals cross zero. Retention means no demonstrated replacement under the recorded analysis; it does not prove optimality. Reported selection FPR means are 0.1278 for the augmented baseline and 0.0944 for the unaugmented baseline (`experiment_report.md:27,52`), so retention is not all-arm FPR certification.

The Section 02 report shows selection AUC 0.6546 and calibration AUC 0.4050 for mean/none, but that table averages arms. The verifier preserves role/arm/seed identity; the ablation summary drops arm and fit-role identity (`run_b5_scoring_ablation.py:604-613`). Do not pool the roles or claim an identified mechanical/acoustic cause.

## 5. Defect-remediation status

These are audit assessments, not edits or official closure decisions in the historical defect register.

| Defect | Current assessment |
|---|---|
| DEF-001 | Method-aware join and table repair implemented; corrected frozen aggregate rows inspected. Historical model replay not performed. |
| DEF-002 | Random-frozen disclosure implemented; genuine pretrained comparison remains unperformed. All-surface historical relabelling needs preservation-compatible acceptance. |
| DEF-003 | Preventive Day 40 provenance guard committed/tested. Historical producing-code/replay defect remains OPEN. |
| DEF-004 | Asymmetric clean/augmented reference-covariance confound remains OPEN. |
| DEF-005 | Scoped noise-sign/reporting amendment exists. This does not close noise-robustness validity. |
| DEF-006 | Contradictory standardizer fit-role definitions resolved; current fitter rejects forbidden roles. |
| DEF-007 | Approved ADR-009 Option A record supersedes Proposed/ADR-001 misattribution. Not whole-Gate-0 or final-test authorization. |
| DEF-008 | Frozen configured B5 analytically reconciles to 45,131 parameters; Day 40's literal 34,019 is unsupported reporting metadata. The 38,395 roadmap figure remains unbound to an inspected architecture. |
| DEF-009 | PANNs markdown/generator 367,168 conflicts with recorded 1,238,432. Reporting reconciliation remains open. |
| DEF-010 | Historical test counts refer to different snapshots/scopes. Current complete-suite status remains unmeasured. |
| DEF-011 | Artifact tracking complaint is stale; recorded producing identity/replay still unresolved. Receipt-safety code/tests are present but uncommitted. |
| DEF-012 | Separate-role B5 verifier mitigates pooling; legacy pooled diagnostics and arm-collapsed summaries remain. |
| DEF-013 | Small reused selection data and conditional candidate-ranking/multiplicity remain limitations. |
| DEF-014 | Real-audio actual-runtime FP32/exported-INT8 parity not evidenced. |
| DEF-015 | Physical edge system, capture/runtime, API/service/dashboard and deployment acceptance not evidenced. |
| DEF-016 | Selected raw-byte decoder checks exist, so a blanket path-only claim is too broad. Unknown physical/session lineage and complete content binding remain unresolved. |

Evidence details and new findings are in `findings.csv`. Current source still contains stale reporting literals and blocker/ADR text (`pretrained_b4_development.py:1180-1189,1490-1493`). Do not silently rewrite frozen historical receipts to make them look reproduced.

## 6. New or sharpened findings

### AUD-001: B5 decision does not enforce its own criterion

**DI/RV, implementation defect:** `scripts/run_b5_scoring_ablation.py:482-512` groups candidates without arm identity, counts observations rather than distinct seeds, uses only shortlisted evidence, and computes but does not require a positive mean delta.

Synthetic execution of only this parsed decision branch reproduced both:

1. Two positive observations from one seed in two arms produce a replacement despite not having three distinct seeds.
2. Three same-arm seeds with deltas +0.1, +0.1 and -0.8 produce a replacement despite mean delta -0.2.

These values are deliberate toy witnesses, not experiment metrics. The recorded empty passing set and zero-crossing intervals do not demonstrate that the historical selected rule should change.

### AUD-002: Verifier parity fails open on NaN

**DI/RV:** `scripts/verify_b5_window_export.py:63-93` lacks finite checks. One NaN window value among correctly keyed synthetic training rows was accepted with maximum discrepancy reported as 0.0. Recording-table role/label/section metadata is also not reconciled with window metadata (`107-157`). Upstream finite reducers and pinned historical inputs are counterevidence against concluding archived scores are corrupt. No archive corruption was demonstrated.

### AUD-003: INT8 evidence is simulation, not a deployed integer model

**DI:** `quantization_parity.py:204-252` rounds/dequantizes weights and activations into FP32 operations; serialization at329-343 traces folded FP32. Estimated INT8 byte counts are not measured exported-artifact compression or integer-kernel support. Profiling's ONNX-success field can remain true when the export engine is TorchScript (`profiling.py:220-244`; Day 40 `edge_profile` metadata). Actual-runtime real-audio parity remains needed.

### AUD-004: Producing identity is captured too late in other builders

**DI:** paired B5 writes artifacts before its Git helper, which only records HEAD/policy and permits unknown identity (`due_demand_b5.py:777-787,1282-1295`). Day 23/OCSVM/cache producers also check identity after computation/publication. The B4 early guard is a useful bounded prevention, not full transitive source/config/environment closure or a workspace lock.

### AUD-005: Preloaded waveform API trusts supplied content/digests

**DI, bounded trust-boundary gap:** `due_demand_augmentation.py:471-508` can accept a supplied array and supplied digest without recomputing/comparing it to the declared parent. **Counterevidence directly inspected:** the primary B5 predecode path uses verified decoding and computes array digests (`due_demand_b5.py:567-588`), then passes that context to the dataset. No historical substitution or protected-data ingress was demonstrated. Direct callers and mutation assumptions remain to be tested.

### AUD-006: Generic derivative guard does not universally bind sample bounds

**DI:** `leakage.py:601-659` validates bounds only for `artifact_kind=window`, and does not check end against parent sample count. Concrete cache builders calculate/store bounds separately (`logmel_cache.py:673-761`). Generic enforcement is weaker than a universal invariant; malformed archived cache content was not demonstrated.

### AUD-007: Governance gate authority and authorization history are unresolved

**DI/U:** PSD gates and reviewed Gate0-7 have different meanings. PSD Gate2 expects source/target evaluation before advanced DG, while development rules seal target roles. No signed crosswalk/waiver was established. Older noise-admission metadata withholds admission; later Day 37 documentation declares authorized use. A superseding authorization may exist outside inspected evidence; unauthorized use is not proven. Relevant references: `project_specification.md:969-981`, reviewed `gate_definitions.md:7-46`, ADR-009:33-36, `demand_noise_admission_review_v1.json` aggregate acceptance/gates, `day37_review.md:13-17`.

### AUD-008: Undefined-metric handling is inconsistent

**DI, static:** `temporal_aggregation.py:456-461` replaces undefined values with zero, contrary to `evaluation_protocol.md:72-73`; B5 summary code applies `float()` to F1 that the core metric may validly return as None (`run_b5_scoring_ablation.py:375,378`). No synthetic witness was run for this branch, and existing numeric report rows do not demonstrate it occurred historically.

## 7. What is not done or must not be claimed

- Genuine pretrained AudioSet transfer-learning comparison.
- Integrated Model P four-arm, three-seed experiment and governed decision.
- Matched-reference noise comparison establishing isolated augmentation effect.
- Demonstrated unseen-target/final performance; protected roles remain sealed until separately authorized.
- Actual exported-INT8 integer-runtime parity on permitted real audio.
- Physical ARM latency, RSS, thermal, dropped-window and soak measurements.
- Continuous capture/scoring/event runtime, FastAPI/SQLite backend, live dashboard and reproducible deployment package.
- Independent non-author reproduction or complete current-suite/release acceptance.
- Exact mechanical diagnosis, RUL, guaranteed prevention or certification.

Bounded inventory found no qualifying API/service/dashboard/runtime/deployment files in the conventional source paths. Presentation assets are seminar material, not monitoring-product evidence. Absence claims do not cover every arbitrarily named file.

## 8. Exactly one immediate next action

**Obtain one recorded baseline-integrity/Gate0 reconciliation decision from the authorized supervisor/team.** Do not start another experiment merely because safeguards were committed or `mean:none` was retained.

The scoring below is prioritisation **I**, not measured research performance. Each criterion is 1-5, higher is better.

| Candidate | Validity benefit | Dependency leverage | Governance readiness | Total |
|---|---:|---:|---:|---:|
| Gate0 reconciliation and permission decision | 5 | 5 | 5 | 15 |
| Synthetic decision/verifier contract repair | 5 | 3 | 5 | 13 |
| Matched clean-reference noise execution | 5 | 4 | 1 | 10 |
| Model P experiment | 4 | 5 | 1 | 10 |
| Edge/product execution | 2 | 2 | 1 | 5 |

### Bounded decision package

The decision must:

1. Name the authoritative gate system/crosswalk while preserving all protected-role restrictions.
2. Distinguish committed prevention, dirty receipt safety, historical descriptive evidence and unresolved reproduction. A commit substitution is not a replay.
3. Define preservation-compatible acceptance for historical mislabels/counts and incomplete producing-code receipts; disposition the new synthetic contract failures without changing the retained rule or archived results.
4. State whether a new, preregistered, hash-pinned matched-reference B5 protocol may be prepared, using a new receipt directory and `mean:none`; calibration remains threshold-only, never a new standardizer-fit diagnostic.
5. Define fixed selection-query/multiplicity limits and the next authorized stop/go condition before any data execution.

**Stop:** no neural run, historical calibration-fit replay, Model P variant, checkpoint download, hardware purchase, API/dashboard build or protected access follows automatically from this audit. **Go:** only the explicitly recorded, bounded follow-up authorized by that decision. If authorization is withheld, retain the verified pipeline/descriptive results and unresolved limitations; do not manufacture a successful replay.

## 9. Deferred dependency order, not a schedule

After the recorded integrity decision: approved synthetic contract/reporting repairs and explicit commit authorization; new permitted-data matched-reference evidence protocol; governed Model P/architecture decision if still needed; actual-runtime real-audio quantization parity; physical edge benchmark; operational runtime/backend/dashboard; pre-final authorization; single-shot final evaluation; thesis evidence freeze. This is a dependency queue, not permission or a time estimate.

## 10. Checks performed in this audit

- **RV:** 21 allowlisted tests passed, one historical-receipt test deselected. B5 export/verifier tests use synthetic arrays/mocked loaders; Day 40 provenance tests block input/model/writer calls. This is dirty-tree scoped development validation, not full-suite/Gate0/model-replay certification.
- **RV:** synthetic branch witnesses reproduced AUD-001/AUD-002. Only the decision AST branch and train-row validator were executed; the experiment runner was not called.
- **RV analytical, not model construction:** inspected layer/config arithmetic gives 45,131 parameters: stem/separable blocks 28,232; embedding layer 16,512; classifier 387. BatchNorm buffers/external covariance are excluded. `configs/models/compact_cnn_v1.toml:20-38`; `compact_cnn.py:135-217`.
- **DI:** Git object checks confirmed Day 40 builder/CLI absent at `a473eca897e53be84dc661b137e04c949a3e9673` and present at later `bb6e8d72ba4b6b4c3a13afa858e1e35601bf358c`. B5 verifier/ablation scripts absent at `9f961d2d0808b9dae9c88fb45d374bf2b8f8bbf7`, present at `670409a3ac6546722e53a60ab45844e777bf05be`. Later presence is not producing-run proof.
- **DI:** no versioned GitHub Actions workflow found; external CI remains uninspected. Forbidden-asset tracking check found only `data/raw/.gitkeep`, not tracked raw samples, model binaries or environment files in the checked patterns.
- **DI:** initial whitespace check passed. Repository policy/final report validation results are recorded in `audit_receipt.json` after document generation.
- **Earlier in this session, not this audit's run:** 90 broader scoped tests passed, 13 B5 archives retained bytes, and a derived verification JSON was regenerated from saved scores. Those do not add up to a new complete-suite count or neural-model reproduction.

Exact allowlist command:

```text
.venv/Scripts/python.exe -I -B -m pytest -c pyproject.toml --noconftest -p no:cacheprovider -o addopts= -o pythonpath=src tests/models/test_b5_window_export.py tests/models/test_pretrained_b4_development.py::Day40CommittedBuilderTest -k "not test_original_day40_receipt_is_not_reanchored" --basetemp <new-session-scratch-directory> -q
```

External pytest plugins were disabled; TEMP/TMP/TMPDIR were redirected to session scratch. Installed environment inspected: CPython3.12.10, NumPy2.3.5, scikit-learn1.9.0, PyTorch2.7.1+cpu, pytest8.4.2, setuptools78.1.0 on Windows11. Version pins are not wheel/interpreter hash closure. Current locks omit some test/build-environment identities.

## 11. Limitations

This is a whole-project status audit across six domains, not an exhaustive line-by-line review or raw-data/hardware forensic examination. Source/test/receipt inspection was bounded; missing means not found in named inventories, not universal absence. No raw audio, actual caches/checkpoints, split/manifest rows, protected outputs, full-suite, training, fitting, model replay, hardware profiling or service was executed. Historical authorization authenticity, session/physical-machine independence, complete parent/source/environment closure and all hidden call paths remain unresolved. Findings distinguish reproduced synthetic defects from static observations and reported historical outcomes.

## 12. Reusable audit master prompt

```text
Audit Argus read-only at a recorded HEAD and dirty-path snapshot.
Goal: separate implemented work, tests, reported permitted-data execution,
frozen reproduction, authorized final evaluation and physical deployment.

Non-negotiable boundaries:
- Never read protected roles, raw audio, materialized caches/checkpoints,
  split/manifest rows, recording/window-score rows or final-test outputs.
- Read source/config/decision/review/aggregate metadata only.
- No edits, experiments, fitting, downloads, commits, servers or nested agents.
- Stop before execution; the coordinator may separately allowlist synthetic checks.

Phase1: bounded inventory of one assigned domain; record locations searched.
Phase2: read producers, validators and actual configs, not only status documents.
Phase3: cross-check claims against receipts, source and superseding amendments.
Phase4: adversarial self-review; actively seek counterevidence and variant bindings.
Phase5: return component/stage/evidence/blocker rows and one bounded next action.

Seeded hypotheses to reverify, never assume:
- Parent/source-normal hashes and bounds guard all derivative paths.
- Preloaded data cannot masquerade as a verified parent.
- Noise roles/authorization are parent-safe and effective at every entry point.
- Random-frozen topology is not pretrained transfer.
- Reference covariance is matched across causal augmentation arms.
- Decision evidence preserves arm, distinct seeds, full mean and all-seed FPR.
- Git identity is captured before inputs/writes and pins relevant producing files.
- Simulated quantization is not deployed INT8; estimates are not ARM measurements.
- Historical amendments and gate systems have explicit authority/crosswalk.

Taxonomy: D1 provenance, D2 roles/leakage, D3 statistics/multiplicity,
D4 reproducibility, D5 scientific/measurement validity, D6 reporting,
D7 enforcement/integration, D8 authorization/maturity.

Evidence contract:
Cite exact paths/functions/line ranges/JSON fields. Label direct, reported,
reproduced-synthetic, interpretation or unresolved. Do not infer execution
from filenames, non-access from booleans, independence from SHA uniqueness,
or completion from test/file counts. Every defect needs counterevidence and
an explicit statement of what historical corruption/outcome is NOT proven.
Stop before implementation or data execution.
```
