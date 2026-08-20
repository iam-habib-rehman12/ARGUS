# Argus / PumpGuard Edge project specification and milestone control

## Document control

| Field | Value |
|---|---|
| Document ID | `ARGUS-PSD-001` |
| Version | 1.0 |
| Baseline date | 2026-08-20 |
| Project owner and sole implementation owner | Habib |
| Repository/code name | Argus |
| Current public working name | PumpGuard Edge |
| University-registered title | **TBC by owner/supervisor** |
| Scientific authority | `docs/charter/Argus_Project_Charter_v1.0.pdf` |
| Execution amendment | `docs/project_charter.md` |
| Evaluation authority | `docs/evaluation_protocol.md`, once its Day 6 split is frozen |
| Review frequency | At every month end and university presentation gate |
| Official university gate dates and rubrics | **TBC; do not infer them from this plan** |

This is the living schedule, requirements, gate, and status document for the
FYP. It does not replace the frozen charter. If this document conflicts with
the charter on scientific scope or success criteria, the charter controls. A
methodological change must be recorded in `docs/decision_log.md` before it is
used in an experiment.

## 1. Project definition

### 1.1 Problem

The project investigates low-cost acoustic machine monitoring when training
and deployment conditions differ. The primary benchmark is the officially
registered MIMII DUE pump subset. Later datasets or machine types are optional
until the primary pipeline and experiment matrix are valid.

### 1.2 Central research question

Can noise augmentation, normal-only domain-generalised representation
learning, and model compression produce an acoustic anomaly detector that
retains useful source-to-target performance while running reliably on a
low-cost edge device?

### 1.3 Permitted claim

> The observed machine sound is unusual; inspection is recommended.

The project does not claim exact fault diagnosis, remaining useful life,
failure dates, guaranteed prevention, or safety certification.

### 1.4 Required contribution types

| Type | What counts in this FYP | What does not count by itself |
|---|---|---|
| Research | Controlled comparisons of noise augmentation, domain-generalised training, scoring, and compression under a frozen evaluation protocol | A dashboard or one high metric from a tuned test set |
| Engineering | Deterministic audio pipeline, reproducible experiments, ONNX/INT8 deployment, buffering, API integration, and measured edge behaviour | Unmeasured architecture diagrams |
| Software application | A working local monitor, FastAPI backend, and minimal dashboard | A research contribution without controlled evidence |
| Publication-quality evidence | Repeated seeded runs, uncertainty estimates, ablations, transfer tests, traceable configurations, and honest limitations | Cherry-picked seeds or claims from one convenient split |

Negative results are acceptable when the comparison is controlled and the
evidence is reproducible.

## 2. Project requirements

### 2.1 Validity and data requirements

The project shall:

1. retain official source, licence, archive identity, size, checksum, and local
   receipt evidence for every dataset used;
2. retain one immutable manifest identity per supplied file and never guess
   unknown recording lineage;
3. define split units before model training and keep every window from one
   recording in the same split;
4. train normal-only experiments only with recordings permitted by the named
   protocol;
5. fit normalization, feature selection, augmentation choices,
   hyperparameters, and thresholds without final-test data;
6. distinguish strict `source_only_dg` experiments from any target-assisted
   `source_plus_target_fewshot` experiment;
7. report source and target metrics separately, including ROC-AUC and declared
   pAUC, plus thresholded precision, recall, F1, false-positive rate, and a
   confusion matrix;
8. save split version, manifest version, configuration, seed, environment,
   Git commit, model identity, scores, and metrics for every serious run;
9. use multiple fixed seeds and confidence intervals for final main claims
   where practical; and
10. lock the final test set against tuning or repeated decision-making.

### 2.2 Processing and model requirements

The implementation shall provide:

- deterministic waveform loading, channel handling, resampling, validation,
  windowing, log-mel extraction, and optional versioned caching;
- automated duplicate, split-lineage, anomaly-in-training, normalization,
  augmentation, and threshold leakage checks;
- a sanity score and handcrafted-feature One-Class SVM baseline before a main
  neural model;
- at least one additional normality baseline when schedule permits;
- a compact learned model only after the baseline and evaluation gates pass;
- paired clean/noise, source/target, ablation, and compression comparisons;
- score files that can be re-evaluated without retraining; and
- error analysis that includes failure cases, not only aggregate tables.

### 2.3 Edge and product requirements

After the research gates pass, the system shall:

- export a frozen model to a declared portable format, with ONNX as the first
  candidate;
- compare FP32 and INT8 model size, accuracy, latency, and memory using measured
  values;
- calculate an anomaly score on the edge analysis path and preserve model,
  preprocessing, and threshold versions with each event;
- buffer events when the backend is unavailable and synchronize safely later;
- expose the minimum FastAPI interfaces needed by a monitoring dashboard;
- show current condition, score history, threshold, and event history without
  presenting anomaly detection as fault diagnosis; and
- evaluate local normal-condition false alarms using a written recording
  protocol and recording permission.

Raw audio shall remain local by default unless a later documented requirement,
permission, and privacy decision explicitly changes that rule.

### 2.4 Non-functional requirements

| Requirement | Acceptance principle |
|---|---|
| Reproducibility | A clean checkout plus documented local data can reproduce the named result from committed configuration. |
| Traceability | Every headline number maps to scores, configuration, manifest/split versions, seed, and commit. |
| Determinism | Deterministic stages reproduce byte-identical outputs; stochastic stages use recorded seeds. |
| Reliability | Invalid audio, missing configuration, offline backend, and corrupt artifacts fail visibly and safely. |
| Performance | Latency, memory, model size, and throughput are measured on the named device; none are guessed. |
| Scope control | A feature cannot delay a validity, baseline, experiment, or thesis gate. |
| Data governance | Raw datasets, caches, generated outputs, and model binaries remain outside Git unless explicitly approved. |

## 3. Completion definition for March 2027

The FYP is essentially complete only when all mandatory items below have
evidence. A polished demo cannot substitute for a missing research item.

| Area | Mandatory completion evidence |
|---|---|
| Data | Verified source and licence, acquisition receipt, manifest, decoded-audio audit, frozen split, and passing leakage suite |
| Pipeline | Tested deterministic audio/features pipeline and reusable evaluation implementation |
| Baselines | Sanity baseline and OCSVM completed; strongest practical additional baseline documented |
| Research | Frozen compact model comparison, noise/domain experiment matrix, ablations, repeated runs, uncertainty, and error analysis |
| Generalisation | Source/target results and at least one defensible transfer or secondary validation attempt if the primary matrix is stable |
| Edge | Frozen export and quantified FP32/INT8 size, latency, memory, and metric impact on the available target device |
| System | Minimal edge-to-FastAPI-to-dashboard flow, offline event handling, and local normal-condition false-alarm report |
| Thesis/defence | Final tables and figures reproduced, limitations stated, repository audited, artifacts frozen, thesis submitted, and final presentation demonstrated |

## 4. Gate-based progress scale

Progress is reported by gates, not a subjective percentage.

| Gate | Exit evidence | Status on 2026-08-20 |
|---|---|---|
| G0 Governance frozen | Charter, scope, ownership, definition of done, decision log | **Passed** |
| G1 Dataset acquired | Official registry, licence, checksum/size gate, receipt, safe extraction | **Passed** |
| G2 Recording manifest frozen | One deterministic row/file, hashes, lineage boundaries, reconciliation | **Passed** |
| G3 Dataset audited | Every file decoded or visibly failed; format/amplitude/duplicate audit reviewed | **Active: Day 5** |
| G4 Evaluation units frozen | Recording-level split, sealed holdout rule, role matrix, leakage tests, supervisor review | Not started |
| G5 Analysis pipeline trusted | Waveform/features/evaluation modules, visual QA, unit tests | Not started |
| G6 Baseline evidence complete | Sanity score, OCSVM, selected additional baseline, reproducible reports | Not started |
| G7 Main model candidate frozen | Compact model compared fairly with strongest baseline | Not started |
| G8 Research matrix complete | Noise/DG/ablation/transfer results across seeds with uncertainty and errors | Not started |
| G9 Edge candidate accepted | ONNX/INT8 and device benchmarks pass or limitations are documented | Not started |
| G10 Integrated prototype accepted | Edge/API/dashboard path and local normal false-alarm evaluation work | Not started |
| G11 FYP frozen | Final reruns, thesis, defence package, reproducibility archive, no open mandatory defect | Not started |

“Passed” requires committed evidence and acceptance checks. “Active” means the
current gate is authorized. “Not started” is not failure; it prevents work from
being credited before its prerequisites exist.

## 5. Calendar milestones: August 2026 to March 2027

Dates below are internal planning targets. Official presentation and thesis
dates remain TBC. The normal planning load is 8–12 focused FYP hours per week,
reduced during examinations and raised briefly for declared freeze weeks. If
capacity falls, stretch scope is removed before a validity task is delayed.

### August 2026 — foundation and dataset control

**Objective:** Pass G3 and prepare G4 without training a model.

**Deliverables:** governance; verified acquisition; immutable manifest;
decoded-audio audit; duplicate report; proposed recording-level train,
validation, and sealed-test protocol; leakage-test design; updated risk and
decision records.

**Exit criteria:** every manifest row has an audit outcome; all exclusions are
explicit; no split unit is based on random windows; the split proposal is
reviewable; no serious model has been trained.

**Presentation value:** establishes a defensible proposal narrative and proves
that the dataset is governed, rather than merely downloaded.

**Fallback:** if audio audit defects consume the month, freeze the defect report
and delay preprocessing. Do not rush into modelling.

### September 2026 — trusted pipeline, evaluation, and baselines

**Objective:** Pass G4–G6.

**Deliverables:** frozen split and sealed-holdout policy; executable leakage
suite; deterministic waveform/window/log-mel pipeline; representative plots;
evaluation module; sanity baseline; handcrafted features plus One-Class SVM;
PCA/Mahalanobis-style model if time permits; autoencoder only after classical
baselines are reproducible.

**Exit criteria:** a clean run regenerates baseline score files and reports from
configuration; hyperparameters and threshold use validation data only; source
and target ROC-AUC/pAUC are separate; threshold fitting is traceable; failures
and limitations are recorded.

**Presentation value:** supplies the first valid evidence and the minimum safe
initial-presentation package.

**Fallback:** omit the autoencoder and optional baseline. Keep the sanity score,
OCSVM, frozen evaluation, and leakage evidence.

### October 2026 — compact main model and experiment freeze

**Objective:** Pass G7 and preregister G8.

**Deliverables:** compact encoder/scoring candidate; fair baseline comparison;
noise-source register and augmentation configuration; strict-DG versus
target-assisted protocol labels; paired experiment matrix; ablation list;
seed plan; compute/runtime budget; supervisor-reviewed experiment plan.

**Exit criteria:** the model trains on normal permitted data; scores through the
same evaluator as baselines; all model comparisons use compatible splits and
preprocessing unless the intended variable says otherwise; no final-test result
has influenced model choice.

**Presentation value:** turns the project from pipeline construction into a
specific, falsifiable research study.

**Fallback:** freeze the strongest simpler model as the candidate and reduce the
ablation matrix. Do not add an elaborate architecture to rescue weak results.

### November 2026 — noise robustness and domain generalisation

**Objective:** Execute the core of G8.

**Deliverables:** paired clean-versus-noise augmentation runs; domain-balanced
and consistency-loss ablations where justified; source/target score tables;
multiple fixed seeds; confidence intervals; noise-condition curves; error
taxonomy; complete run registry.

**Exit criteria:** H1 and H2 receive evidence-backed pass/fail/inconclusive
decisions; negative runs remain recorded; no seed is removed for looking weak;
every result maps to immutable evidence.

**Presentation value:** provides the principal semester-progress research
results.

**Fallback:** prioritize one well-controlled noise experiment and one domain
ablation over many incomplete combinations.

### December 2026 — transfer validation, ablations, and Semester 7 package

**Objective:** Finish G8 and freeze the Semester 7 progress story.

**Deliverables:** remaining scoring/temporal/model ablations; fixed-hyperparameter
secondary-machine or secondary-dataset attempt only if the pump matrix is
stable; confidence intervals; consolidated baseline-to-main-model table;
failure cases; limitations; Semester 7 slides, evidence appendix, and rehearsal.

**Exit criteria:** the core claims have a reproducible result table; transfer is
reported as attempted, passed, failed, or deferred with reasons; the presentation
does not imply that the dashboard is the research contribution.

**Presentation value:** planned readiness point for the presentation after
Semester 7; its official date is TBC.

**Fallback:** cancel secondary-dataset expansion and present rigorous pump-domain
results, including a negative result if that is what the evidence shows.

### January 2027 — compression and edge acceptance

**Objective:** Pass G9 before buying or optimizing unnecessary hardware.

**Deliverables:** architecture freeze; ONNX export; numerical output check;
INT8 candidate; FP32-versus-INT8 metric and size report; repeatable desktop and
available-edge latency/memory benchmarks; hardware decision record; microphone
capture plan; offline event-buffer design.

**Exit criteria:** export is deterministic and versioned; quantisation impact is
measured against the frozen score/evaluation path; the selected device can meet
the analysis-window deadline or the limitation is explicitly documented.

**Presentation value:** proves deployment feasibility with measurements rather
than a hardware photograph.

**Fallback:** deliver verified ONNX and desktop-class INT8 measurements, then
use borrowed/available edge hardware. Reduce model complexity before adding
infrastructure.

### February 2027 — integrated prototype and local evaluation

**Objective:** Pass G10 and prepare the final defence and thesis draft.

**Deliverables:** edge inference loop; microphone integration; versioned event
schema; offline buffering; minimum FastAPI endpoints; database migration;
minimal dashboard; written local-recording protocol and permission; normal-only
local recordings; false alarms/hour and endurance report; thesis methods and
results draft; final-presentation rehearsal.

**Exit criteria:** the end-to-end path works offline and after reconnection;
events preserve score/threshold/model/preprocessing versions; local results do
not claim fault sensitivity without local fault labels; core thesis chapters
contain traceable figures and tables.

**Presentation value:** supplies the final system demonstration while retaining
the research evidence as the principal result.

**Fallback:** use prerecorded governed audio and a minimal dashboard. Protect
the final experiments and thesis; omit cosmetic UI and cloud deployment.

### March 2027 — final evidence and FYP freeze

**Objective:** Pass G11.

**Deliverables:** clean final reruns; final statistical and error analysis;
thesis-quality figures/tables; model card; environment lock; code, manifest,
split, configuration, and model release tags; reproducibility audit; final
slides/demo backup; thesis and appendices; archived evidence index.

**Exit criteria:** every headline claim is traceable and reproduced; no final
test result caused tuning; limitations and failed hypotheses are stated; no
mandatory defect is open; the thesis and final demonstration agree with the
frozen artifacts.

**Presentation value:** final Semester 8 presentation, viva, and thesis package.
Official dates and ordering are TBC.

**Fallback:** freeze the strongest valid evidence. Do not introduce a new model,
dataset, or feature during the final rerun and writing period.

If the university thesis deadline falls after March, the extra time is for
document correction, formatting, and formally versioned reviewer requests—not
silent result-changing experimentation.

## 6. University presentation and thesis gates

The names P0–P2 are internal planning aliases, not claimed official MUET names.

| Gate | Date | Required readiness package | Evidence that is not yet required | Claim discipline |
|---|---|---|---|---|
| P0 Initial/proposal presentation | **TBC** | Problem and gap; narrow claim; RQ/H1–H5; scope/non-scope; official dataset/licence; manifest/audit evidence; proposed split/evaluation; architecture; risks; calendar | Polished dashboard, Raspberry Pi, or positive model result | Say “planned experiment” unless evidence already exists. |
| P1 presentation after Semester 7 | **TBC**; internal readiness target Dec 2026 | Frozen split/leakage checks; baselines; main candidate; initial or completed noise/DG comparisons; separate source/target metrics; reproducibility evidence; failures and next steps | Final UI polish and full local deployment | Do not call one seed, one metric, or a software demo proof of the hypothesis. |
| P2 final Semester 8 presentation | **TBC**; internal readiness target Feb/Mar 2027 | Final experiment matrix; uncertainty; error analysis; compression/edge measurements; end-to-end demo; local false-alarm results; limitations; thesis-consistent figures | Additional stretch features | Demonstrate anomaly detection, not fault diagnosis. |
| T Thesis/viva submission | **TBC** | Approved format; complete thesis; appendices; frozen code/config/data identities; model card; reproducibility audit; archived evidence | New exploratory experiments after freeze | Every result must be traceable to the final evidence index. |

### Minimum safe P0 slide order

1. Industrial monitoring problem and permitted anomaly claim.
2. Research gap and central question.
3. H1–H5 and what evidence could reject them.
4. Scope, non-goals, and contribution categories.
5. Official dataset provenance and current governed inventory.
6. Domain/split/evaluation design and leakage threats.
7. Baselines and proposed compact model.
8. Experiment matrix and metrics.
9. Edge/system architecture as later engineering work.
10. Timeline, current gate, risks, and next milestone.

## 7. Current standing on 2026-08-20

### Evidence-backed status

| Workstream | Standing | Evidence |
|---|---|---|
| Governance and solo execution | Complete | Charter index, decision log, definition of done, repository policy |
| Official dataset source/licence | Complete | Source registry, third-party data notice, dataset configuration |
| Archive acquisition/extraction | Complete | Published identity gates, acquisition receipt, Day 3 review |
| Per-file manifest | Complete | 4,209-row deterministic manifest, metadata, Day 4 review |
| Decoded-audio audit | **Next/active** | `ARGUS-009`; no completed audit artifact yet |
| Experimental split and leakage suite | Not started | Intentionally waits for audit |
| Audio/features/evaluation pipeline | Not started | Intentionally waits for split design/audit |
| Baseline experiments | 0 completed | Training is not yet authorized |
| Main/noise/DG experiments | 0 completed | Blocked by valid baselines |
| Edge/backend/dashboard | Not started | Correctly deferred |
| Thesis/final defence package | Not started | Evidence index begins with current governance artifacts |

**Status sentence for a supervisor:** The project has passed governance,
verified acquisition, and deterministic manifestation. It is at the decoded
audio-audit gate; no split or model experiment has been run, so no performance
claim is currently permitted.

### Presentation readiness

| Gate | Current readiness |
|---|---|
| P0 | Partially ready: problem, scope, RQs, provenance, acquisition, manifest, and plan exist; audit, frozen split, and results do not. |
| P1 | Not ready: baseline and main research evidence are absent. |
| P2 | Not ready: final research, compression, edge, and system evidence are absent. |
| T | Not ready: thesis drafting/freeze has not begun. |

## 8. Requirements-to-evidence traceability

| Question/hypothesis | Planned comparison | Primary evidence | Target month |
|---|---|---|---|
| Central RQ | Baselines → compact model → noise/DG → compressed edge model | Separate source/target metrics, repeated runs, device report | Oct 2026–Mar 2027 |
| H1 Noise augmentation | Same model/splits/seeds with versus without declared noise augmentation | Paired target/source results and noise-condition curves | Nov 2026 |
| H2 Domain-balanced learning | Full model versus removal of balancing/consistency components | Paired seeded differences and bootstrap interval | Nov/Dec 2026 |
| H3 Compact embeddings | Compact embedding score versus strongest OCSVM/AE baseline | Target ROC-AUC and pAUC comparison | Oct/Dec 2026 |
| H4 Quantisation viability | Frozen FP32 versus INT8 | Size, target metrics, pAUC, latency, memory | Jan 2027 |
| H5 Threshold transfer | Normal-only calibration, then untouched target/local evaluation | Threshold provenance and false alarms/hour | Feb 2027 |

The exact charter success thresholds remain authoritative in
`docs/research_questions.md` and shall not be relaxed after results are seen.

## 9. Scope and schedule decision rules

1. Dataset or split uncertainty blocks modelling.
2. A failed leakage test blocks every dependent result.
3. Final-test information cannot be used to repair a weak model.
4. Weak results trigger error analysis or simpler comparisons, not selective
   seed removal.
5. Optional datasets begin only after the primary pump matrix is stable.
6. Hardware purchase requires the January hardware gate or an earlier written
   supervisor requirement.
7. The dashboard receives only the minimum time needed for P2 after research
   evidence is protected.
8. At month end, remove an unfinished stretch item before moving a mandatory
   gate.
9. March is a freeze month: no new model family, dataset, or research question.
10. A changed requirement, title, gate date, or methodology is logged with its
    reason, owner, impact, and effective artifact version.

## 10. Principal risks and responses

| Risk | Early warning | Mandatory response |
|---|---|---|
| Leakage | Suspiciously high validation result, duplicate across roles, window-level split | Stop training, invalidate affected run, fix grouping/check, rerun from clean evidence |
| Dataset semantics guessed | A filename token is treated as physical machine/session identity without authority | Mark unknown, document assumption boundary, seek official/supervisor evidence |
| Main model does not beat baseline | Confidence interval overlaps zero or effect reverses by domain | Report negative/inconclusive result, analyze errors, do not invent novelty |
| Solo workload overload | Two consecutive gate targets missed or tests/documentation deferred | Cut stretch, secondary datasets, UI polish, and ablation breadth in that order |
| Hardware unavailable | No confirmed device access by January gate | Borrow/use available device or report portable export plus bounded desktop evidence |
| Administrative surprise | Presentation/thesis date or rubric remains unknown near a gate | Owner contacts department/supervisor and records the official document immediately |
| Local recording invalid | No permission/protocol or only convenient short audio | Use governed prerecorded demo; do not claim local operational validation |

## 11. Manual action register

These tasks require Habib because they involve university authority, physical
access, identity, permission, or purchasing. Codex will prepare the technical
artifacts and will identify each manual action when it becomes due.

| ID | Manual action | Needed by | Current status |
|---|---|---|---|
| M-01 | Obtain the official dates/windows and official names for P0, P1, P2, viva, and thesis submission. | Now | **Requested** |
| M-02 | Obtain each marking rubric, slide/template rule, time limit, report requirement, and submission portal instruction. | Now | **Requested** |
| M-03 | Confirm the university-registered project title: Argus, PumpGuard Edge, or another exact title. | Before P0 slides | **Requested** |
| M-04 | Confirm with the supervisor how the registered three-person team is assessed when Habib is the sole implementation owner. | Before P0 | **Requested** |
| M-05 | Obtain the official thesis template, citation style, page/word rules, plagiarism process, forms, and binding/digital-submission rules. | By Dec 2026 | Pending |
| M-06 | Arrange supervisor review of the split/evaluation protocol and later the final experiment matrix. | G4 and Oct 2026 | Pending |
| M-07 | Identify borrowable Raspberry Pi-class hardware and microphone; do not purchase yet. | Jan 2027 gate | Deferred correctly |
| M-08 | Obtain location/safety/recording permission before collecting local machine audio. | Before Feb 2027 collection | Pending |

When an official document is received, save a copy under the appropriate
governance/documentation area, record its source and date, and update this PSD.
Unknown administrative details remain `TBC`; they are never guessed.

## 12. Monthly review procedure

At each month end:

1. list passed gates with file paths, test output, experiment IDs, and commit;
2. list failed or invalidated evidence and why;
3. reconcile every headline result to its configuration and score files;
4. update P0/P1/P2/T readiness;
5. compare the next month’s mandatory work with available university time;
6. remove optional scope before moving a mandatory gate;
7. record every changed decision; and
8. obtain the required supervisor approval before unsealing or expanding a
   high-risk methodological stage.

The immediate technical milestone remains **Day 5 / G3 decoded-audio audit**.
No split, preprocessing pipeline, model, Raspberry Pi work, backend, or
dashboard is authorized before its stated prerequisite gate.
