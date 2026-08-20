# Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring

## Document control

| Field | Controlled value |
|---|---|
| Document | Project Specification Document (PSD) |
| Document ID | `DGNR-AAD-PSD-001` |
| Version | 2.1 |
| Effective date | 2026-08-20 |
| Planning horizon | August 2026 through May 2027 |
| Current controlled title (department-submitted proposal) | **Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring** |
| Repository/package identifier | `Argus` / `argus` |
| Project type | Undergraduate Computer Systems Engineering Final Year Project |
| Registered delivery model | Three-student team with explicit ownership and cross-review |
| Core research/MVP freeze target | March 2027 |
| Deployment validation, thesis hardening and defence | April-May 2027 |
| Official seminar, viva and submission dates/rubrics | **TBC from department-issued evidence; not inferred here** |
| Maximum total budget | PKR 50,000 |
| Recommended working budget | Approximately PKR 25,000-35,000 |
| Status of results | **No experimental result or achieved performance is asserted in this document** |

This PSD is the authoritative prospective contract for research scope,
engineering scope, evaluation, implementation order, project management and
completion from August 2026 through May 2027. Historical charters, decisions,
reviews and receipts remain evidence of what was previously decided or done,
but a conflicting legacy title, schedule or ownership statement does not
override this PSD. Dataset-specific facts remain controlled by official source
records, `docs/source_registry.md`, acquisition receipts and versioned
manifests. Executable experiment protocols MUST comply with this PSD and MUST
be versioned before use.

Version 2.1 aligns the title with the completed proposal proforma reported as
submitted to the department on 2026-08-20. It does not change the research
scope, evidence gates, team model or schedule established by version 2.0.

### Normative language

- **MUST** or **MUST NOT** identifies a validity, safety or completion
  requirement.
- **SHOULD** identifies the expected implementation unless a documented reason
  justifies a different choice.
- **MAY** identifies optional work that cannot delay essential work.
- **TBC/VERIFY** means evidence is not yet governed. It MUST NOT be replaced by
  a guess.

### Evidence baseline at renewal

Repository evidence inspected for this revision indicates that governance,
official MIMII DUE pump source registration, archive acquisition and a
per-file manifest exist. The decoded waveform audit, immutable experimental
split, leakage suite, preprocessing pipeline and all model experiments are not
treated as complete by this PSD until their own acceptance evidence passes.
This status statement is an evidence pointer, not an experimental result.

---

## 1. Project identity

The current controlled title is:

> **Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

The title MUST NOT be changed or narrowed to pumps, a particular dataset, a DCASE task, a
model architecture, a Raspberry Pi model or a two-microphone system. Pump data
may be the first controlled benchmark without changing the broader project
identity.

The project is a controlled empirical investigation of:

> **normal-only acoustic anomaly detection + noise robustness + domain
> generalization + anomaly-score calibration + model compression + low-cost
> edge deployment.**

It is not primarily a dashboard, IoT application, competition submission,
autoencoder reproduction or fault-classification system. The software
prototype exists to operationalise and measure the research pipeline.

### 1.1 Constraints

- The project MUST remain feasible for three undergraduate students using
  ordinary laptops; Kaggle or Google Colab MAY be used for bounded compute.
- Open-source software and models SHOULD be preferred.
- Expensive proprietary APIs, foundation-model training from scratch and an
  industrial partnership MUST NOT be critical dependencies.
- Cloud use MUST be low-cost, justified and reproducible locally where
  practical.
- Hardware MUST remain minimal and major purchases MUST wait for Gate 4.
- No deliberately dangerous fault creation or unsafe machinery experiment is
  permitted.

## 2. Department-approved problem statement

Affordable microphones and edge devices make machine monitoring possible, but
an acoustic anomaly detector can learn environment-, microphone- or
operating-condition-specific patterns instead of stable machine behaviour.
Its performance may therefore degrade under unseen noise or target-domain
conditions. This project investigates whether a compact detector trained
primarily on normal machine sounds can identify acoustically unusual
behaviour, generalise from source to target domains, retain useful performance
after compression, and run efficiently on a low-cost edge device. The system
reports deviation from learned normal acoustic behaviour; it does not claim
exact mechanical fault diagnosis.

This meaning is fixed. Editing for thesis style MUST NOT convert anomaly
detection into fault diagnosis or imply that a successful result is known in
advance.

## 3. Motivation

Low-cost acoustic sensing is attractive because microphones are inexpensive,
non-contact and compatible with local edge processing. The scientific problem
is that normal machine sound is not stationary: room acoustics, microphone
position, gain, operating load, speed and unrelated environmental sound can
change the observed signal. A detector that memorises these conditions may
raise excessive false alarms or miss unusual machine behaviour after
deployment.

The FYP therefore MUST establish whether controlled robustness methods improve
transfer under domain shift, not merely whether a model obtains a convenient
score on one split. Real progress is expressed as:

> **question -> controlled experiment -> traceable evidence -> bounded
> conclusion.**

A polished interface without valid evaluation is not progress on the central
research question.

## 4. Central research question

> Can noise augmentation and domain-generalized normal-representation
> learning reduce target-domain performance degradation in acoustic anomaly
> detection while retaining useful anomaly-detection performance after
> compression for deployment on low-cost edge hardware?

Subsidiary questions are:

1. How much does performance change from source to target domains for trivial,
   classical, statistical, reconstruction and compact learned baselines?
2. Which controlled noise augmentation, if any, improves target-domain
   robustness without unacceptable source-domain sensitivity loss?
3. Which manageable domain-generalization mechanism improves transfer beyond
   ordinary sampling?
4. Which anomaly-scoring, score-normalisation and temporal-aggregation choices
   are robust under the frozen development protocol?
5. How much detection performance and operational cost change after portable
   export and quantisation?
6. What false-positive behaviour occurs during safe local normal operation
   across sessions, environments and microphone placements?

## 5. Research hypotheses

These are hypotheses to test, not promised outcomes. Each principal comparison
MUST change one declared factor while preserving the same permitted data,
split, preprocessing, evaluator and paired seeds unless that factor is the
intended independent variable.

| ID | Hypothesis | Required comparison | Evidence that can reject or weaken it |
|---|---|---|---|
| H1 | Controlled noise augmentation reduces target-domain degradation. | Same base model with no augmentation versus incremental approved noise policies. | Target ROC-AUC/pAUC does not improve, confidence interval is inconclusive, source sensitivity degrades materially, or false positives worsen. |
| H2 | A manageable DG mechanism improves target transfer beyond ordinary sampling. | Ordinary sampling versus domain-balanced sampling and one justified consistency/compactness mechanism. | Improvement is absent, seed-dependent, domain-specific or offset by source loss. |
| H3 | A compact learned embedding offers a useful trade-off relative to strong simpler baselines. | B5/P versus the strongest B1-B4 baseline under the same evaluator. | A simpler model matches or exceeds it, or complexity is not justified by robustness or deployment cost. |
| H4 | Scoring and aggregation materially affect robustness. | Frozen embeddings with selected distance/density scores and temporal aggregators. | Differences are negligible or unstable across independent units. |
| H5 | Portable export and quantisation preserve useful anomaly-ranking behaviour while reducing deployment cost. | PyTorch FP32 versus exported FP32 versus INT8 on the frozen candidate. | Metric drift is excessive, parity checks fail, or edge cost does not improve. |
| H6 | A threshold calibrated only from permitted normal development data can support bounded local false-alarm behaviour. | Frozen calibration followed by untouched target/local normal sessions. | False alarms remain operationally excessive or threshold transfer is unstable. |

Null, negative and inconclusive findings MUST be retained. Failure to beat a
baseline does not invalidate the FYP if the experiment is valid and the
limitations are analysed honestly.

## 6. System claim and safety boundaries

The only default user-facing interpretation is:

> **The observed machine sound is unusual relative to learned normal
> behaviour; inspection is recommended.**

The system MUST NOT claim to:

- identify an exact mechanical fault unless a later separately approved
  experiment has suitable fault labels;
- estimate remaining useful life or an exact failure date;
- guarantee prevention of a failure;
- replace vibration analysis or a qualified maintenance engineer;
- provide production, regulatory or safety certification.

The project MUST NOT intentionally damage local machines, deliberately create
unsafe abnormal operation, or treat synthetic anomalies as equivalent to
genuine labelled abnormal recordings. Test anomalies, test-derived
normalisation, test-derived augmentation, final-test threshold fitting and
hidden test-set tuning are prohibited. Test accuracy MUST NOT be the headline
metric.

## 7. Essential scope

Everything in this section is **ESSENTIAL** unless explicitly conditioned by
feasibility. An essential item is complete only with versioned evidence or an
approved, evidence-backed unsuccessful outcome.

### 7.1 Essential research scope

| ID | Required capability/evidence |
|---|---|
| ER-01 | Versioned dataset acquisition, official source and licence verification, archive identity, checksums where practical, and reproducible receipt. |
| ER-02 | Machine-audio manifest with traceable dataset, archive, file, recording and derived-window lineage; unknown values remain explicit. |
| ER-03 | Immutable split definitions using the largest meaningful independent group and automated leakage prevention for machine/section/session/environment/file/window lineage. |
| ER-04 | Waveform readability, channels, sample rate, duration, encoding, amplitude, clipping and duplicate audit before serious modelling. |
| ER-05 | Deterministic waveform, sample-rate, mono/channel, fixed-window and configurable log-mel preprocessing with versioned caching and representative visual inspection. |
| ER-06 | Baseline ladder: sanity scoring; handcrafted features plus One-Class SVM; Gaussian/covariance/Mahalanobis model; normal-only autoencoder; frozen pretrained embeddings where feasible; compact CNN without robustness methods. |
| ER-07 | Proposed compact normal-representation model and at least one controlled DG mechanism, compared with B5 to isolate the robustness contribution. |
| ER-08 | Clean versus incrementally noise-augmented training and separate source-versus-target evaluation. |
| ER-09 | Multiple anomaly scores, normal-reference calibration and temporal aggregation selected only on development/validation data, then frozen. |
| ER-10 | ROC-AUC, benchmark-compatible pAUC, precision, recall, F1, false-positive rate, frozen-threshold detection rate, confusion matrix, score distributions and false alarms per hour where meaningful. |
| ER-11 | Absolute and relative source-to-target degradation, per-machine/section/domain results, multiple seeds for principal comparisons, confidence intervals where practical, failure cases and error taxonomy. |
| ER-12 | FP32/exported/quantised comparison for detection performance, model size, preprocessing latency, inference latency, end-to-end latency, RAM and CPU where practical. |
| ER-13 | Laptop-versus-edge measurement and safe local normal-condition evaluation across changing environments, sessions and microphone positions. |
| ER-14 | Configuration-driven runs with saved commit, environment, seed, manifest/split/config/model hashes, scores, metrics and thesis-ready generated tables/figures. |

### 7.2 Essential engineering scope

The project MUST implement, after its prerequisite gates:

- audio capture and fixed-duration/sliding-window inference;
- training-to-edge preprocessing parity;
- model export using ONNX or another justified portable format;
- quantised edge inference and local anomaly-score calculation;
- a frozen threshold, temporal event logic and local event persistence;
- bounded local buffering and safe resynchronisation when the backend is
  unavailable;
- a FastAPI backend, database, device registration, score/event ingestion,
  health endpoint and model-version reporting;
- a simple monitoring dashboard;
- reproducible deployment instructions; and
- automated tests for preprocessing parity, scoring and API/event contracts.

## 8. Research scope

Items in this section are classified **RESEARCH**: they exist to answer a
controlled question and do not automatically belong in the final product.

1. Controlled clean-versus-noise augmentation ablations.
2. Ordinary versus domain-balanced sampling.
3. One manageable consistency, compactness or alignment mechanism with an
   explicit ablation.
4. Compact versus pretrained frozen representations.
5. Alternative anomaly scores and temporal aggregation.
6. Strict source-only DG versus any separately labelled target-assisted normal
   adaptation track.
7. Cross-machine or secondary-dataset validation after the primary matrix is
   stable.
8. FP32 versus exported FP32 versus quantised inference.
9. Local normal-operation false-alarm analysis.

The number of methods is not a contribution. The contribution is the quality
of the controlled evidence answering the research question.

## 9. Product scope

The following **PRODUCT** capabilities support demonstration and operation:

- device status and last-seen information;
- recent anomaly-score timeline;
- recent anomaly events and event details;
- model version, preprocessing version and threshold display;
- device/score/event views;
- basic CPU, RAM, storage, dropped-window and connectivity health;
- CSV/result export when straightforward.

Dashboard appearance, animation and visual polish are not thesis
contributions. Product work MUST NOT delay data validity, baselines, research
experiments, edge measurement or thesis evidence.

## 10. Stretch scope

All items below are **STRETCH** and may begin only after Gate 5:

- DCASE-2026-style near/far two-microphone experiment;
- simple or learned two-channel fusion;
- distillation from a larger pretrained audio model;
- advanced denoising or microphone-response modelling;
- explainability and spectrogram heatmaps;
- continual adaptation or continual learning;
- federated learning;
- mobile application or cloud alerting;
- hardware accelerator;
- multi-site simulation;
- automatic microphone-distance estimation;
- fault-type classification with separately verified labels.

None is on the critical path. If the essential experiment matrix slips, these
items are cancelled before essential scope is reduced.

## 11. Explicit non-goals

The following are **NON-GOAL** for the core FYP:

- exact fault diagnosis, remaining useful life and failure-date prediction;
- unsafe fault creation or safety-critical control;
- foundation-model training from scratch;
- full fine-tuning of a large audio encoder as the starting approach;
- competition participation as a completion requirement;
- continuous raw-audio cloud streaming;
- microservices, Kafka, Kubernetes or distributed event infrastructure;
- polished mobile/cloud products;
- production or safety certification.

Raw audio SHOULD remain local by default. Retention or upload requires a
separate approved purpose, permission and privacy/retention decision.

## 12. Dataset strategy

No dataset may be used until availability, official source, licence, version,
archives/checksums, metadata, split rules and experimental suitability are
recorded. Dataset expansion MUST NOT be used to rescue a weak frozen result.

| Priority | Dataset | Intended role | Verification state and guardrail |
|---|---|---|---|
| Primary/early | **MIMII DUE**, initially pump-related data where appropriate | Pipeline validation, pump-focused source/target benchmark and domain-shift measurement. | Official [Zenodo record 4740355](https://zenodo.org/records/4740355) and repository source registry verify the dataset identity and CC BY-NC-SA 4.0 licence for the acquired pump development archive. Exact decoded properties remain controlled by the audit, not assumed here. |
| DG benchmark | **MIMII DG** | Explicit DG and cross-machine validation after the primary pipeline is stable. | Official [Zenodo record 6529888](https://zenodo.org/records/6529888) and [DCASE 2022 Task 2](https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) identify it as a DG benchmark across multiple non-pump machine types. Archive/version/licence MUST be re-verified and recorded before acquisition. |
| Additional/backup | Original MIMII; relevant DCASE Task 2 development data; ToyADMOS2 | Controlled fallback, debugging or secondary validation only when technically justified. | Official records include [Original MIMII](https://zenodo.org/records/3384388) and [ToyADMOS2](https://zenodo.org/records/4580270). Exact licence, version and split suitability are **VERIFY-before-use** items. |
| Current extension | Relevant **DCASE 2026 Task 2** noise-aware two-channel data | Separate RESEARCH/STRETCH near/far microphone extension. | The official [DCASE 2026 Task 2 page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) confirms synchronized near/far two-channel recordings as the new optional setting. Dataset file version, update history, licence and compatibility MUST be pinned before use. It MUST NOT silently replace the core single-microphone study. |
| Local | Safe normal machine-operation recordings | Deployment, session/microphone/environment shift, continuous-operation and false-alarm evaluation. | Requires permission, recording protocol, device/microphone metadata and retention decision. No local anomaly-detection accuracy claim is permitted without reliable labelled abnormal recordings. |

Local variations SHOULD include multiple rooms/environments, sessions, times,
microphone positions, controllable gain settings and safe ordinary operating
conditions. They MUST remain separate from benchmark anomaly-performance
claims.

## 13. Data manifest

Each original audio item MUST have one stable manifest identity. Fields are
required where supplied or measurable; unavailable semantics MUST be `unknown`
or null rather than inferred.

### 13.1 Required source and identity fields

- dataset name and dataset version;
- official record/archive/source URL and access date;
- licence identifier and licence evidence status;
- archive name, archive checksum and file checksum;
- portable relative path and stable file/recording ID;
- raw filename and byte size;
- manifest schema version and manifest hash.

### 13.2 Required research metadata where available

- machine type, machine/product ID and section;
- source/target/other domain;
- normal/anomalous/unknown condition;
- supplied partition and project-assigned split;
- recording session and parent/original recording lineage;
- environment/noise identifier and operating attributes;
- channel and microphone identifier/position where supplied;
- decoded duration, sample rate, channel count, encoding/subtype;
- readability, clipping/amplitude indicators, duplicate group;
- exclusion status and explicit exclusion reason.

### 13.3 Derived-data lineage

Every window, feature, augmentation and score MUST retain its parent recording
ID, split, preprocessing/configuration hash, window sample boundaries and any
augmentation-source IDs. Derived objects MUST NOT acquire an independently
randomised split.

## 14. Splitting strategy

The split MUST be defined before serious training and frozen as a versioned
artifact. Official benchmark partitions SHOULD be preserved unless the
research protocol explicitly creates an internal development split without
contaminating the official test role.

Use the largest meaningful independent grouping supported by verified
metadata, in this order where applicable:

1. physical machine/product ID;
2. section;
3. recording session;
4. environment or noise recording;
5. original audio file;
6. derived windows.

All windows from one original file MUST remain in one split. If physical
machine or parent-session lineage cannot be established, the limitation MUST
be recorded and a conservative available grouping used.

At minimum, the protocol MUST distinguish:

- **fit/train:** permitted normal recordings used for model parameters;
- **validation/development:** data used for model selection and ablations;
- **normal calibration:** permitted normal data used for score normalisation
  and threshold fitting;
- **development test:** labelled data, if permitted, used for iterative
  research reporting but never represented as the protected final test;
- **protected final test:** untouched until Gate 6 passes.

Two tracks MAY be run but MUST never be merged in reporting:

- `strict_source_only_dg`: target audio is excluded from model fitting,
  normalisation, augmentation, feature selection, calibration and tuning;
- `target_assisted_normal_adaptation`: only explicitly allowed normal target
  training data may be used, with provenance and a separate label.

## 15. Leakage prevention

Leakage is a validity failure. Discovery of leakage invalidates every affected
experiment; the experiment MUST be repaired and rerun from clean artifacts.

Automated checks MUST cover:

1. archive/file checksum overlap across incompatible roles;
2. byte-identical and decoded-audio duplicate overlap;
3. one recording or parent lineage assigned to more than one split;
4. overlapping windows or windows from one file crossing splits;
5. inappropriate machine/product, section or session leakage;
6. environment/noise recording leakage;
7. normaliser or feature-selection provenance outside fit data;
8. augmentation audio sourced from final-test or prohibited environments;
9. anomalous final-test recordings entering training;
10. target-test recordings entering strict DG fitting;
11. test scores/labels used for threshold fitting or hyperparameter choice;
12. final-test IDs present in caches, training artifacts or early-stopping
    logs;
13. missing manifest, split and preprocessing hashes in experiment records.

Tests SHOULD include deliberately contaminated fixtures so a passing suite
demonstrates that known violations are rejected. Hash equality alone cannot
detect excerpts, re-encoded copies or unknown shared sessions; unresolved
lineage uncertainty MUST remain a stated limitation.

## 16. Audio preprocessing

The preprocessing pipeline MUST be deterministic for a fixed input and
configuration and MUST be shared between training evaluation and deployment.

Required stages:

1. fail-visible waveform loading and format validation;
2. explicit channel/mono policy;
3. sample-rate validation and deterministic resampling only when required;
4. finite-value, amplitude, DC-offset, silence and clipping checks;
5. configurable fixed-duration windows and overlap;
6. configurable STFT and log-mel extraction;
7. train-only fitting of any normalisation statistics;
8. optional content-addressed/versioned caching;
9. representative waveform and spectrogram plots;
10. unit tests, parity tests and failure-path tests.

Approximately 2-second windows, configurable overlap and 64/96/128 mel bands
are candidate settings, not fixed dataset facts. Sample rate, FFT size, hop,
frequency bounds, dynamic-range floor and padding policy MUST be configuration
fields. A preprocessing change after final freeze creates a new experiment
identity and invalidates direct comparison unless it is the intended ablation.

## 17. Baseline models

All baselines MUST use the same frozen data roles and evaluator. Hyperparameter
selection is restricted to development/validation data.

| ID | Model | Minimum purpose and requirement |
|---|---|---|
| B0 | Sanity scores | Seeded random score plus meaningful trivial scores such as RMS-energy or simple spectral deviation. Verifies that learned models outperform trivial behaviour. |
| B1 | Handcrafted features + One-Class SVM | Candidate features include MFCC/log-mel statistics, centroid, bandwidth, roll-off, zero-crossing rate and flatness. Feature scaling is fit on training only. |
| B2 | Gaussian/covariance/Mahalanobis normal model | Tests whether a simple statistical normal-reference model is competitive. Use shrinkage or regularisation where justified. |
| B3 | Normal-only autoencoder | Dense or convolutional AE with reconstruction-derived scoring, trained only on permitted normal data. |
| B4 | Frozen pretrained acoustic embeddings | PANNs, YAMNet or another verified encoder used first as a frozen feature extractor with distance/density scoring. Licence, pretrained source, parameter count and compute requirements MUST be recorded. |
| B5 | Compact CNN without robustness methods | Same base encoder family as the proposal but with noise augmentation, domain balancing, consistency and other DG components removed. This is the critical architecture control. |
| P | Proposed compact model | B5 plus only the selected, ablated noise/DG components. |
| P-Q | Quantised proposed model | Frozen P after portable export and justified INT8/compression, evaluated for metric and system drift. |

Large pretrained models are baselines or optional teachers, not automatically
the edge model. Full fine-tuning MUST NOT be the starting point.

## 18. Proposed model

The preferred direction is a compact learned embedding detector, not a locked
complex architecture.

- **Input:** mono audio for the core study; standardised sample rate when
  required; configurable windows and overlap; configurable log-mel features.
- **Encoder:** compact CNN, depthwise-separable CNN or small MobileNet-like
  encoder. Fewer than approximately five million parameters is a preferred
  planning constraint, not an achieved property.
- **Embedding:** approximately 64-256 dimensions as a configuration range.
- **Normal-only objectives:** one or more of permitted machine/section identity
  prediction, normal-centre compactness, augmentation consistency,
  contrastive/metric learning over normal views and domain-balanced sampling.
- **Output:** embedding and anomaly score; not a fault class.

Domain-adversarial learning MUST NOT be adopted automatically. Every DG loss
or metadata objective requires a scientific rationale, a no-component
ablation and evidence that it does not exploit prohibited shortcuts.

## 19. Noise robustness strategy

Noise policies MUST be evaluated individually or incrementally before being
combined. The minimum ladder is:

1. no added augmentation;
2. additive environmental noise;
3. controlled random-SNR noise augmentation;
4. noise plus gain variation;
5. optional mild microphone/frequency-response augmentation if justified.

SNR ranges, probability, gain range, mixing method and clipping prevention
MUST be configured and frozen through development data. Training noise sources
MUST have identifiers and MUST NOT leak from the protected final environment
where that would invalidate the comparison.

Each comparison MUST report target ROC-AUC, source ROC-AUC, pAUC,
source-to-target degradation and false-positive behaviour. It MUST also check
whether robustness harms source-domain anomaly sensitivity. Synthetic mixing
is a robustness intervention, not evidence of genuine mechanical anomalies.

## 20. Domain-generalization strategy

At least one controlled DG mechanism beyond ordinary random sampling is
required. The preferred manageable candidates are:

- domain-balanced mini-batches;
- augmentation-consistency learning;
- normal embedding compactness;
- normal-reference score normalisation/calibration;
- controlled section/attribute objectives where metadata is legitimate;
- one simple covariance/statistical alignment method if justified.

The team SHOULD begin with domain-balanced sampling and at most one
consistency/compactness mechanism. Complex DG algorithms are not added unless
the baseline, compute budget and ablation value justify them. Strict
source-only DG and target-assisted normal adaptation MUST remain separate
protocol families.

## 21. Anomaly scoring and calibration

Candidate scores include:

- Euclidean or cosine distance to a normal centre;
- nearest-neighbour or k-nearest-neighbour distance;
- Gaussian negative log-likelihood;
- covariance-based or shrinkage Mahalanobis distance.

Candidate temporal aggregators include mean, maximum, a declared percentile
and mean of top-k windows. Score normalisation, scoring and aggregation MUST be
selected using development/validation data, recorded in configuration and
frozen before final testing.

Thresholds MUST be fit only from permitted normal calibration data. Suitable
methods MAY include a declared normal-score quantile or another pre-specified
normal-reference rule. Final-test anomaly labels, final-test score
distributions and F1-maximisation on the final test are prohibited. If an
operational local threshold is calibrated, calibration sessions MUST be
separate from the sessions used to report false alarms per hour.

## 22. Required experiment matrix

Every experiment group MUST have a question, one declared change, frozen
controls, configuration IDs, manifest/split hashes, seeds, score files and a
generated report.

| Group | Question and minimum comparison | Required output |
|---|---|---|
| A - Baselines | B0, B1, B2, B3, B4 where feasible, B5 and P under one evaluator. | Source/target/pAUC table, resource summary and limitations. |
| B - Noise augmentation | None; environmental noise; random SNR; noise+gain; optional microphone response. | Paired seeded differences, robustness curves and source-sensitivity check. |
| C - DG mechanism | Ordinary sampling; domain-balanced sampling; consistency; compactness; optional metadata objective; complete P. | Component ablations and per-domain effects. |
| D - Anomaly scoring | Selected Euclidean, cosine, kNN, Gaussian and shrinkage-Mahalanobis candidates. | Score-distribution plots and frozen selection record. |
| E - Temporal aggregation | Mean, max, percentile and top-k mean where windows are used. | Development comparison and final frozen aggregator. |
| F - Source/target | Report source AUC, target AUC, pAUC, applicable aggregate and absolute/relative loss. | Per-machine/section/domain table plus uncertainty. |
| G - Cross-machine | Primary pump where supported; secondary fan or another compatible rotating machine; optional develop-on-one/freeze/test-on-another design. | Transfer table with unchanged method or documented incompatibility. |
| H - Compression | PyTorch FP32, exported FP32 and INT8. | Metric drift, numerical parity, size and resource table. |
| I - Platform | Laptop CPU versus selected edge CPU. | Separate preprocessing, model and end-to-end latency; RAM/CPU and dropped-window evidence. |
| J - Local normal operation | Multiple environments, sessions and microphone positions. | Score distributions, usable recording hours, false alarms/hour and false-positive examples. |
| K - Optional two-channel | Near only, far only, simple average, feature concatenation and lightweight/gated fusion as resources permit. | Separate stretch report; never substitutes for A-J. |

Group K is prohibited until the single-channel pipeline, reproducible
baselines and core noise/DG matrix are substantially complete.

## 23. Evaluation metrics

Accuracy is not a primary anomaly-detection metric.

### 23.1 Detection and transfer

- source-domain ROC-AUC;
- target-domain ROC-AUC;
- pAUC with a configured maximum FPR matching the selected benchmark when
  appropriate (for example, 0.1 only when the frozen protocol requires it);
- benchmark aggregate/harmonic score only when its official definition is
  implemented and cited;
- absolute degradation: `source_metric - target_metric`;
- relative degradation: `(source_metric - target_metric) /
  max(abs(source_metric), epsilon)`, reported as a percentage.

Negative degradation values, where target exceeds source, MUST be retained
rather than clipped.

### 23.2 Frozen-threshold metrics

- precision, recall and F1;
- false-positive rate and detection rate;
- confusion matrix;
- threshold value, fitting method and calibration split;
- false alarms per hour for continuous local normal recordings.

False alarms per hour MUST count declared event episodes after a frozen
debounce/merge policy, not simply every overlapping window above threshold.

### 23.3 Edge metrics

- preprocessing latency;
- model inference latency;
- end-to-end window latency;
- cold-start and warm latency where useful;
- model size, peak RAM, average/peak CPU and dropped windows;
- power only if safely and meaningfully measured with a documented method.

The independent reporting unit MUST be a recording, machine/section or other
defensible group—not thousands of correlated windows treated as independent
samples.

## 24. Statistical reporting

Principal ML comparisons SHOULD use at least three fixed random seeds where
computationally practical. Paired comparisons MUST use the same seed list and
data/configuration identities. All seeds are reported; none may be discarded
because it looks weak.

Required reporting for principal claims:

- individual seed results, mean and standard deviation;
- 95% confidence intervals, preferably paired bootstrap intervals where the
  independent unit permits;
- per-machine, section and domain results;
- effect size/difference for the primary P-versus-control comparison;
- the resampling unit and number of bootstrap replicates;
- distribution and failure-case analysis, not averages alone.

Bootstrap resampling MUST respect the largest independent unit available;
windows from one recording are not independent replicates. A primary
comparison SHOULD be designated before the protected final test. Secondary
comparisons are exploratory and labelled accordingly.

## 25. Compression and quantisation

The compression study MUST compare:

1. native PyTorch FP32;
2. portable/exported FP32;
3. dynamic quantisation where technically applicable;
4. static INT8 post-training quantisation where supported;
5. quantisation-aware training only if simpler approaches are insufficient.

Export MUST pass fixed-input numerical and preprocessing-parity tests before
benchmarking. The study measures both detection change and systems cost.
Threshold-free metrics compare score ranking directly. A quantised operational
threshold MAY be recalibrated only on the same permitted normal calibration
role and MUST be reported separately from a strict unchanged-threshold parity
test.

The final report MUST include model hashes, format/runtime versions, model
size, target ROC-AUC/pAUC drift, latency, peak RAM and CPU where practical.

## 26. Edge-device architecture

The required logical path is:

```text
microphone
  -> audio capture
  -> ring/local buffer
  -> channel and sample-rate validation
  -> analysis window
  -> frozen log-mel preprocessing
  -> portable edge model
  -> embedding
  -> anomaly score
  -> frozen threshold and temporal event logic
  -> local event persistence
  -> asynchronous FastAPI upload
```

The edge device MUST continue basic inference and local logging during backend
unavailability. Upload retry MUST be bounded and idempotent. Continuous raw
audio upload is not required, and raw local audio is not retained by default.

Preprocessing input/output definitions MUST be identical to the frozen
training path except for an explicitly documented and experimentally tested
deployment change. Hardware selection is not fixed to a particular Raspberry
Pi model; the selected low-cost ARM-class device is chosen after Gate 4 using
measured requirements and current quotations.

## 27. Backend, database and dashboard

### 27.1 Backend

The preferred minimal stack is FastAPI and SQLite during development.
PostgreSQL MAY be introduced only when a documented deployment need justifies
it. Docker MAY be used for reproducibility. REST and simple dashboard polling
are adequate; microservices, Kafka, Kubernetes and unnecessary WebSockets are
out of scope.

Minimum API contracts SHOULD cover:

- device registration;
- score ingestion;
- anomaly-event ingestion;
- device health ingestion;
- score/event/model-version retrieval;
- health/readiness endpoint;
- result export.

### 27.2 Minimum entities

- **Device:** ID, display name, machine type, location label, hardware,
  microphone, software version and last seen.
- **ModelVersion:** model/config/training-manifest hashes, preprocessing
  version, quantisation type, threshold and deployment date.
- **Score:** timestamp, device, score, decision, model version, preprocessing
  and inference latency, optional quality metadata.
- **Event:** start/end, peak score, threshold, status and optional operator
  note/acknowledgement.
- **HealthRecord:** CPU, RAM, storage, dropped windows, connectivity and
  inference errors.

### 27.3 Dashboard

Essential screens are device status, score timeline, event list,
selected-device chart, model/threshold view, system health and straightforward
CSV export. The dashboard MUST present an anomaly recommendation, not a fault
diagnosis. Visual polish is capped until the research matrix is secure.

## 28. Local evaluation

Local data collection MUST be safe, permission-based and predominantly normal
operation. Before collection, freeze a protocol covering machine/location,
operator permission, microphone/device, geometry, gain, session, environment,
retention and deletion.

At minimum, local evaluation SHOULD span multiple:

- recording sessions or days;
- acoustic environments/background conditions;
- microphone positions/distances;
- controllable gain settings;
- safe ordinary operating variations.

The local report MUST state usable duration, exclusions, threshold provenance,
score distributions, event policy, false alarms/hour and representative
environmental false positives. Calibration and evaluation sessions MUST be
separate. Without labelled abnormal recordings, the report MUST NOT claim
local anomaly recall, accuracy or fault sensitivity.

## 29. Reproducibility strategy

The repository SHOULD converge on this logical structure without being
reorganised solely for this documentation task:

```text
configs/
data/
  manifests/
  splits/
docs/
experiments/
models/
results/
scripts/
src/
  data/
  audio/
  features/
  baselines/
  models/
  scoring/
  evaluation/
  edge/
  api/
tests/
```

Every serious run MUST save:

- resolved configuration and hash;
- code commit and dirty-tree state;
- environment/dependency lock and hardware identity;
- dataset record/version, manifest hash and split hash;
- preprocessing, augmentation, model, scoring, aggregation and threshold
  configuration;
- seed and deterministic settings;
- model/export hashes;
- per-recording scores, generated metrics and run logs;
- final-test access state.

Dependencies MUST be pinned. Generated tables/figures SHOULD be produced from
raw evaluation outputs; benchmark numbers MUST NOT be manually retyped where
automated extraction is practical. Final-evaluation configuration is
immutable. A post-freeze change requires a new identity and cannot silently
replace the final result.

## 30. Success and failure criteria

### 30.1 Minimum scientific success

The FYP succeeds scientifically when the required comparisons are valid,
reproducible and interpreted honestly—even if the proposed method does not
win. Minimum evidence includes zero unresolved leakage findings, reproducible
splits, complete core baselines, separate source/target reporting, a controlled
noise/DG comparison, compression/edge measurement and error analysis.

### 30.2 Provisional planning targets

The following are **provisional targets, not promised or achieved results**.
They MUST be reviewed and frozen before final evaluation and MAY be revised
only for a documented pre-result methodological reason.

| Area | Provisional target |
|---|---|
| Reproducibility | At least one complete experiment reproducible from a clean checkout plus documented data acquisition. |
| Primary detection | Target-domain ROC-AUC around 0.65 or better if realistic for the frozen primary protocol. |
| Low-FPR behaviour | pAUC around 0.55 or better only if compatible with the benchmark definition and scale. |
| Proposed-versus-control | Approximately +0.03 ROC-AUC or +0.02 pAUC, or another statistically supported robustness benefit. |
| Quantisation | Preferably no more than approximately 0.02 ROC-AUC/pAUC absolute degradation and a substantial size reduction. |
| Edge timing | Preferred model inference below approximately 250 ms per analysis window where realistic, and always before the next required window deadline. |
| Local operation | Target below approximately one false alarm per hour after legitimate normal-only calibration. |

If these targets are not met, the team MUST report the measured result,
confidence/uncertainty, failure analysis and bounded conclusion. Targets MUST
NOT be weakened after seeing final-test results.

## 31. Timeline: August 2026-May 2027

These are internal planning months. Official seminar, final-presentation,
viva, thesis-submission dates, rubrics and portal rules remain TBC until
department-issued evidence is received and governed.

The normal workload MUST remain realistic around university obligations.
Stretch work is removed before validity or thesis work is delayed.

### August 2026 - specification and research foundation

**Goals:** freeze title/problem interpretation; renew this PSD; verify candidate
sources/licences; create literature and experiment matrices; define RQ,
hypotheses, metrics, manifest schema, split policy and leakage policy.

**Exit:** the team can explain what is built, why every principal experiment
exists, which data each stage may use and what makes evaluation valid.

### September 2026 - data governance and audio pipeline

**Goals:** approved dataset acquisition; checksums; metadata manifest;
waveform/duplicate audit; immutable splits; executable leakage tests;
sample-rate handling; log-mel extraction; caching; sanity plots and unit tests.

**Exit:** every sample is traceable, all windows inherit a parent split and
preprocessing is deterministic. No serious model proceeds before this exit.

### October 2026 - classical and statistical baselines

**Goals:** B0, handcrafted features, B1 OCSVM, B2 Gaussian/Mahalanobis,
reusable evaluator, first source/target table and reproducible commands.

**Exit:** the first scientifically valid benchmark table and score files can
be regenerated from configuration.

### November 2026 - autoencoder and pretrained baselines

**Goals:** B3 normal-only AE; B4 frozen embedding baseline subject to licence
and resources; scoring comparisons; normal-only threshold calibration;
comparison with B1/B2.

**Exit:** evidence shows whether deeper/frozen representations add value over
simpler baselines.

### December 2026 - compact CNN core model

**Goals:** B5 compact encoder; normal-only objective; embedding extraction;
selected normal-reference scoring; fair B1-B4 comparison; preliminary
parameter/size analysis.

**Exit:** the compact no-robustness control reliably trains and evaluates from
configuration and the robustness experiment plan is frozen.

### January 2027 - noise robustness

**Goals:** clean versus incremental augmentation; controlled SNR and
environmental-noise tests; gain/microphone variation if justified; at least
three paired seeds for principal comparisons; source-target loss analysis.

**Exit:** H1 has positive, negative or inconclusive reproducible evidence.

### February 2027 - DG, scoring and ablations

**Goals:** domain-balanced training; selected consistency/compactness
ablation; anomaly-score and temporal-aggregation ablations; confidence
intervals; final compact candidate; cross-machine validation where feasible.

**Exit:** the contribution is isolated from the base architecture and the
final candidate/scoring/aggregation are selected without protected-test use.

### March 2027 - core research freeze and software MVP

**Goals:** freeze model family, preprocessing, augmentation, scoring,
aggregation and threshold logic; reproduce principal experiments; final
leakage audit; ONNX/export and initial quantisation; prerecorded inference;
FastAPI ingestion; database; minimal dashboard; initial model card.

**Exit:** a complete research and software MVP exists, no essential research
question depends on an unfinished feature and Gate 6 authorises one protected
final evaluation. Central research experiments MUST NOT be postponed beyond
March without a documented supervisor-reviewed reason.

### April 2027 - edge deployment and local validation

**Goals:** purchase or borrow gated hardware; microphone capture; buffering;
portable/INT8 inference; latency/RAM/CPU measurement; safe local normal
recordings; false-alarm analysis; laptop-edge comparison; integration and
endurance tests. A two-microphone pilot is optional only if core work is
healthy.

**Exit:** the actual low-cost edge system is measured under a documented
protocol, not merely demonstrated.

### May 2027 - thesis freeze, reproducibility and defence

**Goals:** regenerate final tables; final confidence intervals and error
taxonomy; freeze hashes/configs/models/environment; complete thesis,
limitations and negative results; audit clean reproduction; prepare demo,
slides, viva and supervisor corrections; prepare a paper/preprint only if
evidence justifies it.

**Exit:** a clean checkout plus governed data instructions can reproduce the
principal results, all essential outcomes are evidenced or documented as
unsuccessful, and the thesis/defence match the frozen evidence.

## 32. Team responsibilities

The registered team contains three students. Names/IDs MUST be mapped to these
roles in the project tracker. Ownership does not remove cross-review or shared
understanding.

### Student 1 - data and evaluation lead

Owns acquisition, source/licence records, manifests, split definitions,
leakage tests, metrics, statistical analysis, experiment tables and the final
reproducibility audit.

### Student 2 - modelling and research lead

Owns audio features, B1-B5, the compact model, augmentation, DG mechanisms,
scoring, ablations and model-side quantisation changes.

### Student 3 - edge and systems lead

Owns capture, portable export, edge inference/benchmarking, buffering,
FastAPI, database, dashboard and integration/endurance tests.

### Shared accountability

All three students MUST understand the research question and split policy,
contribute to experiments and thesis writing, and participate in defence
preparation. Data/split changes require review by a non-author and the
supervisor gate where specified. Preprocessing changes require
training/deployment parity review. Every principal final result MUST be
reproduced by at least one student other than its author from saved
configuration and evidence.

If participation changes, work MUST NOT be silently relabelled. The team MUST
record the resourcing risk, reassign ownership with supervisor awareness and
retain the independent cross-review requirement.

## 33. Scope-control gates

| Gate | Required evidence | Work prohibited before passage |
|---|---|---|
| Gate 1 - Dataset | Official source/licence/version, governed manifest, decoded audit, approved split design and executable leakage checks. | Model development beyond trivial pipeline checks. |
| Gate 2 - Baseline | B1 OCSVM, B2 statistical model, B3 AE and first separate source/target evaluation. | Advanced DG work. |
| Gate 3 - Research | Reproducible B5 compact no-robustness model compared with baselines. | Complex robustness techniques and architecture expansion. |
| Gate 4 - Hardware purchase | Laptop research MVP, exported model and approximate measured compute/memory requirements; current quotations. | Major hardware purchase. |
| Gate 5 - Stretch | Essential experiment matrix substantially complete and thesis-critical work on schedule. | Two-channel models, distillation, explainability, mobile, continual/federated learning and other stretch scope. |
| Gate 6 - Final test | Model family, preprocessing, augmentation, scoring, aggregation, threshold logic and all relevant hyperparameters frozen; final configuration signed off. | Opening/evaluating the protected final partition. |

Gate failures block dependent claims. A gate may be passed only by referenced
artifacts and acceptance output, never by “mostly done”.

## 34. Risk register and fallbacks

| Risk | Mitigation | Fallback |
|---|---|---|
| Data leakage | Group-level splits, checksums, lineage, contaminated fixtures and manifest/split hashes. | Invalidate and rerun every contaminated experiment. |
| Model does not beat a simple baseline | Strong baseline ladder, paired ablations and domain-specific error analysis. | Frame the thesis as a rigorous study of when robustness methods help or fail. |
| Noise augmentation harms anomaly sensitivity | Incremental policies, development-only tuning and source-loss checks. | Reduce intensity/probability or omit the harmful policy. |
| DG objective learns environment shortcuts | Balanced sampling, held-out-domain testing and component ablation. | Remove the harmful objective and retain the negative finding. |
| Public benchmark poorly represents local machinery | Keep benchmark anomaly evaluation separate from local deployment/false-alarm evaluation. | Make no unsupported local anomaly-accuracy claim. |
| Edge device is too slow | Compact encoder, ONNX Runtime, INT8 and measured overlap/mel/embedding trade-offs. | Deploy a smaller variant and retain the research model for comparison. |
| Microphone variability dominates scores | Record geometry/gain, controlled position tests and justified augmentation. | Fix final geometry and state the limitation. |
| Dashboard consumes schedule | Hard time cap and minimal screens/contracts. | Use a simpler/server-rendered dashboard. |
| Pretrained baseline consumes effort | Frozen embeddings first, licence/compute gate and no initial fine-tuning. | Remove fine-tuning/distillation; retain or document infeasibility of the frozen baseline. |
| Team contribution gap | Weekly artifact review, explicit ownership, paired reproduction and early supervisor escalation. | Reassign scope formally, cut stretch work and protect independent review of final results. |
| Dataset/licence changes or unclear terms | Pin official record/version/access date and retain licence evidence. | Do not acquire/use the candidate until verified; use an already governed dataset. |
| Compute/cloud limits | Pilot small configurations, record runtime and cap sweeps. | Reduce seeds only for exploratory work; preserve required seeds for principal comparisons. |

## 35. Budget and purchasing gates

The hard total ceiling is **PKR 50,000**. The team SHOULD target approximately
**PKR 25,000-35,000** and seek borrowing before purchase. The following ranges
are planning envelopes, not vendor quotations or committed costs:

| Category | Planning envelope | Rule |
|---|---:|---|
| Edge device, power, storage and case | PKR 15,000-22,000 | Gate 4; select after measured requirements and current quotations. |
| Microphone/audio accessories and mount | PKR 4,000-8,000 | Verify Linux/driver compatibility and borrow where possible. |
| Cables, adapters and local storage | PKR 2,000-5,000 | Purchase only required items. |
| Low-cost compute/printing/contingency | PKR 3,000-8,000 | Cloud requires a documented need; retain receipts. |

Before a major purchase, the team MUST record at least the requirement,
candidate options, dated local quotations, compatibility evidence, budget
impact and Gate 4 approval. No Raspberry Pi model, microphone price or power
measurement is asserted in this PSD.

## 36. Final FYP deliverables

Required deliverables are:

1. authoritative PSD and governed decision history;
2. dataset source/licence/acquisition records and manifest documentation;
3. immutable split and leakage-test evidence;
4. deterministic preprocessing and reusable evaluation pipeline;
5. baseline, robustness/DG, scoring, compression and platform experiment
   evidence;
6. frozen compact model, portable/quantised artifact and model card;
7. edge capture/inference/buffering application;
8. FastAPI backend, database and minimal dashboard;
9. local normal-operation and edge benchmarking report;
10. generated thesis-ready tables, figures, uncertainty and error analysis;
11. reproducibility archive with final hashes/configurations/environment;
12. thesis, seminar/final presentation, demo backup and defence preparation.

### 36.1 Thesis mapping

The evidence structure MUST support chapters or sections for: introduction and
problem; literature review; dataset/governance; methodology; baselines;
proposed method; experimental design; results; domain/noise robustness;
compression/edge evaluation; local prototype evaluation; error analysis;
limitations; and conclusion/future work.

## 37. Master's/research-value outputs

Desirable outcomes—not grading or publication promises—include a rigorous
thesis, well-documented repository, reproducible experiment system,
research-quality plots/tables, model card, manifest documentation, edge
benchmark report and supervisor-verifiable experiment history. A technical
report or preprint MAY be prepared only if the evidence is genuinely strong.

Contribution claims MUST be classified:

- **Software contribution:** captures audio, calculates scores, logs events and
  displays history. Software alone is not the central research contribution.
- **Engineering contribution:** reproducible integration of capture,
  preprocessing, compact inference, quantisation, buffering, API, database,
  dashboard and measured resource behaviour.
- **Research contribution:** controlled clean/noise, source/target, ordinary/DG,
  score, representation and FP32/INT8 comparisons.
- **Possible publication-quality contribution:** only after statistically
  supported improvement or a strong negative finding across meaningful
  conditions, multiple seeds, frozen evaluation, leakage controls, deployment
  evidence, complete limitations and reproducible artifacts.

Publication-quality novelty MUST NOT be claimed in advance.

## 38. Definition of Done

The FYP is complete only when every essential requirement is either completed
with evidence or explicitly documented as unsuccessful through a valid
experiment and analysis.

Minimum completion evidence:

- verified dataset pipeline and immutable manifests;
- frozen, leakage-free evaluation with no unresolved leakage finding;
- sanity, classical OCSVM, statistical and normal-only AE baselines;
- frozen pretrained embedding baseline where feasible, or documented
  supervisor-accepted infeasibility;
- compact CNN control and proposed robustness/DG experiment;
- clean/noise and source/target comparisons;
- calibrated anomaly scoring, temporal aggregation, ROC-AUC and pAUC;
- frozen-threshold metrics and false-alarm analysis;
- one protected final-test evaluation after Gate 6;
- FP32/exported/quantised comparison;
- working edge inference and microphone capture;
- FastAPI backend, database, buffering and minimal dashboard;
- edge latency, RAM, CPU/model-size report where measurable;
- safe local normal-condition evaluation;
- multiple-seed principal results and confidence intervals where practical;
- error analysis, limitations and preserved negative results;
- reproducible final configurations, hashes, score files, figures and tables;
- thesis and defence artifacts consistent with the frozen evidence.

For any experiment to count as done, it MUST identify the question, permitted
data roles, manifest/split/config/code/model identities, seed, per-recording
scores, metrics, final-test status and failure notes. At least one non-author
team member MUST reproduce each principal final result. A software demo,
single seed, manually typed table or unexplained high score cannot satisfy the
Definition of Done.

The immediate post-specification implementation task is **Dataset Governance Foundation**:
finalise the manifest schema, checksum support, deterministic
split configuration, leakage tests and waveform validation. It MUST produce
no model training or experimental performance result.
