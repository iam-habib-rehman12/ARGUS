# Research questions and claim boundaries

## Primary research question

Under fixed preprocessing and evaluation protocols, do noise augmentation and domain-generalised training improve target-domain acoustic anomaly detection for pump sounds without unacceptable degradation in source-domain performance?

“Unacceptable degradation” must be operationalized in a preregistered experiment before it is used as a conclusion. It is not yet assigned a numerical value.

## Secondary questions

1. How large is the source-to-target performance gap for statistical, classical machine-learning, and compact learned baselines?
2. Which augmentation or generalisation component causes any observed change in clean and noise-stressed performance?
3. How much detection performance and robustness are lost when a selected model is compressed for low-cost edge inference?

## Initial hypotheses

These are hypotheses, not findings.

- H1: A baseline trained under a source-only protocol will exhibit a measurable source-to-target performance gap.
- H2: Preregistered train-only noise augmentation may improve performance under held-out noise stress, but may also reduce clean or source-domain performance.
- H3: A domain-generalisation method may improve target-domain metrics without using target audio during fitting.
- H4: Compression may reduce model size or latency while causing a measurable performance trade-off.

## Required comparisons

- Source and target domains reported separately.
- Clean and noise-stressed evaluation reported separately.
- A matched control where only the investigated factor changes.
- Validation-only model selection.
- Fixed preprocessing across models unless preprocessing itself is the experimental factor.
- Multiple seeds and recording-level uncertainty estimates when randomness and sample size make them meaningful.

## Terminology rule

Two protocols must remain distinct:

- `source_only_dg`: no target-domain audio may influence model fitting, normalization, augmentation, feature selection, threshold fitting, or hyperparameter selection.
- `source_plus_target_fewshot`: explicitly permitted normal target-domain training clips may be used. This is target-assisted adaptation or few-shot adaptation, not strict domain generalisation.

Results from the two protocols must not be pooled under a single “domain generalisation” claim.

## Non-claims

The project will not claim:

1. fault-type diagnosis without verified fault-category labels and a suitable protocol;
2. remaining useful life estimation;
3. that results on one public dataset prove universal industrial generalisation;
4. publication-level novelty before a structured literature comparison;
5. edge readiness before measured resource use on declared hardware;
6. real-world false alarms per hour from isolated-clip evaluation;
7. causal benefit from an uncontrolled model comparison;
8. that a software dashboard is itself the research contribution.

## Evidence ladder

- **Software application:** A working interface or API.
- **Engineering contribution:** Reliable preprocessing, inference, buffering, export, and integration.
- **Research contribution:** A controlled empirical comparison answering a stated question.
- **Publication-quality contribution:** Reproducible evidence across appropriate conditions, repetitions, and uncertainty analysis.

The wording of every thesis claim must match the highest evidence level actually achieved.
