# AGENTS.md — Argus FYP Project Instructions

## Project

**Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

This repository is the implementation and research workspace for a three-student undergraduate Final Year Project at MUET Jamshoro.

The project aims to build and rigorously evaluate an acoustic anomaly-detection system that:

* learns patterns of normal machine sound;
* detects acoustically unusual behaviour;
* evaluates robustness to background noise;
* evaluates generalisation to unseen environmental/domain conditions;
* runs a compact model on low-cost edge hardware;
* exposes results through a small FastAPI backend and monitoring dashboard.

## Highest-Priority Principles

1. **Evaluation validity comes before feature count.**
2. Prevent data leakage, especially machine-ID, recording, temporal, and environmental leakage.
3. Never fabricate datasets, samples, labels, metrics, experiments, hardware measurements, or literature claims.
4. Keep experiments reproducible and configuration-driven.
5. Prefer a smaller, tested implementation over speculative complexity.
6. Treat Codex as an implementation assistant, not the researcher or decision-maker.
7. Do not change the research question or experimental design silently.
8. Document assumptions and uncertainties instead of inventing missing information.

## Research Scope

### Essential

* Reproducible audio/data manifest
* Correct train/validation/test separation
* Waveform and log-mel-spectrogram preprocessing
* Classical baseline: audio features + One-Class SVM
* Autoencoder baseline
* Compact CNN-based anomaly detector
* Pretrained audio embeddings + distance-based scoring where feasible
* Noise augmentation experiments
* Source-to-target domain evaluation
* Anomaly-score calibration
* ROC-AUC and partial AUC
* Precision, recall, F1 where appropriate
* False alarms per hour
* Model compression/quantisation
* Edge inference measurements
* Raspberry Pi or comparable low-cost edge deployment
* Microphone integration
* FastAPI backend
* Database
* Minimal monitoring dashboard
* Error analysis and reproducible experiment records

### Non-goals

Do NOT implement or claim:

* exact mechanical fault diagnosis without appropriate labels;
* remaining useful life prediction;
* guaranteed failure prevention;
* replacement of qualified engineers;
* industrial/safety certification;
* unsafe deliberate machine-fault experiments.

The system should report unusual acoustic behaviour and recommend inspection, not diagnose a specific mechanical failure unless the data genuinely supports that claim.

## Candidate Datasets

Initial candidates:

* MIMII DUE, especially pump-related data
* MIMII DG
* Original MIMII
* Relevant DCASE anomalous-sound-detection development datasets

Dataset availability, licensing, exact subsets, labels, machine IDs, and statistics MUST be verified from authoritative sources before being hard-coded or reported.

Never download or commit proprietary or restricted datasets without permission.

Never commit large raw datasets to Git.

Recommended repository data structure:

&#x20;   data/
      raw/          # ignored by Git
      interim/      # ignored by Git when large
      processed/    # generated artifacts; commit only small reproducible metadata
      manifests/    # CSV/JSON manifests and split definitions


## Data Leakage Rules

Every data-related implementation must explicitly consider:

* machine identity;
* recording identity;
* original file/session identity;
* temporal correlation;
* environmental/location identity;
* augmentation leakage;
* preprocessing leakage;
* validation/test contamination.

Do not randomly split highly correlated recordings when that allows the same machine/session/environment to appear across train and test.

Fit learned preprocessing, normalisation, thresholds, calibration parameters, and feature transforms using training data only unless the experiment explicitly defines another protocol.

The untouched test set must not influence model selection.

## Experiment Rules

Experiments must be configuration-driven.

Prefer:

&#x20;   configs/
      data/
      models/
      experiments/


Each experiment should record:

* dataset/version;
* split definition;
* random seed;
* preprocessing parameters;
* model configuration;
* augmentation settings;
* training settings;
* evaluation metrics.

Use multiple seeds for final comparisons where practical.

Never overwrite previous experimental results without an explicit reason.

Keep a clear distinction between:

* baseline;
* main method;
* ablation;
* sensitivity analysis;
* edge deployment benchmark.

## Models

Required comparison set where feasible:

1. One-Class SVM using engineered/audio features
2. Autoencoder
3. Compact CNN anomaly detector
4. Pretrained audio embeddings + distance-based anomaly scoring

Do not assume the CNN is superior before experiments.

The main model should remain compact enough to support edge deployment.

## Audio Processing

Typical pipeline:

&#x20;   audio
      -> resampling / channel handling
      -> framing
      -> STFT
      -> log-mel spectrogram
      -> model / embedding
      -> anomaly score
      -> calibration
      -> normal/unusual decision


Do not silently change sample rate, segment length, mel-bin count, normalisation, or augmentation policy across experiments. Put such parameters in configuration files.

Preserve enough metadata to reproduce preprocessing.

## Evaluation

Primary research metrics:

* ROC-AUC
* partial AUC
* false alarms per hour
* source-to-target performance loss

Additional metrics:

* precision
* recall
* F1

Edge metrics:

* inference latency
* throughput where relevant
* model size
* RAM usage
* CPU utilisation
* power measurements only if reliable hardware measurement is available

Do not use accuracy as the sole or primary evidence of success.

Always report the evaluation population and split used.

Do not fabricate confidence intervals or statistical significance.

## Edge Deployment

Target:

* Raspberry Pi 4 or similar low-cost ARM device, subject to final hardware availability.

Preferred deployment flow:

&#x20;   Microphone
      -> Edge audio capture
      -> preprocessing
      -> compressed/quantised model
      -> anomaly score
      -> local buffering
      -> FastAPI/backend
      -> database
      -> dashboard


Measure actual latency, RAM, CPU, and model size on the target device.

Do not report laptop performance as edge performance.

If hardware is unavailable, first validate the complete software pipeline on a laptop and use a clearly labelled simulated/desktop benchmark as a fallback.

## Backend

Preferred stack:

* FastAPI
* Pydantic
* SQLAlchemy
* SQLite for simple/local buffering or MVP
* PostgreSQL when a server database is genuinely needed

Keep the API small.

Example responsibilities:

* receive inference records;
* store timestamp, device ID, anomaly score, status, and model/version metadata;
* expose recent results;
* expose basic health/status endpoints.

Do not add authentication, cloud orchestration, mobile apps, or complex dashboards unless they are required.

## Dashboard

The dashboard is a product-supporting feature, not the primary research contribution.

Minimum useful information:

* device/machine;
* timestamp;
* anomaly score;
* normal/unusual status;
* recent anomaly history.

Do not spend research time on visual polish before experiments are valid.

## Code Quality

For every non-trivial change:

* write or update tests;
* keep functions small and testable;
* use type hints where practical;
* validate configuration;
* handle expected errors explicitly;
* avoid hard-coded absolute paths;
* avoid hidden global state;
* keep random seeds configurable.

Use deterministic behaviour where practical.

## Repository Structure

Preferred high-level structure:

&#x20;   .
    ├── AGENTS.md
    ├── README.md
    ├── pyproject.toml
    ├── configs/
    ├── data/
    │   ├── raw/
    │   ├── interim/
    │   ├── processed/
    │   └── manifests/
    ├── src/
    │   └── argus/
    │       ├── data/
    │       ├── audio/
    │       ├── features/
    │       ├── models/
    │       ├── training/
    │       ├── evaluation/
    │       ├── edge/
    │       └── api/
    ├── scripts/
    ├── tests/
    │   ├── unit/
    │   └── integration/
    ├── experiments/
    ├── reports/
    ├── notebooks/
    └── dashboard/


If the existing repository uses a different structure, preserve it unless there is a clear engineering reason to migrate. Do not reorganise the entire repository for cosmetic reasons.

## Testing Requirements

At minimum, test:

* manifest loading;
* split logic;
* leakage checks;
* audio loading;
* feature extraction shape/range;
* model forward pass;
* anomaly-score generation;
* checkpoint loading;
* API health endpoint;
* database write/read;
* edge inference pipeline.

Before declaring a task complete, run the relevant unit/integration tests.

For ML changes, also run a small smoke experiment rather than relying only on imports.

## Dependency Management

Use the repository's existing dependency manager if one exists.

Prefer Python 3.11 for this project for broad compatibility with the ML/audio ecosystem.

Do not silently upgrade major ML dependencies when it can change experimental results.

Record important dependency versions for reproducibility.

## Git Rules

Use clear commits, for example:

&#x20;   feat: add mel spectrogram preprocessing
    test: add split leakage checks
    exp: add noise augmentation configuration
    fix: prevent test-set threshold leakage


Do not commit:

* raw datasets;
* credentials;
* API keys;
* local virtual environments;
* generated large model files unless explicitly intended;
* personal machine paths;
* fabricated result tables.

## Codex Task Behaviour

Before implementing a substantial task:

1. Inspect the relevant existing files.
2. Identify dependencies and affected paths.
3. Make the smallest coherent change.
4. Add/update tests.
5. Run relevant tests.
6. Report what changed and what was verified.

Do not:

* invent missing files or datasets;
* silently alter research protocols;
* fabricate benchmark numbers;
* remove failing tests just to make CI pass;
* disable safety checks;
* introduce unnecessary frameworks.

If a requirement is ambiguous and the ambiguity could affect research validity, stop and ask for clarification rather than choosing a scientifically consequential assumption.

## Research Integrity

Any generated report, notebook, or result must clearly distinguish:

* measured results;
* expected results;
* placeholders;
* examples.

Never write language such as "improved by X%" unless X comes from an actual recorded experiment.

If an experiment fails, preserve the failure and document it. Failed experiments are evidence and may be useful for the thesis.

## Definition of Done

A task is complete only when:

* implementation is present;
* relevant tests pass;
* no known leakage is introduced;
* configuration is reproducible;
* documentation is updated when needed;
* no fabricated result or unsupported claim has been added;
* the final change is small enough to review.

When reporting completion, summarize:

1. files changed;
2. behaviour added/changed;
3. tests run;
4. known limitations or follow-up work.
