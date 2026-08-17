# PumpGuard Edge project charter

## Status

- Prepared: 2026-08-17
- Project-owner direction: accepted through the initial project brief
- Team-member names, availability, and acknowledgement: **pending human completion**
- Target for an essentially complete FYP: March 2027
- Month-one checkpoint: 2026-09-16

No document may claim that the three-person meeting occurred until the acknowledgement table below is completed by the students.

## Purpose

Investigate whether noise augmentation, domain-generalised training, and model compression can improve normal-only acoustic anomaly detection under domain shift while retaining a path to low-cost edge deployment.

The project will prioritize defensible evidence over feature count or demonstration polish.

## Month-one outcome

By 2026-09-16, the team aims to have:

- verified dataset provenance and licence;
- a machine-readable dataset manifest and audit;
- frozen train, validation, and test rules;
- executable leakage checks;
- deterministic waveform and feature preprocessing;
- reusable evaluation;
- statistical/energy and One-Class SVM baselines;
- independently reproducible experiment artifacts.

## Proposed team roles

| Role | Responsibility | Student name | Acknowledged |
|---|---|---|---|
| Student A — data and reproducibility lead | Acquisition, checksums, manifests, data audit, environment capture | **TBD** | [ ] |
| Student B — evaluation and research-method lead | Split protocol, metrics, thresholds, leakage policy, reporting | **TBD** | [ ] |
| Student C — signal and modelling lead | Audio preprocessing, features, baselines, experiment runner | **TBD** | [ ] |

Ownership does not remove shared responsibility. Every critical artifact requires cross-review.

## Proposed time commitment

- Each student: 10–12 focused hours per week during the first month.
- Working pattern: four or five 60–90 minute weekday blocks plus one 3–4 hour weekend block.
- Weekly team review: one 45-minute evidence review; exact day/time **TBD by the team**.
- Supervisor update: once per week using `docs/weekly_report_template.md`.

## Research operating rules

1. Every task follows: question → experiment → evidence → conclusion.
2. No serious model training occurs before dataset, split, preprocessing, and metric gates pass.
3. Final-test data cannot influence fitting, normalization, augmentation, threshold selection, feature selection, or hyperparameters.
4. Source and target metrics are always reported separately.
5. Failed or negative experiments are preserved and reported honestly.
6. Results without configuration, provenance, and per-recording scores are not accepted.
7. Scope changes require a written decision record.

## Definition of blocked

A member is blocked when all of the following are true:

- the expected artifact and acceptance condition are clear;
- one focused 60–90 minute diagnostic attempt has been made;
- commands, errors, relevant inputs, and attempted fixes have been recorded;
- progress cannot continue without a decision, missing access, or help from another member.

“I do not know what to do” without recorded evidence is not yet a blocker.

## Definition of done for a task

A task is done only when:

- the required artifact exists in its declared location;
- automated checks pass where applicable;
- assumptions and unknowns are documented;
- the change has a Git commit or reviewed diff;
- a teammate who did not author the critical logic reviews it.

“Mostly done” and uncommitted code do not meet this definition.

## Cross-review policy

- A split protocol cannot be authored and solely approved by the same person.
- Metric code must receive independent test cases.
- Dataset filename parsing must be checked against official documentation and raw examples.
- No experiment is accepted until the reviewer checks data roles and final-holdout access.

## Scope exclusions for month one

No meaningful effort will be spent on dashboard polish, mobile applications, cloud architecture, microservices, Kubernetes, Raspberry Pi optimization, hardware purchases, fault classification, remaining useful life, federated learning, continual learning, advanced denoising, or foundation-model training.

## Team acknowledgement

Complete this after the Day 1 meeting.

| Student | Role accepted | Weekly hours accepted | Reviewed source registry | Date |
|---|---|---|---|---|
| TBD | [ ] | [ ] | [ ] | |
| TBD | [ ] | [ ] | [ ] | |
| TBD | [ ] | [ ] | [ ] | |
