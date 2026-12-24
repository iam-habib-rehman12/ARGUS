# Argus — Historical README Project Log

This file archives the full historical `README.md` log from commit `1013104`
(prior to the December 2026 edge-deployment rewrite) without losing any text.
Relative links have been adjusted for this file's location inside `docs/`.

---

# Argus

The [paired B5 fit runner](b5_paired_fit_runner.md) fits and freezes the
six encoder, reference and threshold states before the reserved evaluation
stage. The fit launcher prints the exact scope for approval, and generated
tests exercise scoring from its verified freeze with noise paired within
each seed.

The approved [training-noise verification batch](audits/b5_training_noise_verification_v1/closure.json)
verified 160 DEMAND training parents across 10 archives on November 27, 2026.
Its allowance is spent and the execution seal is closed. The
[paired comparison plan](b5_training_noise_and_paired_comparison.md) binds
the adopted B5 recipe and requires the trained batch freeze before reserved
evaluation-noise audio access.

The [B5 v3 metadata batch](audits/b5_input_admission_v3_2026_11_27/closure.json)
completed on November 27, 2026. It admitted the machine and noise metadata
packages with one content open per input. The single allowance is spent and
the execution seal is closed. The [restricted package consumer](b5_admitted_package_consumer.md)
binds supplied metadata to the closure and checks supplied machine waveform
hashes and sample bounds. The approved
[waveform verification batch](audits/b5_machine_waveform_verification_v1/closure.json)
verified 2,880 source machine parents and 14,400 sample windows on November 27,
2026. Its allowance is spent and the execution seal is closed. The
[reviewed scope](b5_machine_waveform_verification_scope.md) records the
four admission artifacts and machine cohort boundaries.
The [producer path fix](b5_machine_path_fix_v3.md) documents the generated
manifest-to-reader verification behind this batch.

The [B5 v2 execution package](b5_input_admission_v2_execution_package.md)
records the approved two-file metadata scope, source-bound wrapper and generated
producer integration. The batch has been invoked; its allowance is spent and
execution is sealed. Further real access requires a separate scope.

The [B5 input reader v2](b5_input_admission_reader_v2.md) carries fixed typed
rejection codes into retained failure outcomes and preserves one-attempt debit,
sequential stop and atomic publication rules. Generated fixtures verify the
kernel; real metadata execution remains disabled.

The [two-file B5 metadata activation](b5_matched_reference_input_activation.md)
records Habib's November 19 approval of one administrative batch. That batch
has been invoked and its allowance is spent. Execution is sealed in both source
copies; the original preparation and approval snapshots remain unchanged.
The [diagnostics v2](b5_input_admission_diagnostics_v2.md) now have a versioned
reader integration. The next empirical prerequisite is a separately reviewed
metadata scope and execution wrapper; the restricted package and authorized-buffer
adapter remains subsequent source work. Real metadata access, audio and model
experiments require their own batch scope.

The approved B5 metadata stage completed on 2026-11-18. Both the administrative
export and selection-only read allowances are spent. The
[readiness guide](b5_selection_readiness.md) links the private findings and
the research disposition. Independent-unit inference is not ready; Habib
[adopted the descriptive comparison](audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.md).
The November 19 metadata grant is separate; real model execution remains pending.

The [single-attempt B5 metadata reader](b5_selection_metadata_reader.md)
now has a fixed source admission binding, same-buffer hash verification and
durable failure/no-retry accounting. Its historical scope review cannot renew
the allowance. Real B5 execution remains disabled.

The [generated B5 metadata boundary](b5_generated_metadata_boundary.md)
validates declared selection lineage, reports unknowns and contradictory
groups, and connects complete generated support to feasibility arithmetic.
It accepts no real metadata and leaves research/access decisions pending.

The [B5 metadata and resampling feasibility packet](b5_metadata_and_resampling_review.md)
defines the proposed metadata scope and checks missing-cell risk using generated
group structures. The completed structural read does not establish independent
units; later metadata access and experiment decisions remain pending.

The [B5 uncertainty and data-admission review draft](b5_uncertainty_admission_contract.md)
preserves adopted criteria and proposes simultaneous bounds for research review.
A validator lists unresolved stage decisions; generated-only group resampling
checks preserve complete paired recording vectors. Real-data execution remains
disabled.

The [generated B5 noisy-selection evaluator](matched_reference_noisy_selection.md)
now verifies the complete paired condition/section grid with frozen clean
references and thresholds. Research uncertainty and real-data execution remain
pending.

The shared development-data boundary and prospective B5 source/environment/
commit preflight are documented in [development access policy v2](development_access_policy_v2.md).
Protected recording roles remain excluded and real-data B5 execution remains
disabled.

**Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly Detection for Low-Cost Edge Machine Monitoring**

Argus is the repository codename for a MUET Computer Systems Engineering Final
Year Project investigating whether noise augmentation, normal-only
domain-generalized representation learning, and model compression can produce
a useful acoustic anomaly detector for low-cost edge machine monitoring. The
MIMII DUE pump data is the primary early benchmark, not the project title or
the limit of its research scope.

The permitted system claim is deliberately narrow:

> The observed machine sound is unusual; inspection is recommended.

Argus does not claim exact fault diagnosis, remaining useful life, guaranteed
failure prevention, or safety certification.

## Current status

MIMII DUE pump is the primary research benchmark, as specified by the PSD.
The official DUE dataset provides source and target domains with differing
operating/environmental conditions. DCASE 2020 MIMII remains an optional,
secondary code path and is not replacing the active DUE study. See
[`docs/decisions/ADR-008-mimii-due-primary.md`](decisions/ADR-008-mimii-due-primary.md)
and [`docs/due_demand_experiment_plan.md`](due_demand_experiment_plan.md).

Day 27 acquired all 17 Day 26-governed DEMAND 16 kHz archives and verified
their published MD5 values, local SHA-256 values, ZIP CRC/path inventories and
272 extracted-file CRC/SHA identities. Day 28 then reverified every candidate
against its receipt-listed size, CRC32 and SHA-256 and decoded all 272 as
16-bit PCM WAV: measured 16,000 Hz, one channel per file and 300.004 seconds
per file. No exact full-file duplicates were observed. Four files hit a digital
endpoint and nine are near-full-scale review candidates; these flags do not
prove physical clipping. Day 28's unchanged committed-builder replay passed;
the identity/readability audit is accepted, but its candidate manifest does
not assign an augmentation role or admit audio. Day 29 keeps all 272 files
unassigned pending the documented manual gates. No channel was selected, no real noise was mixed, no model or
metric was run, no protected pump role was accessed, and no robustness claim
was made.

## Current governance

- [`docs/project_specification.md`](project_specification.md) — current
  authoritative prospective specification through May 2027
- [`docs/charter/Argus_Project_Charter_v1.0.pdf`](charter/Argus_Project_Charter_v1.0.pdf)
  — frozen historical charter evidence
- [`docs/project_charter.md`](project_charter.md)
- [`docs/decision_log.md`](decision_log.md)
- [`docs/definition_of_done.md`](definition_of_done.md)
- [`docs/issue_tracker.md`](issue_tracker.md)
- [`docs/noise_augmentation_experiment_protocol.md`](noise_augmentation_experiment_protocol.md)
- [`project/issues.json`](../project/issues.json)

## Execution model

The department-registered delivery model is a three-student team with the
data/evaluation, modelling/research, and edge/systems roles defined in the PSD.
Habib is the technical lead and current primary implementer, so technical work
does not wait silently for an inactive contributor. Principal final results
still require documented cross-review or reproduction by a non-author team
member; no such review is claimed until evidence exists. Exact role acceptance
and the department's assessment expectations are tracked as a manual
supervisor-confirmation action.

## Research order

1. Evaluation validity
2. Dataset and split correctness
3. Reproducibility
4. Baselines
5. Domain-shift measurement
6. Noise robustness
7. Main model
8. Edge deployment
9. Backend and dashboard
10. Extra features

## Repository layout

```text
configs/             Versioned data, preprocessing, model, and experiment settings
data/                Local data areas, manifests, and split definitions
docs/                Charter, decisions, protocols, data governance, and reports
outputs/             Ignored generated audits, figures, experiments, and reports
project/             Repository-local issue tracker and scope labels
scripts/             Reproducible command-line entry points
src/argus/           Project Python package
tests/               Unit, data, evaluation, and leakage tests
```

Raw datasets, extracted audio, caches, model weights, and generated outputs
must not be committed.

## Repository acceptance

Run the governance checker before every daily commit:

```powershell
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

The machine-readable boundary is `configs/repository_policy.toml`. Detailed
rules are in `docs/data_governance.md`, `docs/repository_policy.md`, and
`docs/configuration_policy.md`.

## Python environment

The student's Day 1 environment evidence records Python 3.12.10 and a passing
53-test run. The frozen Day 14 core remains NumPy 2.3.5, Pillow 12.3.0 and
scikit-learn 1.9.0. Day 22 adds CPU PyTorch 2.7.1 through the separate
`requirements-day22-cnn-lock.txt` environment so the historical Day 14 lock
remains reproducible. Pillow renders deterministic diagnostics; scikit-learn
supplies classical models and covariance scoring; PyTorch supplies the compact
CNN.

For the restored workspace-local Python 3.12.10 environment, pinned test tooling
and the verified synthetic repair command, see
[development test environment](development_test_environment.md).

The [matched-reference B5 contract](matched_reference_b5_contract.md)
provides a separate synthetic-tested clean-reference and scoring component.
Its configuration keeps real-data execution disabled.

The [three-cohort comparison smoke](matched_reference_comparison_smoke.md)
adds pairwise training/calibration/selection isolation checks and a reproducible
synthetic CLI. Its focused suite passed 88 tests; encoder training and real-data
execution remain disabled.

The [paired training parity check](matched_reference_training_parity.md)
connects the B5 trainer to that controller using generated fixtures. It compares
the clean-cache path with an identity epoch-feature hook under the same seeds
and normalizer, with real-data execution still disabled.

The [generated waveform augmentation bridge](matched_reference_augmentation_bridge.md)
adds verified in-memory WAV parents and full-parent noise mixing to paired B5
training, retaining clean reference/calibration inputs. The
[D4/D5 follow-through](audits/d4_d5_followthrough_2026_11_11_v1/review.md)
records the newly adopted recipe and criteria; uncertainty and real-data execution
remain pending.

Run these steps inside the intended project virtual environment, not the
system Python. Install the locked runtime and CPU CNN distributions, then
register this `src/`-layout project in the same interpreter without allowing
pip to resolve transitive versions again:

```powershell
python -m pip install -r requirements-lock.txt -r requirements-day22-cnn-lock.txt
python -m pip install --no-deps -e .
python -m pip check
```

Do not substitute `python -m pip install -e ".[cnn]"` for the lock files: the
editable extra can select newer transitive versions (for example, `joblib`)
than the verified environment. Use the same active Python for installation
and testing.

Run the suite only after installing the package and locked environment:

```powershell
python -m unittest discover -s tests -v
```

## Active gate

Day 27 acquisition, Day 28 waveform audit and Day 29 admission-prerequisite
review are retained as historical gates. Day 30/31 validated the SNR and B5
software path with generated fixtures only; they are not dataset results and
make no augmentation-benefit claim. The 2026-10-04 project-owner decision
reaffirms MIMII DUE pump as primary and keeps DCASE 2020 as a secondary,
fixture-tested software path. DEMAND has project-owner authorization for
controlled private use; this is not an independent legal finding and does not
permit redistribution.

For the DUE path, the source-only waveform adapter, deterministic 10-train/7-
held-out DEMAND archive assignment, and hash-pinned prospective B5 comparison
are implemented. The initial schedule is fixed prospectively at three paired
seeds and training augmentation probability 0.5 with SNRs 0, 6, and 12 dB; it
has not been tuned or evaluated on real data. Nine generated-fixture tests
cover the adapter and split safeguards. Day 36 adds a tested feature-level
bridge: each epoch's augmented full-parent waveform is framed using the frozen
window lineage, converted with the existing log-mel implementation, then
passed through the unchanged B5 trainer hook. Exact clean-feature parity and
rejection of invalid roles/shapes are tested. The real DUE manifest/split/cache
orchestration and paired clean-versus-augmented experiment driver remain
unfinished, so the experiment stays disabled. No real DUE+DEMAND mix,
augmentation training run, or target-test score exists. The original split is
unchanged, target final data remain protected, and parent/session lineage
remains unknown. See ADR-008, `docs/day36_review.md`, and
`docs/due_demand_experiment_plan.md`. Edge/dashboard work remains deferred.
