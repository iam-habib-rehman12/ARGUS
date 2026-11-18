# B5 generated metadata boundary

Implemented on **2026-11-15** after the
[metadata scope and resampling review](b5_metadata_and_resampling_review.md).
This makes the proposed selection-metadata boundary testable with generated
in-memory sidecars. It does not resolve the research or access decisions.
The uncertainty contract remains unadopted, its eleven decisions remain
pending, Gate 0 remains unpassed and the real-data query allowance stays zero.

## Implemented behavior

[The validator](../src/argus/governance/b5_generated_metadata.py) accepts an
explicit `generated_metadata_contract_only` dictionary with version 1 and a
bounded list of generated parents. It has no file reader. Every parent must
declare `model_selection_source`, source domain, one section from 00/01/02,
and normal or anomaly. Training, calibration and the four protected recording
roles are excluded from this particular metadata scope.

The exact parent fields are:

| Field | Generated declaration |
|---|---|
| `parent_id` | Unique opaque `synthetic:` identity |
| `role`, `domain`, `section`, `label` | Selection source, source domain, required section/class |
| `recording_id`, `session_id`, `machine_id` | Explicit `synthetic:` identity or null |
| `proposed_unit_id` | Caller-declared `synthetic:` identity or null; never inferred |
| `evidence_refs` | Opaque generated evidence identifiers; empty means unsupported |
| `relations` | Declared peer identity, relation kind and generated evidence reference |

Relations can describe aliases, overlapping excerpts, related channels or
temporal dependence. All supplied relations remain in the frozen snapshot.
Unknown lineage, missing grouping or evidence, dangling peer references,
missing section/class support and incompatible group assignments are reported.
Sharing a known recording, session or machine across proposed units is a
contradiction for this conservative generated check, including when the parents
have different sections or classes. A declared relation cannot be separated
into different units merely to create class strata.

The report includes every one of the six section/class counts, proposed unit
support, unknowns and contradictions. It never filters parents to repair an
incomplete cohort or invents replacement identities. A reconciled declaration
with 2..64 proposed `synthetic:unit:` groups can supply the existing
[generated feasibility checker](../src/argus/evaluation/generated_resampling_feasibility.py).
This arithmetic preserves whole declared units; it changes no sparse rule,
estimand or statistical method.

Reports store canonical JSON in a frozen object; `to_dict()` returns a fresh
copy. The report digest and canonical input digest bind that generated
snapshot. They are neither the byte hash of a metadata file nor verification
of audio bytes. No feature cache, dataset window, score, model or threshold is
produced.

## Evidence limits and future access

`generated_support_complete` means only that the supplied generated declarations
are sufficient for support arithmetic. An empty relation list does not establish
that no other aliases, channels, excerpts or temporal dependencies exist.
Evidence references are retained without opening them. The validator does not
authenticate their truth or completeness, and its receipts always deny verified
independence, verified relationship completeness, research authority and method
adoption. A `synthetic:` prefix is a caller's scope declaration; it cannot prove
that arbitrary caller-supplied information was generated.

The [CLI](../scripts/preview_b5_generated_metadata.py) therefore creates only
hard-coded fixtures after source/environment and blocked-contract validation.
It accepts no dataset, manifest, metadata, output or execution option. Its six
examples cover complete groups, class-specific groups, unknown lineage and
evidence, split known dependence, related channels across units, and a missing
original cell. Only the two complete examples reach feasibility arithmetic.
Their counts and probabilities describe software witnesses, not Argus data.

A real sidecar reader remains a separate, unimplemented scope. Before that
stage, the accountable researcher must settle the exact role-filtered input,
allowed fields, reader and access authority; metadata-query accounting and
bounded allowance including failure/retry and prior-exposure handling; and
applicable Gate 0 dispositions. Creating such an input cannot rely on reading
protected roles first and filtering them afterwards. Real JSON parsing, file
byte hashes, authoritative source bindings and the permitted content stage
need their own reviewed implementation. This in-memory dictionary validator
does not verify how a caller originally parsed JSON or authenticate access.

## Reproduction and verification

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/preview_b5_generated_metadata.py
```

Source preflight now binds the new module and CLI as well as the existing B5
source/configuration/environment inventory. Earlier uncertainty/adoption
records and measured receipts remain historical snapshots. The new checks use
generated declarations and source files only. They do not inspect real
recording/noise metadata, audio, scores or top-level data/results/outputs.

The focused verification command is:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& .\.venv-recovery\Scripts\python.exe -B -m pytest tests/governance/test_b5_generated_metadata.py tests/governance/test_b5_generated_metadata_cli.py tests/evaluation/test_generated_resampling_feasibility.py tests/evaluation/test_paired_recording_resampling.py tests/governance/test_b5_contract.py tests/models/test_matched_reference_preflight.py -q -p no:cacheprovider --tb=short
```

The final integration run passed **484 tests** with zero failures, errors or
skips in **157.48 seconds**. This includes **81 new metadata/CLI tests** and
403 related regression tests covering development leakage, B5 references,
paired training and augmentation, noisy selection, the blocked uncertainty
contract and generated resampling. The source-only preflight verified **86
bindings** and the pinned recovery environment. Source-only repository policy
checks passed.

The [measured verification receipt](environment/b5_generated_metadata_v1_verification_2026_11_15.json)
records the exact integration command, JUnit/preview hashes, source/test
bindings, generated example outcomes and preserved historical receipt hashes.
The command above reproduces the smaller metadata/resampling/preflight subset.
The ordinary repository checker was not run because its configured scan also
opens real manifest and split metadata; this task checked Git candidate paths
and configuration source files only. These are working-tree software checks;
this dirty checkout cannot serve as clean committed gate verification or a
committed-builder replay.
