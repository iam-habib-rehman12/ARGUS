# Generated B5 noisy-selection evaluator

This 2026-11-14 implementation extends the generated waveform training bridge
with the full paired selection grid. It runs generated WAV fixtures only. It
does not open machine recordings, evaluation-noise manifests, checkpoints or
archived experiment scores.

The bound 2026-11-11 D4/D5 decision supplies the three existing paired seeds,
12 training epochs, training augmentation probability 0.5, four training SNRs,
`mean:none` scoring, five evaluation conditions, co-primary ROC-AUC and
standardized pAUC at maximum FPR 0.1, and equal fixed weighting. Existing
decision records and historical results are preserved.

## Fixed inputs and frozen fitting state

`configs/experiments/b5_generated_noisy_selection_v1.toml` is a distinct
software-check configuration. It binds the training bridge, evaluator, metric
summary, CLI and adopted decision by SHA-256. Source/environment/Git preflight
runs before fixture creation. Real-data execution and scientific acceptance
remain disabled.

Generated training and evaluation noise remain separate by parent ID, archive
ID and byte hash, using the noise-lineage-audit skill's isolation rules. Every
run records an in-memory generated-parent lineage audit before windowing or
model training; it verifies both noise byte hashes and records zero overlaps.
This receipt is included in the generated output and does not admit real noise.
Every
machine cohort passes role/lineage validation before WAV decoding. Original
parent IDs, hashes, labels, sections, lineage, and five two-second window bounds
are retained. Protected-role substitutions and noise-pool aliases reject the
operation before decoding.

The evaluator first creates five views of the same selection parents: clean,
and SNR +12, +6, 0 and -6 dB. It mixes each full ten-second generated waveform
before extracting its five windows. Each mixture records the evaluation-noise
parent ID/hash/archive/role and sample bounds, realized SNR, shared gain, peak,
and derived waveform/feature hashes. The generated mixture RNG seed is
20261114. Its identity-based draw uses the same noise excerpt for a parent at
each SNR. These are reproducible software-witness choices, not adopted
real-experiment noise sampling or independence assumptions.
Condition names retain the prospective `demand_snr_*` labels; the actual
inputs are generated tones and Gaussian noise WAVs, not DEMAND or machine data.

Each realized view is reused across both arms and all three fixed seeds. Each
seed trains the existing paired encoders, fits their separate references on the
same clean training windows and calibrates their separate thresholds on the
same clean normal calibration parents. Selection uses `eval()`/`no_grad()` and
the same input normalizer, each arm's own frozen references, and its unchanged
threshold across all conditions. It never refits at an SNR or invokes the
training augmentation provider to fit a reference. Runtime settings are restored
after scoring, including rejected runs.

Frozen threshold hashes and model/reference fingerprints are rechecked before
and after each view. Clean inputs stay a `CleanWindowBatch`; noisy inputs use
a separate `SelectionView` and are never relabelled as clean reference inputs.
This is a generated-fixture boundary, not an authenticated real-data loader.

## Complete-grid reporting

The generated witness contains six unique selection parents: one normal and
one anomaly for each of three sections. This is fixture arithmetic, not a
research dataset count. Three seeds, two arms and five conditions produce 30
scoring cells, 180 recording-score rows and 90 section metric cells. Five window
distances are averaged per parent. The same parents are reused throughout;
neither windows nor seeds become independent observations.

The summary validates the complete grid before calculating metrics. It rejects
duplicates, missing cells/classes, unequal memberships, changed parent labels,
unequal view hashes, changed model/reference/threshold identities or differing
calibration memberships. It cannot drop a section or renormalize an incomplete
grid. It preserves negative differences and undefined secondary measures with
the existing reason fields.

For each endpoint, the noisy descriptive delta is the equal mean of
treatment-minus-control differences over three seeds, four noisy conditions
and three sections. The clean descriptive delta is reported separately for each
section after averaging its three fixed seed differences. Section score arrays
are not pooled. FPR, confusion counts, precision, recall and F1 are secondary
per-cell measures; a source-calibrated threshold does not guarantee noisy FPR.

## Uncertainty and execution remain pending

The later [D4/D5 review contract](b5_uncertainty_admission_contract.md) now
supplies the generated driver's source-bound uncertainty/admission assessment.
It prepares the user-selected simultaneous-bounds proposal without adopting
the method or enabling real-data execution. The verification below describes
the preceding evaluator snapshot.

The output includes a machine-readable uncertainty contract with explicit
pending fields for method/coverage, recording-session and reused-noise
dependence, resampling/RNG/sparse rules, multiplicity, staged noise access and
query accounting. The adopted uncertainty target remains the fixed trained
models and realized mixtures. No bootstrap method, confidence bound or
research pass/fail outcome is supplied.

The one generated evaluation-noise parent is reused across recordings,
conditions and seeds. Its isolation from training noise does not establish
independent rooms, sessions or real environments. The legacy recording-level
bootstrap helper does not settle this dependence, and is not silently used
to evaluate the adopted acceptance criteria.

Real-data lineage closure, evaluation-noise access timing, query allowance,
producing-commit verification and research freeze remain future requirements.
The current query budget is zero. A successful generated check does not pass
Gate 0, prove augmentation benefit, establish historical absence of leakage,
or authorize access to protected machine or reserved real-noise data.

## Reproduction

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_noisy_selection_smoke.py
```

The CLI accepts a source configuration only and prints the generated receipt.
It has no dataset, checkpoint or export argument. The relevant tests use
known-answer generated score tables, generated WAVs, encoder spies and a full
configured B5 witness. They also repeat the CLI output to check determinism.

The final 2026-11-14 run passed **338 tests** in **133.11 seconds**, with zero
failures, errors or skips: 27 new evaluator tests and 311 existing focused
regressions. Source-only preflight verified 77 pinned inputs. The checkout
remained dirty; no committed replay or Gate 0 verification was performed.
Measured verification is saved separately in
`docs/environment/noisy_selection_v1_verification_2026_11_14.json`. Previous
development-access verification remains historical evidence for its earlier
source/configuration snapshot. This step updates the current preflight pins
without rewriting that receipt.
