# Configuration governance

`evaluation/b5_machine_path_contract_v3.json` binds the producer's path basis,
raw-root source configurations and generated-only v3 projection/kernel.
Original paths and hashes are preserved; it grants no new metadata access.
See [the source fix](../docs/b5_machine_path_fix_v3.md).

`evaluation/b5_matched_reference_input_admission_v2.json` is the prepared new
two-file metadata scope. Its approved allowance is zero, its source bindings
are fixed, and the prior grant stays sealed. See the
[execution package](../docs/b5_input_admission_v2_execution_package.md).

`evaluation/b5_input_admission_reader_v2.json` fixes the versioned kernel's
typed failure schema, preserved debit/publication policy and zero real access
allowance. See the [reader v2 guide](../docs/b5_input_admission_reader_v2.md).

`evaluation/b5_uncertainty_admission_contract_v1.json` separates prior adoption
from the selected simultaneous-bounds proposal and eleven pending research/
admission decisions. It is review-only and grants no data-query allowance.
See the [review contract](../docs/b5_uncertainty_admission_contract.md).

`experiments/b5_generated_noisy_selection_v1.toml` binds the complete generated
paired selection grid and the adopted D4/D5 recipe. It enables generated
software checks only; uncertainty inference and real-data execution remain
disabled. See [noisy-selection documentation](../docs/matched_reference_noisy_selection.md).

`leakage/mimii_due_pump_development_v2.toml` defines the current development
permissions. Historical v1 configurations load under the same mandatory
protected-role boundary. `experiments/b5_development_preflight_v1.toml` binds
the prospective B5 source/configuration/environment inventory. See
[development access v2](../docs/development_access_policy_v2.md).

All experimental choices that can affect a result belong in versioned
configuration. Personal absolute paths, secrets, and machine-specific cache
locations do not.

The pending
`evaluation/b5_matched_reference_input_admission_v1.json` fixes a proposed
two-file administrative metadata stage, exact source pins, immutable outputs
and no-retry accounting. Its approved allowance is zero and real execution is
disabled. See [input admission](../docs/b5_matched_reference_input_admission.md).

Directory roles:

- `data/`: official source records and acquisition expectations;
- `preprocessing/`: waveform, windowing, resampling, and feature settings;
- `models/`: model and scoring parameters;
- `experiments/`: complete experiment compositions and seeds;
- `evaluation/`: metric, threshold, aggregation, and reporting conventions;
- `reproducibility/`: checkpoint inventories, runtime expectations, and replay
  scope;
- `splits/`: split-policy settings and frozen split identifiers.

`repository_policy.toml` is the executable Day 2 policy for what Git may
track. Configuration-specific rules are documented in
`docs/configuration_policy.md`.

Dataset acquisition configurations use TOML so the standard-library
`tomllib` parser can reproduce Day 3 without an unreviewed YAML dependency.
`data/mimii_due_pump.toml` pins the official content endpoint, published exact
byte size and checksum, local paths, storage floor, and bounded transfer
settings. Transport changes may address host reliability but may not weaken
the archive identity checks.

`data/mimii_due_pump_manifest.toml` controls the Day 4 raw-root, Day 3 receipt,
archive lineage, outputs, official filename pattern, allowed sections and
partitions, and SHA-256 chunk size. It deliberately has no audio-decoder,
split, preprocessing, or model settings.

`evaluation/synthetic_metrics_v1.toml` freezes the Day 11 binary-label,
score-direction, ROC/pAUC, threshold, histogram, and domain-reporting
conventions. It consumes only a committed synthetic fixture and cannot be
interpreted as a benchmark experiment configuration.

`models/handcrafted_ocsvm_v1.toml` freezes the Day 12 scaler, section-model,
score direction, recording aggregation, nine-candidate search, and normal-only
threshold policy. `experiments/day12_ocsvm_development_v1.toml` composes those
settings with the permitted split roles and separates ignored run artifacts
from deliberately curated recording scores and metrics.

`evaluation/day13_ocsvm_baseline_report_v1.toml` pins the accepted clean-run
commit and artifact hashes, fixes descriptive bins and representative-error
selection, and prohibits all data/model operations. It is an evidence-analysis
contract, not a new model experiment.

`models/statistical_sanity_v1.toml` prospectively fixes the Day 15 robust
energy and six-feature diagonal sanity scores. The energy method remains the
primary sanity baseline regardless of observed results; the second method is a
pre-declared diagnostic and cannot be promoted through post-hoc selection.
`experiments/day15_statistical_sanity_v1.toml` pins the frozen Day 12 cache and
Day 13 OCSVM evidence hashes, permits only the three source development roles,
and writes recording-level comparison artifacts without loading raw audio.

`models/shrinkage_mahalanobis_v1.toml` fixes Day 16's all-166-feature,
section-specific Ledoit-Wolf covariance estimator, training-only
standardization, squared Mahalanobis score and no-search policy.
`experiments/day16_mahalanobis_development_v1.toml` pins the Day 12 cache plus
Day 13 and Day 15 comparison hashes and prohibits every non-source-development
role. It contains no feature, PCA, shrinkage or contamination search.

`evaluation/day17_baseline_uncertainty_v1.toml` hash-pins the frozen B0/B1/B2
score and metric inputs and fixes a 5,000-replicate, recording-level paired
bootstrap stratified by role, section and class. It permits uncertainty
analysis only: no fitting, thresholding, model selection, audio, cache, target
or final access.

`models/dense_autoencoder_v1.toml` freezes B3's 166-64-16-64-166 dense
feature-autoencoder, training-only scaler, fixed 50-epoch Adam schedule, seeds
and reconstruction-MSE score. `experiments/day18_autoencoder_smoke_v1.toml`
hash-pins that model and permits only deterministic synthetic software
verification; it cannot load project data or calculate benchmark metrics.

`evaluation/day20_b3_failure_analysis_v1.toml` freezes retrospective B3 error
analysis over hash-pinned B1/B2/B3 source-development evidence. Exact B3 replay
is allowed only for per-feature residuals; model changes, selection, fault
claims and normal-validation/target/final access are prohibited.

`preprocessing/day21_logmel_cache_v1.toml` freezes the full 14,700-window
source-development 2D log-mel cache, float32 storage contract, exact input
hashes and three parity limits. It permits representation caching only; all
normalization, augmentation, training, selection and protected roles remain
disabled.

`models/compact_cnn_v1.toml` freezes B5's small depthwise-separable encoder,
training-normal per-mel normalization, normal-only section-identity objective,
128-dimensional embedding, fixed CPU schedule and section-conditional
Ledoit-Wolf score. `experiments/day22_compact_cnn_smoke_v1.toml` permits only
same-shape synthetic software verification and explicitly blocks the Day 21
cache, benchmark metrics, augmentation, threshold fitting and protected roles.
The associated CPU runtime is pinned in `requirements-day22-cnn-lock.txt`
without rewriting the historical Day 14 environment lock.

`experiments/day23_compact_cnn_development_v1.toml` composes that unchanged B5
contract with the hash-pinned Day 21 memory-mapped cache and lineage. It fixes
streaming normalization/training, permits only source-normal fitting and the
two source diagnostic roles, and reuses the calibration-normal threshold rule.
It contains no architecture, epoch, seed, score, augmentation, target, final
or edge selection.

`evaluation/day24_b5_uncertainty_failure_v1.toml` hash-pins the accepted
B1/B2/B3/B5 recording scores, metric tables and reports. It fixes 5,000 paired
role/section/label-stratified recording bootstraps, B5-minus-reference and
section intervals, and a failure audit at the unchanged Day 23 threshold. It
permits no fitting, selection, audio/cache loading or protected-role access.

`augmentation/day25_additive_noise_smoke_v1.toml` freezes a synthetic-only
software gate for linear-waveform RMS-SNR mixing, zero-mean noise preparation,
shared-gain clipping prevention, deterministic random-SNR draws and explicit
provenance restrictions. Its four candidate SNR values are software stress
values rather than the selected H1 policy. It cannot load dataset audio,
select an environmental source, train B5, calculate benchmark metrics or open
target/final roles.

`augmentation/day30_noise_pipeline_smoke_v1.toml` freezes a split-hash-pinned
synthetic-only pipeline check. It records SNR choices, augmentation
probability, source IDs/seeds, segment selection, immutable B5/features/split
identities, clean validation, separate derived evaluation conditions and
non-access to dataset audio or primary test data. Its settings validate
software behavior only; they are not selected H1 hyperparameters.

`experiments/day31_synthetic_augmented_b5_smoke_v1.toml` freezes a synthetic
integration check that connects the Day 30 SNR transform to the unchanged
Day 9 log-mel and B5 training/scoring implementations. It pins all three
configs, uses paired generated normal waveforms, clean validation and distinct
derived synthetic development-noise conditions. It prohibits dataset rows or
audio, DEMAND, target/final access, benchmark metrics and performance claims.

`data/demand_noise_source_v1.toml` freezes DEMAND version 1.0 official record
identity, the all-current-16-kHz-object selection rule, all 17 published object
sizes/MD5 values and unresolved official count/licence discrepancies. It
authorizes metadata verification only, not download, extraction, decoding,
channel choice, real augmentation, model work or protected-role access.

`data/demand_archive_roles_v1.toml` pins a deterministic, disjoint archive-
group assignment for the primary MIMII DUE augmentation study: 10 DEMAND
archive SHA-256 groups are reserved for source-training augmentation and 7 for
held-out noisy evaluation. It verifies the accepted audit-manifest SHA-256 and
the complete 17-group inventory without opening audio. The evaluation groups
must not be used for development or SNR/threshold/model selection; they are
reserved for the final frozen evaluation batch. Archive identity is not a
verified independent-environment label.

`experiments/due_demand_b5_augmentation_v1.toml` preregisters the first
MIMII DUE unaugmented-control versus DEMAND-augmented B5 comparison, pins all
input identities, and freezes paired seeds and the SNR schedule. Its
`run_enabled` and data-access flags remain false: the DUE adapter still needs
integration with the accepted DUE manifest and B5/log-mel training path, plus
end-to-end source-role tests, before any real-data training. The held-out
DEMAND archive groups are reserved for the frozen final evaluation batch.

`data/demand_noise_acquisition_v1.toml` composes the accepted Day 26 source
configuration and receipt by exact SHA-256. It freezes four concurrent
archive transfers, the 5 GiB storage reserve, safe ZIP path/CRC validation and
extracted-tree CRC/SHA verification for all 17 selected archives. It permits
archive acquisition and extraction only; waveform decoding, channel selection,
file admission, real augmentation, model work and protected-role access remain
disabled.
