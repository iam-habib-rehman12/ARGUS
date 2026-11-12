# Reproducible command-line entry points

Project scripts will be added only when their corresponding protocol is
defined and tested:

- `check_repository.py` on Day 2;
- `download_dataset.py` on Day 3 (resumable download, checksum verification,
  safe ZIP extraction, and portable receipt);
- `build_manifest.py` on Day 4;
- `audit_audio.py` on Day 5;
- `build_split.py` on Day 6;
- `check_leakage.py` on Day 7;
- `validate_waveforms.py` on Day 8;
- `extract_features.py` on Day 9;
- `generate_visual_sanity.py` on Day 10;
- `evaluate_synthetic.py` on Day 11;
- `run_ocsvm_baseline.py` on Day 12;
- `run_experiment.py` after the preprocessing and evaluation gates pass.

Scripts must accept versioned configuration rather than relying on personal
absolute paths. Commands that consume data must emit provenance and fail
closed when an integrity or leakage check fails.

Day 3 acquisition command:

```powershell
python scripts/download_dataset.py
```

The script uses `configs/data/mimii_due_pump.toml`, acquires a single-writer
lock, accepts only the published byte size and MD5, calculates SHA-256,
validates ZIP safety and CRCs, extracts through staging, and writes a portable
archive-level receipt. Use `--transport` only for a documented host-specific
fallback; every transport passes the same integrity gates.

Current Day 4 manifest command:

```powershell
python scripts/build_manifest.py
```

The manifest command hashes every extracted file without decoding audio,
reconciles the Day 3 receipt, validates official core filename fields, and
writes canonical CSV plus portable metadata atomically. Its output is not an
experimental split.

Day 5 decoded-audio audit command:

```powershell
python scripts/audit_audio.py
```

Day 6 recording-role command:

```powershell
python scripts/build_split.py
```

The split command joins the frozen manifest and audit, checks their identities,
assigns whole recordings according to the versioned protocol, and publishes a
canonical CSV plus provenance metadata. It does not window audio, extract
features, calculate scores, or train a model.

Day 7 leakage-guard command:

```powershell
python scripts/check_leakage.py
```

The guard independently revalidates the split and publishes a deterministic
machine-readable report. Its library functions must later validate real
windows, caches, operation inputs, and experiment records before those
artifacts can count as evidence.

Day 8 waveform smoke command:

```powershell
python scripts/validate_waveforms.py
```

The command hash-checks six deterministic source-normal training recordings,
decodes them with the reviewed PCM policy, and writes metadata-only window
identities. It does not commit waveform samples, extract features, fit any
statistics, or access final data.

Day 9 feature smoke command:

```powershell
python scripts/extract_features.py
```

The command revalidates the Day 8 windows and their parent recordings, then
writes one 166-value deterministic feature row per window. It does not fit
dataset normalization, cache frame matrices, calculate anomaly scores, train a
model, create plots, or access final data.

Day 10 visual-sanity command:

```powershell
python scripts/generate_visual_sanity.py
```

The command selects one typical-energy approved training window per section,
revalidates its full lineage and renders fixed-axis waveform, spectrum and
log-mel PNGs alongside a 1 kHz known-answer reference. PNGs remain ignored;
portable selection and hash evidence is committed. Human inspection findings
are recorded separately because the renderer cannot certify itself.

Day 11 evaluation known-answer command:

```powershell
python scripts/evaluate_synthetic.py
```

The command validates synthetic calibration and evaluation scores, fits a
normal-only threshold, and writes deterministic ROC-AUC, pAUC, fixed-threshold,
distribution, domain and section-domain evidence. It loads no benchmark data,
trains no model and accesses no final-test score.

Day 12 development baseline command:

```powershell
python scripts/run_ocsvm_baseline.py --rebuild-features
```

The first run verifies and extracts only the normal-fit, model-selection, and
threshold-calibration roles, then searches nine section-specific OCSVM
settings and fits a normal-only recording threshold. Later reruns may omit
`--rebuild-features` only when the cache's code/configuration/data hashes pass.
Target-adaptation and final-test roles fail closed.

Day 13 frozen baseline report command:

```powershell
python scripts/report_ocsvm_baseline.py
```

The command verifies the clean-run report, score table, feature-cache identity,
Git commit and scope guards. It independently refits only the already frozen
normal calibration threshold for reconciliation, recomputes development
metrics, and writes section metrics, score distributions, representative
errors and an SVG. It cannot load audio/features, train a model, expand the
grid, or access any final/target role.

Day 14 reproducibility checkpoint command:

```powershell
python scripts/run_reproducibility_checkpoint.py
```

The command runs the full tests and repository policy, verifies the clean
replay receipt, hashes 23 tracked and two required local artifacts, reconciles
the Python/package locks, checks the pushed baseline commit's Git ancestry, and
writes a portable checkpoint report. It does not redownload data, create a new
split, select a new model/threshold, or access target/final roles.

Day 15 statistical sanity command:

```powershell
python scripts/run_statistical_sanity.py
```

The command hash-checks the frozen Day 12 development cache, fits section-wise
normal references for the pre-declared robust energy and six-feature diagonal
scores, averages five window scores per recording, fits each operating
threshold from calibration-normal recordings only, and compares descriptive
development metrics with the unchanged Day 13 OCSVM table. It cannot load raw
audio, select between methods, tune a feature set, or access normal-validation,
target-adaptation or final roles.

Day 16 shrinkage Mahalanobis command:

```powershell
python scripts/run_mahalanobis_baseline.py
```

The command hash-checks the frozen feature cache, fits training-only
section-specific standardizers and Ledoit-Wolf covariance estimators over all
166 features, calculates squared Mahalanobis recording scores, fits a
calibration-normal threshold and compares with hash-pinned Day 13–15 metrics.
It performs no feature/hyperparameter search and cannot access raw,
normal-validation, target-adaptation or final data.

Day 17 paired baseline uncertainty command:

```powershell
python scripts/compare_baseline_uncertainty.py
```

Day 24 B5 paired uncertainty and fixed-threshold failure audit:

```powershell
python scripts/analyze_compact_cnn_uncertainty.py
```

The command hash-checks and exactly aligns frozen B0/B1/B2 recording scores,
reconciles their point estimates with published metric tables, and runs the
fixed paired role/section/class-stratified recording bootstrap. It performs no
model, feature or threshold fitting and cannot load audio, feature caches,
target or final data.

Day 25 additive-noise software gate:

```powershell
python scripts/validate_noise_augmentation.py
```

The command generates only deterministic synthetic tones and white noise,
mixes four candidate SNR levels twice, checks achieved RMS SNR and shared-gain
clipping prevention, and records exact identities. It does not select a real
noise source or final H1 policy and cannot load dataset audio/cache, train a
model, calculate MIMII metrics or access target/final roles.

Day 30 split-safe SNR pipeline software gate:

```powershell
python scripts/validate_noise_pipeline.py
```

This command hashes the frozen split/model/features and leakage receipt, then
uses only generated clean fixtures and independent synthetic noise banks to
exercise seeded training-only SNR mixing, clean validation, separate derived
development-evaluation conditions and per-sample provenance. It does not load
MIMII/DEMAND/external audio, train B5, fit a threshold, calculate benchmark
metrics or access the primary test set. Its Gaussian draws are not unseen
acoustic domains or robustness evidence.

Day 31 SNR-to-B5 synthetic integration check:

```powershell
python scripts/validate_augmented_b5_smoke.py
```

This composes Day 30's deterministic augmentation with the frozen Day 9
log-mel transform and unchanged B5 training/scoring code using only generated
three-section waveforms. It compares paired clean and augmented training
fixtures with the same synthetic parents, training seed, architecture,
features and schedule. Clean synthetic validation stays untouched, and noisy
development conditions are separately derived. It writes synthetic provenance
and a software-integration report only; no MIMII/DEMAND audio, dataset AUC,
pAUC, threshold or false-alarm result is produced. Synthetic scores are not
evidence of augmentation benefit or real-world noise robustness.

Day 26 official noise-source metadata gate:

```powershell
python scripts/verify_noise_source.py
```

The command queries only the official DEMAND Zenodo API, verifies record and
creator identity, the complete current 16 kHz archive inventory, published
sizes/MD5 values and retained official count/licence discrepancies, then writes
a portable receipt. It does not download documentation or audio, extract or
decode archives, select channels, augment data, train a model, calculate MIMII
metrics or access target/final roles.

Day 27 DEMAND archive-acquisition gate:

```powershell
python scripts/acquire_noise_archives.py
```

The command hash-checks the accepted Day 26 governance receipt, downloads or
re-verifies all 17 frozen official archives, verifies published MD5 plus local
SHA-256 values, rejects unsafe ZIP paths/CRC failures, safely extracts each
archive and fingerprints every extracted file by path, CRC and SHA-256. It
does not decode waveforms, select a channel, create an admitted noise manifest,
augment pump audio, train a model, calculate MIMII metrics or access
target/final roles.

Day 18 autoencoder software-gate command:

```powershell
python scripts/validate_autoencoder.py
```

The command generates only the frozen synthetic fixture, fits the fixed dense
autoencoder twice, fingerprints every learned array and checks exact repeated
scores. It cannot load a dataset manifest, audio, feature cache, threshold,
target or final role, and its synthetic ROC-AUC is not benchmark performance.

Day 19 dense autoencoder development command:

```powershell
python scripts/run_autoencoder_baseline.py
```

The command verifies all frozen input hashes, fits one unchanged Day 18 dense
autoencoder per section using source-normal training windows only, scores the
two approved source-development roles, fits one calibration-normal threshold
and compares descriptively with frozen B1/B2. It saves fingerprints rather than
model objects and cannot access raw audio, normal-validation, target or final
roles.

Day 20 frozen B3 failure-analysis command:

```powershell
python scripts/analyze_autoencoder_failures.py
```

The command hash-checks and aligns frozen B1/B2/B3 source-development scores,
replays exact B3 fingerprints solely for feature residuals, retains all fixed-
threshold errors and runs the fixed paired recording bootstrap. It cannot
change B3, fit a threshold, select a method, infer fault types, load raw audio
or access normal-validation, target or final roles.

Day 21 full log-mel cache commands:

```powershell
python scripts/build_logmel_cache.py
python scripts/build_logmel_cache.py --verify-existing
```

The first command hash-checks every frozen source, rebuilds the complete local
`198 x 64` float32 cache and lineage table, and runs all-window plus sampled
complete-pipeline parity checks. The second verifies the existing cache by
hash and memory-mapped read-back without decoding audio. Neither command fits
normalization, augmentation, a model, a threshold or anomaly scores.

Synthetic matched-reference B5 comparison:

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_comparison_smoke.py
```

This command generates three separate fixture cohorts, rejects pairwise
recording overlap before fitting, fits each untrained encoder's clean reference
and normal-only threshold, then prints paired synthetic selection scores and
window lineage as JSON. It reads source configuration only and accepts no
dataset or checkpoint argument. See the
[comparison smoke documentation](../docs/matched_reference_comparison_smoke.md)
for the pinned environment, scope and observed verification.

Synthetic B5 paired training parity:

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_training_parity.py
```

This trains generated fixtures with each of the three existing paired seeds,
comparing the clean-cache path with an identity epoch-feature hook. It requires
identical trained models, loss curves, clean references, thresholds and paired
selection scores and prints their provenance as JSON. Real-data access and
augmentation remain disabled. See the
[training parity documentation](../docs/matched_reference_training_parity.md)
for scope, pinned dependencies and verification.

Generated waveform B5 augmentation bridge:

```powershell
& .\.venv-recovery\Scripts\python.exe -B scripts/run_matched_reference_augmentation_smoke.py
```

This generates WAV fixtures in memory, verifies parent byte/sample lineage,
trains paired clean/augmented arms with three fixed seeds, and fits each own
reference on the same clean training windows. It prints synthetic receipts only;
real-data and noisy-selection execution remain disabled. See the
[bridge documentation](../docs/matched_reference_augmentation_bridge.md) for the
test command, thread settings and interpretation limits.

Repository acceptance remains:

```powershell
python scripts/check_repository.py
python -m unittest discover -s tests -v
```
