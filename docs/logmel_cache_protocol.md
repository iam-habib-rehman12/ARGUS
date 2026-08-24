# Day 21 full 2D log-mel cache protocol

## Question

Can the already approved source-development windows be converted into a full,
deterministic and lineage-safe 2D log-mel representation before any CNN is
designed or trained?

Day 21 validates a representation artifact. It is not a model experiment and
cannot produce an anomaly-detection performance claim.

## Frozen scope

The cache contains exactly the same 2,940 recordings and 14,700 two-second
windows as the accepted Day 12 feature cache. The only permitted roles are
`model_train_source_normal`, `model_selection_source`, and
`threshold_calibration_source`. Training-role rows must be source-domain normal
recordings. Normal-validation, target-adaptation and both final-test roles are
prohibited before audio access.

Every source configuration, split, audit and Day 12 cache is hash-pinned. Each
cache row inherits the parent file identity, byte hash, recording lineage,
role, access class, section, domain, condition and window index. Windows from a
recording remain contiguous and never cross parent boundaries.

## Representation and storage

The numerical transform is the accepted Day 9 front end: 16 kHz input,
400-sample periodic Hann analysis window, 160-sample hop, 1,024-point FFT,
non-centred/no-padding framing, window-energy-normalised power, 64 peak-one HTK
mel filters and absolute `10*log10` power with a `1e-10` floor. A two-second
window therefore produces a `198 x 64` time-frames-by-mel-bands matrix.

Calculations remain float64. The local cache uses little-endian float32 in an
uncompressed NumPy `.npy` file so it can be memory-mapped without loading the
whole cache into RAM. No normalization statistics are fit. The large cache and
lineage table remain ignored local artifacts; the repository retains their
hashes, shape, dtype, counts and validation evidence.

## Acceptance checks

1. Source hashes and the accepted Day 12 cache identity must match.
2. Exactly 14,700 rows, 2,940 parents, five windows per parent and 4,900
   windows per section must be present.
3. All row identities and roles must reconcile with the frozen split and pass
   the derivative leakage guard.
4. Every float64 log-mel matrix must reproduce the first 128 Day 12 summary
   features (64 means and 64 population standard deviations) within `1e-9`.
5. Thirty deterministic stratum samples must reproduce the complete Day 9
   implementation within `1e-12`.
6. Float32 read-back error must remain at or below `1e-5`; cache shape, dtype,
   finite values, byte size and SHA-256 must be recorded.
7. A second unchanged build must reproduce the cache, lineage and report
   evidence. A committed-builder rerun is required before final acceptance.

## Prohibited interpretation

This cache does not show that a CNN, metric-learning loss, ArcFace, DANN or any
augmentation works. It does not authorize choosing a backbone, fitting a
normalizer from validation data, or opening target/final roles. The next model
protocol may use this artifact only after Day 21 is accepted.
