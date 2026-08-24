# Day 21 review — full source-development 2D log-mel cache

- Date: 2026-08-24 (Asia/Karachi)
- Gate: accepted after committed-builder rerun
- Issue: `ARGUS-027`
- Cache: `day21-logmel-cache-v1`

## Question → experiment → evidence → conclusion

**Question.** Can every already approved source-development window be stored as
a deterministic, traceable 2D log-mel tensor before any CNN is designed or
trained?

**Experiment.** Day 21 hash-checked the accepted Day 9 transform, waveform and
leakage policies, split and audit evidence, and Day 12 feature cache. It then
decoded exactly the same 2,940 permitted recordings, retained their existing
five non-overlapping two-second windows, calculated `198 x 64` log-mel matrices
in float64, and stored them locally as little-endian float32 in one
memory-mappable `.npy` file.

For every window, the 64 log-mel means and 64 population standard deviations
were compared with the frozen Day 12 summary cache. Thirty deterministic
first-window samples spanning every available role/section/condition stratum
were also compared with the complete Day 9 implementation. The complete build
was run twice.

**Evidence.** Both builds produced these exact local artifact identities:

| Artifact | Shape/rows | Bytes | SHA-256 |
|---|---:|---:|---|
| `logmel_float32.npy` | `14700 x 198 x 64` | 745,113,728 | `104e3edabeabe42874c5183f2f092a702d0869c61d10c754dd164710b14773ad` |
| `lineage.csv` | 14,700 | 5,758,820 | `69e8b40c99b9431712f8fc967f6849cc2a62b3de748702f2a2b9937716a1267d` |

All 14,700 summary comparisons had exactly zero error. All 30 complete Day 9
reference comparisons also had exactly zero error. The maximum float32
round-trip error was `3.8097525e-06`, below the frozen `1e-05` tolerance. The
stored cache contains no non-finite value and can be opened with memory
mapping. Its observed range is approximately `-70.4340` to `5.8483` dB under
the frozen absolute-power convention.

Role and lineage evidence remained exact:

| Role | Recordings | Windows |
|---|---:|---:|
| Model training, source normal | 2,700 | 13,500 |
| Model selection, source | 120 | 600 |
| Threshold calibration, source | 120 | 600 |

Each section contributes 4,900 windows. The derivative leakage guard accepted
14,700 unique tensor artifacts with 2,940 unique parents. No final-test parent
was present.

**Conclusion.** The existing source-development audio can be represented as a
full time-frequency cache without numerical or lineage disagreement with the
accepted pipeline. This removes representation construction and storage as
uncontrolled variables for the next model gate. It does not show that any CNN,
metric-learning loss, augmentation or domain-generalisation method works.

## Acceptance checks

- [x] every frozen input hash passed before audio access;
- [x] exactly 2,940 permitted recordings and 14,700 windows were retained;
- [x] every tensor is `198 x 64`, finite and linked to one parent recording;
- [x] all-window Day 12 summary parity error is zero;
- [x] 30 complete Day 9 reference parity errors are zero;
- [x] float32 storage error is below the frozen tolerance;
- [x] cache and lineage identities reproduced across two full builds;
- [x] memory-mapped read-back and independent hash verification passed;
- [x] no normalization, augmentation, model, threshold or score was fitted;
- [x] normal-validation, target and final roles remained inaccessible;
- [x] committed-builder rerun, final report identity, full tests and repository policy pass.

The accepted report SHA-256 is
`acd9ac50e54a93db54f250200094ca209067b0fc4f95d5c7830d4502740d6069`.
It was generated from builder commit
`6468b565080aa8e4243f1d62d0a20da7f8de437e`; all four builders matched that
commit, no unexpected dirty path entered the run, and the unrelated user
`LICENSE` modification remained excluded.

## Storage and recovery

The cache and lineage CSV are generated local artifacts under
`outputs/representations/day21_logmel_cache_v1/` and are intentionally ignored
by Git. The repository retains the builder, configuration and hashes needed to
verify or rebuild them from the governed raw dataset. Deleting this local
directory does not lose research conclusions, but rebuilding requires the
verified dataset and takes another complete extraction run.

## Next gate

After committed-builder acceptance, define one compact 2D CNN software gate
using this cache. The architecture, normalization fit role, loss, seed,
training schedule and anomaly score must be frozen before dataset metrics are
examined. Noise augmentation, ArcFace, DANN, target access, edge conversion and
dashboard work remain later experiments.
