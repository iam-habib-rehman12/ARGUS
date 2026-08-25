# Day 25 review — deterministic additive-noise software gate

- Date: 2026-08-25 (Asia/Karachi)
- Gate: complete, pending unchanged committed-builder replay
- Issue: `ARGUS-031`
- Experiment: `day25-additive-noise-synthetic-smoke-v1`

## Question → experiment → evidence → conclusion

**Question.** Can one additive-noise primitive achieve requested RMS SNRs
deterministically and prevent clipping before any real noise source, model
training or benchmark comparison is authorized?

**Experiment.** Day 25 froze linear-waveform mixing, zero-mean noise
preparation, the standard amplitude-RMS SNR relation and shared post-mix gain
with a `0.99` peak limit. A deterministic 32,000-sample two-tone signal and
Gaussian white-noise test signal were generated twice. Each fixture was mixed
at candidate software stress levels `-6`, `0`, `6` and `12` dB, and a separate
16-value uniform random-SNR schedule on `[-6, 12)` was generated twice from a
fixed local PCG64 seed.

These candidate values are not the final H1 policy. The environmental source,
licence, version and checksum remain explicitly unknown, so no real dataset
augmentation is authorized.

**Evidence.** Both generated fixtures, all component arrays, all mixtures and
both random-SNR schedules repeated exactly. The maximum absolute difference
between requested and achieved SNR was `0.000000009704` dB, below the frozen
`0.00001` dB tolerance. Every mixture was finite and remained at or below the
`0.99` peak limit. All four cases exercised a common post-mix gain; because
the same gain is applied to the clean and noise components, their SNR is
preserved.

Negative tests reject wrong dimensions, unequal lengths, silent clean/noise,
non-finite or out-of-range waveforms, invalid SNR/peak settings and
configuration changes that open dataset or protected-role access.

**Conclusion.** The additive-noise software primitive is deterministic,
numerically controlled and ready for a later governed noise-source experiment.
This is not evidence that B5 is noise robust. Synthetic white noise is neither
factory ambience nor a machine anomaly, and no B5 training or MIMII score was
calculated.

## Acceptance checks

- [x] mixing equation, waveform domain, mean removal and peak policy are frozen;
- [x] synthetic clean/noise fixtures reproduce exact float32 identities;
- [x] all four candidate SNR levels are exercised and retained;
- [x] maximum SNR error is below `0.00001` dB;
- [x] repeated mixes and random-SNR schedules are byte-identical;
- [x] all outputs are finite and peak-limited;
- [x] shared-gain clipping prevention is exercised without changing SNR;
- [x] invalid input and protected-scope mutations fail closed;
- [x] no environmental-noise source or final H1 policy is invented;
- [x] no real audio augmentation, model training, metric or protected access occurs;
- [x] no robustness, DG, fault-type or edge claim is made;
- [ ] unchanged committed-builder replay reproduces the measurement identity;
- [ ] complete tests and repository policy pass after the committed replay.

## Pre-commit artifact identities

| Artifact | SHA-256 |
|---|---|
| `mix_measurements.csv` | `d883fa9793be71b729d0300ad39347a4da13724f6f83059afedf8ed9317320f6` |
| `report.json` | `c7eb7f51942d4304965fabab1f5b6fd6203a619046e9ffee46866e64a72d6f03` |

## Interpretation limits and next gate

Day 25 does not establish environmental-noise realism, model effectiveness,
clean-versus-noisy performance, source-target transfer, a selected SNR range,
false-alarm behaviour or edge feasibility. The next gate is to admit a noise
source only after its provenance, licence/permission, version/session,
checksums, audio audit and split isolation are verified. Only then may a
prospective B5-versus-augmented-B5 experiment be designed.
