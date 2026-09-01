# Day 27 review: DEMAND archive acquisition

## Outcome

All 17 prospectively selected DEMAND 16 kHz archives were acquired from their
frozen official content URLs. Their combined published and observed compressed
size is `1,767,129,401` bytes. Every archive passed published MD5 verification
and has a recorded local SHA-256.

Safe ZIP verification and non-overwriting extraction produced 272 supplied
files totaling `2,611,246,784` bytes. Every extracted relative path, size and
CRC reconciled with its ZIP member, and every extracted file has a SHA-256.
The aggregate extracted-tree identity is
`0d1413ecd7da94aeee8c70a7bc9c2689a66fe23317d20342814e5481dfa6af5b`.

## Evidence

- `configs/data/demand_noise_acquisition_v1.toml`
- `docs/noise_acquisition_protocol.md`
- `src/argus/data/noise_acquisition.py`
- `scripts/acquire_noise_archives.py`
- `tests/data/test_noise_acquisition.py`
- `data/manifests/demand_noise_acquisition_v1.json`

The final accepted receipt SHA-256 is
`3265757c0d1c88cadaf737d1ec9d529a4516103cd762b5b241ce12f0e5514d75`.

## Scope and next gate

Archive and extraction identity do not establish waveform facts. The files have
not been decoded; their sample rate, channel count, duration, amplitude,
readability, duplicates, semantic suitability and allowed augmentation role
remain unknown. No DEMAND audio is admitted to an experiment, and no pump
audio, model, metric, threshold, target/final role or robustness claim entered
this gate.

Day 27 is accepted after an unchanged replay from committed builder
`1d355d79733d9b740186ce25cedb4688a83137ad`. All five builders matched,
no unexpected dirty path entered the run and the unrelated `LICENSE` change
remained excluded. Day 28 may now audit actual audio properties and create a
governed, non-leaking candidate manifest.
