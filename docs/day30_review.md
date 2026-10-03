# Day 30 review — synthetic SNR augmentation pipeline

## Outcome

Day 30 implemented and smoke-tested the config-driven augmentation pipeline
using generated signals only. It pinned the existing split CSV, split metadata,
leakage receipt, B5 model configuration and Day 9 feature configuration by
SHA-256. It did not read MIMII waveform data, DEMAND, any external noise
source, log-mel cache, validation audio, target audio or primary-test audio.

The synthetic comparison manifest contains paired clean and augmented
training views of the same eight synthetic parents. Four were mixed in the
fixed run; four remained clean because the configured augmentation probability
was `0.5`. All four realized mixes used seeded contiguous noise crops and
achieved their requested SNR within `1.7e-8 dB`, below the `1e-5 dB` limit.
Two validation fixtures stayed clean. Eight separate synthetic derived
development-evaluation conditions cover `-6, 0, 6, 12 dB`; the clean source
arrays were unchanged. Train and evaluation noise were generated from
different source IDs and seeds.

No model was trained and no ROC-AUC, pAUC, threshold result or false-alarm
rate was calculated. False alarms/hour is deferred until there is a defined
continuous exposure timeline and alarm-event/cooldown rule. Synthetic white
noise results are software verification only, not evidence of model
improvement, industrial-noise robustness or domain generalisation.

The immutable split leakage receipt passes recording-ID and exact-byte
identity exclusivity, but explicitly states that parent recording/session
lineage is unknown and cannot be proven disjoint; sections are not verified
physical-machine IDs. Therefore a major real-data experiment remains gated on
resolving or conservatively bounding those limitations. DEMAND is frozen as a
pending optional noise-source candidate and does not block continued synthetic
pipeline work.

## Evidence

- `configs/augmentation/day30_noise_pipeline_smoke_v1.toml`
- `src/argus/audio/augmentation_pipeline.py`
- `scripts/validate_noise_pipeline.py`
- `tests/audio/test_augmentation_pipeline.py`
- `docs/noise_augmentation_experiment_protocol.md`
- `results/checkpoints/day30_noise_pipeline_smoke_v1/provenance.csv`
- `results/checkpoints/day30_noise_pipeline_smoke_v1/report.json`

Report SHA-256: `adb840a2e4823d772f1399509588d79cf526e41d0a072d3a00e94bdbc10b2e24`.
Provenance CSV SHA-256: `112e7fe608951857d770c2bbb0b98fc3dd0ca8e50e872e8116665f61a36675e4`.
The unchanged builder replayed from commit
`f93205922d94fc0f9e0c812dd67c008d601d962e` reproduced both hashes exactly.
At replay time, the only worktree change was the unrelated pre-existing
`LICENSE` edit; no builder path was dirty. This acceptance record was updated
after the replay and remains uncommitted.

Day 30 is accepted as synthetic software-pipeline validation only. No
dataset/model result is claimed.
