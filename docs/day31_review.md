# Day 31 review — synthetic SNR-to-B5 integration

- Date: 2026-10-03 (Asia/Karachi)
- Gate: accepted after unchanged replay from committed builder `277681d`
- Issue: `ARGUS-037`
- Experiment: `day31-synthetic-augmented-b5-integration-smoke-v1`

## Question → experiment → evidence → conclusion

**Question.** Can Day 30's SNR-controlled augmentation compose with the frozen
Day 9 log-mel front end and unchanged B5 training/embedding/scoring code in
paired clean-training and augmented-training conditions, without changing
parents, labels, seed, model or schedule?

**Experiment.** The harness generated 72 two-second normal waveform fixtures
(24 per artificial section), passed the exact same ordered parents through
clean and Day 30 SNR augmentation (`p=0.5`, choices `-6, 0, 6, 12 dB`),
computed frozen Day 9 `198 x 64` log-mel features and trained B5 twice with
the same 45,131-parameter architecture, seed `22082026`, 12 epochs and
synthetic-only batch-size override 12. The batch-size override matches the
accepted Day 22 smoke execution mode; it does not replace or alter the
prospective dataset training settings. Six separate generated normal
validation examples remained clean and deterministic. Nine generated
development examples were evaluated both clean and in four separately
derived synthetic noise conditions. Training and evaluation noise banks had
distinct seeds and identities.

During fixture development, the first 24-parent version produced only chance-
level section-classification accuracy in both conditions. That was treated as
a fixture sanity failure, not an augmentation finding. The fixture was
expanded to 24 examples per section and uses deliberately separated mel-band
centers. In the final smoke, both paired B5 runs reached 1.0 synthetic
section-classification accuracy and finite 12-epoch loss/gradients. This is a
software known-answer check on artificial tones—not machine anomaly accuracy,
ROC-AUC, pAUC, or evidence that augmentation helps.

**Evidence.** The generated provenance has 180 rows: 72 clean training views,
72 paired augmented-condition views (28 actually mixed; 44 deterministically
left clean by the probability draw), and 36 separately derived development
noise examples. No validation audio is augmented. The maximum measured SNR
error is `5.4e-9 dB`, below the frozen `1e-5 dB` tolerance. Focused tests
verify the role/claim guard and the complete integration run.

Report SHA-256: `4908b4b053bbe0cfb6fb89a4fa0ac77bab4bc0764a9bf4362301d4ceb57e3376`.
Provenance CSV SHA-256: `2f76f2f8bf205c0e43bfbfa0c8e414088baa4803c376ac56244a7300bd6e0b41`.

**Conclusion.** The composition path executes with paired synthetic parents,
unchanged Day 9/B5 identities and deterministic provenance. An unchanged replay
from committed builder `277681d` on Python 3.12.14 reproduced the report and
provenance hashes below exactly. This remains a synthetic-only software
integration result. It did not load dataset manifests or audio, DEMAND, any
external noise, target adaptation, or primary test data. It did not calculate
dataset metrics, fit a threshold, or make an efficacy or robustness claim. The
original split file is only integrity-hash-checked by the inherited Day 30
configuration; its rows and audio are not loaded or modified. The real-data
experiment remains blocked by unknown source recording/session lineage unless
that limitation is resolved or a conservative isolation rule is formally
adopted.

## Acceptance checks

- [x] Day 30 augmentation, Day 9 feature and B5 model config hashes verified.
- [x] Same generated training parents and section labels used by both conditions.
- [x] Same B5 architecture, feature config, seed and fixed 12-epoch smoke schedule.
- [x] Train-only SNR mixing has per-parent, source, SNR, seed and segment provenance.
- [x] Clean validation was regenerated exactly and never passed to augmentation.
- [x] Clean development arrays stayed separate from derived noisy conditions.
- [x] Both B5 paths produced finite training and scoring outputs.
- [x] No dataset audio, DEMAND, benchmark metric, threshold or primary test entered the run.
- [x] No improvement, real-noise robustness or domain-generalisation claim is made.
- [x] An unchanged pre-commit replay reproduced report and provenance identities exactly.
- [x] Full repository tests and data-governance policy check passed after the final Day 31 code/config edits.
- [x] Unchanged replay from committed builder `277681d` reproduced report SHA-256 `4908b4b053bbe0cfb6fb89a4fa0ac77bab4bc0764a9bf4362301d4ceb57e3376` and provenance SHA-256 `2f76f2f8bf205c0e43bfbfa0c8e414088baa4803c376ac56244a7300bd6e0b41` exactly.

## Files

- `configs/experiments/day31_synthetic_augmented_b5_smoke_v1.toml`
- `src/argus/audio/augmented_b5_smoke.py`
- `scripts/validate_augmented_b5_smoke.py`
- `tests/audio/test_augmented_b5_smoke.py`
- `results/checkpoints/day31_synthetic_augmented_b5_v1/report.json`
- `results/checkpoints/day31_synthetic_augmented_b5_v1/provenance.csv`

No hardware, dashboard or manual dataset operation was needed for this gate.
