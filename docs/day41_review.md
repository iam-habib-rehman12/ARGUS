# Day 41 review — Common source-development baseline comparison

- Date: 2026-12-03 (Asia/Karachi)
- Gate: comparison reproduced from committed code; supervisor sequencing approval subsequently reported by Habib
- Issue: `ARGUS-044`
- Analysis: `day41-source-baseline-comparison-v1`

## Question → experiment → evidence → conclusion

**Question.** How do the existing Argus methods compare when their frozen
scores are evaluated on the exact same clean source-development panel?

**Experiment.** Recomputed metrics from the hash-pinned B0–B3 exports and
the completed December B5 report, using only clean `model_selection_source`
scores. Seven variants matched all 120 identities, including each recording's
section and label. Parent SHA-256 values also matched where the export carried
them. B1's frozen export carries recording IDs without parent hashes. Each
section has 20 normal and 20 anomalous recordings. Each score represents five
windows. Threshold receipts identify the same 60 source calibration normals
and the same conservative 0.10 FPR calibration rule. The analysis used the
published thresholds. Metrics were computed within each section and averaged
equally. B5 averages its three fixed seeds, and each historical row represents
one fitted method. The per-seed and per-section results are in the report.

**Evidence.** Committed builder `0d87ffce6481e38fddefa1bb2aaff6858355b432`
reproduced the aggregate JSON byte for byte from the saved scores. The
operating-point columns describe the fixed source-development panel.

| Method | Macro ROC-AUC | Macro standardized pAUC@0.10 | Observed FPR | Recall | Section 00 pAUC | Section 01 pAUC | Section 02 pAUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 energy deviation | 0.5100 | 0.5482 | 6.67% | 15.00% | 0.6316 | 0.4868 | 0.5263 |
| B0 six-feature distance | 0.6267 | 0.5658 | 10.00% | 26.67% | 0.6579 | 0.5132 | 0.5263 |
| B1 handcrafted OCSVM | 0.5925 | 0.5833 | 3.33% | 23.33% | 0.6579 | 0.5526 | 0.5395 |
| B2 shrinkage Mahalanobis | 0.6392 | 0.5570 | 8.33% | 18.33% | 0.5789 | 0.5395 | 0.5526 |
| B3 dense autoencoder | 0.6258 | 0.5439 | 8.33% | 15.00% | 0.5658 | 0.5526 | 0.5132 |
| B5 clean-trained | 0.6475 | 0.5819 | 15.56% | 36.11% | 0.6447 | 0.5789 | 0.5219 |
| B5 noise-trained | 0.6706 | 0.5673 | 15.00% | 35.56% | 0.5614 | 0.6053 | 0.5351 |

**Conclusion.** B1 is the low-FPR comparator. B2 has the highest macro
ROC-AUC among the historical B0–B3 rows. B5 has higher clean recall at its
frozen thresholds and more clean false positives. The noise-trained arm has the
highest macro ROC-AUC and lower clean pAUC than the clean-trained arm, with the
largest clean pAUC loss in section `00`. Retain both B5 arms and the classical
comparators for the next protocol decision. The protected final partitions
remain unopened by this analysis.

## Acceptance checks

- [x] All saved score, threshold and B5 receipt bindings passed exact SHA-256 checks.
- [x] Every included score matched the common clean source-selection panel; no fitting was performed.
- [x] Clean committed replay reproduced the summary artifact byte for byte.
- [x] Repository layout, Git candidate paths and configuration checks passed in the clean checkout.
- [x] The 39 focused tests passed in the clean checkout.
- [ ] Full repository suite and independent model reproduction remain pending.
- [x] The reported supervisor sequencing decision is recorded separately.

## Final committed-run artifact identities

| Artifact | SHA-256 |
|---|---|
| [Day 41 configuration](../configs/evaluation/day41_source_baseline_comparison_v1.toml) | `717b75e7882507e7c4c0ba88cf4bc7bc81d43c24e0772dde1d32b523505b272d` |
| [Common-panel report](../results/experiments/day41_source_baseline_comparison_v1/report.json) | `c53fd7acde16e4a65b06368da61229608245fb7f2a1d03ad40b95940df83ca3c` |
| December B5 score report | `eb155608aeaf05b839f32fedb8ec8a78940861c5131935a09b01238bc2f81394` |
| December B5 fit freeze | `d71c7efcc93166632dee7dd62b95e7798fcbb6817ebd3c6847aa130aca28a1e0` |

## Interpretation limits and next gate

These are descriptive point estimates on reused development recordings.
Physical session grouping remains unknown. The replay reproduces the
aggregate calculation from saved outputs. It supplies neither model-training
reproduction nor independent replication. The repository policy check was
scoped to layout, Git candidate paths and `configs/`; manifest and split
contents were outside this check. No waveform, feature-cache, checkpoint
bundle or protected partition was opened.

**B4 feasibility.** Google's published YAMNet v1 is a suitable pretrained
candidate to investigate. Its official interface consumes mono 16 kHz
waveform samples and returns 1,024-dimensional embeddings. The current
Argus B4 configuration is a reduced random-weight topology control and
requires a separate adapter for the official model. TensorFlow is absent
from the current project environment. A bounded B4 pilot would first pin the
selected model artifact, license, SHA-256 and runtime, then verify the
interface on generated audio. This check identified the published model;
its weights and local runtime have yet to be verified. [Google model release](https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1) · [TensorFlow model card and weights](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)

The [supervisor decision brief](audits/day41_baseline_and_target_sequence_v1/decision_request.md)
proposes a bounded source-only ablation and a written disposition for the
first target measurement. At the close of the baseline calculation, that
decision was pending. Habib subsequently reported that the supervisor
approved one source-only Model P ablation before the first target
measurement at Gate 6. The [reported decision](audits/day41_baseline_and_target_sequence_v1/decision_record.json)
and [prospective Model P protocol](model_p_compactness_source_v1.md) record
the sequence and the remaining research and execution decisions.

To regenerate the JSON from the repository root with the locked development
environment and the pinned B5 outputs available, run the following command.

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/compare_day41_source_baselines.py
```
