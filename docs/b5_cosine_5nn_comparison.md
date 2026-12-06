# B5 cosine nearest-neighbor comparison

Test one scoring change on the three frozen clean B5 seed states. The control uses the existing section-wise shrinkage Mahalanobis score. The proposed scorer estimates how far each two-second query window is from normal training windows in the same pump section. It keeps the closest window per recording, then averages the five closest recording distances. Both arms reuse the same embeddings and five-window mean aggregation. [Configuration](../configs/experiments/b5_cosine_5nn_v1.toml) · [DCASE rationale](dcase_task2_completion_plan.md#recommended-next-experiment)

## Verified before the source run

- The archive preflight restored all three clean seed states, checked the saved log-mel configuration and verified the common 120-recording selection panel and the 60 calibration-normal identities. [Archive preflight](../results/experiments/b5_cosine_5nn_v1/scope_preflight.json)
- The generated integration exercised the actual B5 encoder, log-mel preprocessing, lineage guard, both scorers, calibration and the advancement checks. It used 30 generated WAV recordings and 150 windows. All six seed/scorer combinations covered the same six generated selection recordings. The Mahalanobis path reproduced the generated control. [Generated integration](../results/experiments/b5_cosine_5nn_v1/generated_integration.json)
- Focused tests checked distinct-parent selection, section isolation, incomplete window lineage, duplicate parent bytes and forbidden reference roles. All 186 tests passed, including the development access suite.

## Approved source-development comparison

Habib reported supervisor approval on 2026-12-03. The launcher verifies the approved configuration, the archived clean states and the original training and calibration parent lineage before reading the admitted source-only machine catalog's waveforms. The run permits one waveform read per parent across 2,700 source training normals, 60 separate source calibration normals and 120 source selection recordings. Training audio builds each seed's normal bank. Selection audio is read after calibration. Noise and protected recordings remain outside the run scope. [Approval record](audits/b5_cosine_5nn_v1/approval.json)

Compare per-section and macro ROC-AUC, standardized pAUC@0.10, FPR, recall and confusion counts. A candidate advances only with higher macro pAUC than the matched B5 control, macro ROC-AUC at least as high, observed macro FPR at most 10%, recall above B1's 23.33% and no section pAUC loss greater than 0.02. Use the result descriptively on the reused source panel. Benchmark the normal bank's runtime and memory before considering deployment. [Day 41 baseline](day41_review.md) · [Development access policy](development_access_policy_v2.md)

```powershell
.\.venv-recovery\Scripts\python.exe -B scripts/prepare_b5_cosine_5nn.py
.\.venv-recovery\Scripts\python.exe -B scripts/prepare_b5_cosine_5nn.py --generated
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/models/test_b5_cosine_knn.py tests/leakage/test_development_access.py
```

With the existing [isolated package overlay](panns_mobilenetv1_smoke.md#reproduction-on-windows) active, the approved launcher runs from the repository root. It reserves its output directory before waveform access and preserves that directory on later invocations.

```powershell
.\.venv-recovery\Scripts\python.exe -u -B scripts/run_b5_cosine_5nn.py
```

## Measured results on 2026-12-03

The comparison opened the 2,880 approved recordings once each and validated all 14,400 windows. All 360 Mahalanobis recording scores reproduced the archived clean controls exactly. Independent recalculation from the saved scores verified both methods' section metrics and operating-point counts. The table averages the three sections and three fixed seeds. [Measured summary](../results/experiments/b5_cosine_5nn_v1/source_summary.json) · [Full report](../outputs/b5_cosine_5nn_v1/report.json)

| Scorer | ROC-AUC | Standardized pAUC@0.10 | Observed FPR | Recall |
| --- | ---: | ---: | ---: | ---: |
| Mahalanobis | 0.6475 | 0.5819 | 15.56% | 36.11% |
| Cosine 5-NN | 0.6978 | 0.6447 | 9.44% | 35.56% |
| Cosine 5-NN minus Mahalanobis | +0.0503 | +0.0629 | −6.11 pp | −0.56 pp |

Cosine 5-NN passed all five advancement checks. Both ranking metrics improved in every seed. Section pAUC changed by −0.44, +15.35 and +3.95 percentage points in sections `00`, `01` and `02`, respectively. The 9.44% FPR is a three-seed mean, and one seed reached 11.67%. Recall dipped slightly against B5 and remained above B1's 23.33% at its own calibrated operating point.

Advance cosine 5-NN as the B5 scoring candidate for freeze and deployment measurements. Keep Mahalanobis as the matched control and B1 as the low-false-alarm comparator. Each bank uses 6,912,000 bytes for its float32 embeddings. The run took about 118 seconds on the laptop, including feature extraction, bank construction and scoring. Edge lookup latency, memory cost beyond the embedding arrays and target performance remain unmeasured. The result is descriptive for the fixed clean source-development panel.
