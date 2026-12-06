# B5 cosine 5-NN noise comparison

The experiment asks whether the existing noise-trained B5 has lower false-positive rates under added DEMAND noise and retains more recall when both training arms use cosine 5-NN. The earlier three-seed comparison used Mahalanobis scoring. The latest cosine comparison covers only clean source-development audio.

## Fixed comparison

- Restore the same three clean-trained and three noise-trained B5 states from the hash-pinned paired freeze. Fit a separate cosine normal bank for each state on the same 2,700 clean training parents. Use the closest window per parent, average the five closest distinct parents in the same section, and average the five query windows per recording.
- Calibrate each bank separately on the same 60 clean source normals with the existing conservative 10% rule. Use that threshold for every condition. Check that the clean-trained cosine thresholds and all 360 clean-trained cosine scores reproduce the saved clean comparison before interpreting the noisy results.
- Score the same 120 source-development pump recordings on original audio and DEMAND mixtures at +12, +6, 0 and −6 dB. Match the earlier evaluation's crop parent and bounds for every seed, condition and recording. Verify the reconstructed feature and view hashes against the archived results. Each of the 108 drawn reserved DEMAND parents may be opened once.
- Report ROC-AUC, standardized pAUC@0.10, observed false-positive rate and recall by condition, including the four-condition noisy mean. Retain per-section/per-seed results and confusion counts. Use the saved Mahalanobis scores as a matched historical comparator. Treat the results as descriptive for the reused panel and retain unfavorable trade-offs.

Training-noise audio and all four protected machine roles have zero opens. The run fits banks and thresholds; it does not train encoders or adjust thresholds on evaluation mixtures.

## Verification and run scope

The read-only preflight verified the archived fit and comparison hashes and restored all six frozen states without opening WAVs. The generated integration test runs both scorers on generated waveforms and checks all 90 metric cells, matching view hashes, waveform counts, and rejection of a tampered crop before audio access.

The earlier approvals cover the completed Mahalanobis noise run and the clean cosine comparison respectively. The [scope receipt](audits/b5_knn_noise_v1/scope.json) binds the real cosine comparison separately. Habib reported supervisor approval for that scope on 2026-12-04. The launcher checks the [approval record](audits/b5_knn_noise_v1/approval.json) before accessing the admitted packages and waveforms.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) '.runtime/panns-mobilenetv1-v1/locked-packages') + ';' + (Join-Path (Get-Location) 'src')
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv-recovery\Scripts\python.exe -B scripts/launch_b5_knn_noise.py
.\.venv-recovery\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/models/test_b5_knn_noise.py tests/models/test_b5_cosine_knn.py tests/models/test_matched_reference_fit_runner.py tests/leakage/test_development_access.py
```

The approved launch used `--execute`. The launcher reserved `outputs/b5_knn_noise_v1/` before waveform access and saved the attempt receipt, detailed scores and summary there. The approved one-attempt scope has been used.

## Measured results on 2026-12-04

All rows use cosine 5-NN with the frozen thresholds from separate clean calibration. Each metric averages three pump sections and three seeds. The noisy mean weights the four SNR levels equally. The 120 source-development recordings are reused across conditions.

| Condition | ROC-AUC clean / noise-trained | Standardized pAUC@0.10 clean / noise-trained | FPR clean / noise-trained | Recall clean / noise-trained |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.6978 / 0.7300 | 0.6447 / 0.6550 | 9.44% / 15.56% | 35.56% / 43.89% |
| +12 dB | 0.6731 / 0.7397 | 0.6287 / 0.6520 | 12.22% / 15.00% | 36.11% / 46.67% |
| +6 dB | 0.7100 / 0.7467 | 0.6404 / 0.6491 | 22.22% / 15.00% | 46.67% / 50.56% |
| 0 dB | 0.6586 / 0.7183 | 0.6184 / 0.6491 | 46.11% / 22.78% | 56.11% / 55.56% |
| −6 dB | 0.6036 / 0.6350 | 0.5585 / 0.5965 | 59.44% / 46.67% | 63.89% / 61.11% |
| **Noisy mean** | **0.6613 / 0.7099** | **0.6115 / 0.6367** | **35.00% / 24.86%** | **50.69% / 53.47%** |

Noise training improved mean noisy ROC-AUC by 0.0486 and pAUC by 0.0252 with cosine scoring. Mean noisy FPR fell 10.14 percentage points and recall increased 2.78 points. In the earlier matched Mahalanobis comparison, the same training change lowered mean noisy FPR by 19.58 points and recall by 18.19 points. With cosine scoring, noise training increased FPR on clean audio and at +12 dB, and reduced recall at 0 and −6 dB. The noise-trained arm still flagged 46.67% of normal recordings at −6 dB.

## Verification and interpretation

- All 360 clean-trained cosine scores and their thresholds reproduced exactly. A separate calculation with scikit-learn verified both scorers' 90 metric cells, confusion counts and condition means. All 3,600 score rows matched the archived recording, feature and mixture identities.
- The run opened exactly 2,700 training normals, 60 calibration normals, 120 selection recordings and the 108 approved reserved DEMAND parents. Training-noise and protected roles had zero opens.
- This supports the noise-trained cosine arm as a candidate for final-protocol review. The clean-trained cosine arm remains the lower-FPR choice on the original source audio. Report both operating points and keep the unseen source/target comparison for Gate 6.

[Versioned run summary](../results/experiments/b5_knn_noise_v1/summary.json) · [Local full score report](../outputs/b5_knn_noise_v1/report.json), SHA-256 `47c7816bee23e2bb3f0dcbeb7f1aa0c648f3f598cb3fa820c5972598e08ddc3b`.
