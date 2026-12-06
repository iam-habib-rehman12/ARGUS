# PANNs source-development comparison

This comparison tests the contribution of AudioSet pretraining and the effect of a 64-dimensional PCA projection. The three fixed arms are frozen random-init MobileNetV1, frozen AudioSet-pretrained MobileNetV1 and the same pretrained encoder followed by PCA. The random arm uses seed `22082026` and copies the official spectrogram and mel filterbank coefficients so that audio preprocessing matches. [Configuration](../configs/experiments/panns_source_comparison_v1.toml)

## Approved real-data scope

| Cohort | Recordings | Use |
| --- | ---: | --- |
| `model_train_source_normal` | 2,700 normals | Fit PCA on pretrained embeddings and fit each arm’s section-wise scoring reference |
| `threshold_calibration_source` | 60 normals | Fit one threshold per arm using the existing conservative 10% false-positive-rate rule |
| `model_selection_source` | 120 recordings | Compare the three fitted arms with the saved B1 and clean B5 results |

Each recording supplies five non-overlapping two-second windows. All arms use L2-normalized PANNs embeddings and the same section-wise shrinkage Mahalanobis scoring method. The recording score is the mean of its five window scores. PCA uses the fixed 64-dimensional setting fitted on training normals. Selection audio becomes readable by the scoring stage only after the references and thresholds are fitted. The runner checks source roles, duplicate bytes, known parent lineage, calibration membership and Day 41 selection parent hashes before the first waveform read. It checks each buffer against its admitted SHA-256 and expected PCM geometry before embedding extraction.

The archived preflight verified the 120-recording selection panel against clean B5, including parent SHA-256 values. The older B1 export matched by recording ID, section and label. Both archived comparators use thresholds fitted on the same 60 calibration IDs. Habib reported supervisor approval for this B4 scope on 2026-12-03. The launcher checks the recorded approval, preflight hashes and previously admitted source-only machine catalog. Its reader permits one waveform open for each approved parent under the admitted raw root. [Preflight receipt](../results/experiments/panns_source_comparison_v1/scope_preflight.json) · [B4 approval record](audits/panns_source_comparison_v1/approval.json)

Report per-section and equally weighted macro ROC-AUC, standardized pAUC@0.10, observed false-positive rate and recall. Compare pretrained with random to assess the contribution of pretraining. Compare pretrained plus PCA with pretrained to assess the projection. For review before scoring, the proposed PCA advancement screen is higher macro pAUC than frozen pretrained alone, at least the same recall, observed macro FPR at most 10% and a per-section pAUC drop of at most 0.02. Report every arm and section regardless of the outcome. These are descriptive source-development comparisons. Target performance belongs to Gate 6.

## Completed software verification

The real encoder and its random counterpart processed 27 generated PCM WAV buffers once each. All 135 windows passed lineage validation, and all three arms scored the same six generated selection recordings. The focused projection, panel and leakage tests passed. [Generated integration receipt](../results/experiments/panns_source_comparison_v1/generated_integration.json)

## Results on 2026-12-03

The source-only run scored all 120 clean selection recordings in each arm. Each arm used the same calibration membership and its own threshold. The runner opened 2,700 training normals, 60 calibration normals and 120 selection recordings. It validated 14,400 windows and took 290 seconds from the first waveform stage with six CPU threads. Peak Python process working set was 901 MiB. [Result summary](../results/experiments/panns_source_comparison_v1/source_summary.json) · [Detailed report](../outputs/panns_source_comparison_v1/report.json)

| Method | Macro ROC-AUC | Macro standardized pAUC@0.10 | Observed FPR | Recall |
| --- | ---: | ---: | ---: | ---: |
| Random-init MobileNetV1 | 0.6475 | 0.5789 | 11.67% | 28.33% |
| Frozen pretrained PANNs | 0.6108 | 0.5746 | 8.33% | 18.33% |
| Frozen pretrained PANNs + PCA | 0.6033 | 0.5789 | 11.67% | 23.33% |
| B1 handcrafted OCSVM | 0.5925 | 0.5833 | 3.33% | 23.33% |
| Clean B5 | 0.6475 | 0.5819 | 15.56% | 36.11% |

PCA improved pAUC by 0.0044 and recall by 5 percentage points over frozen pretrained PANNs. The pAUC gain came from section `00`. Its observed FPR rose by 3.33 percentage points, so the PCA arm failed the proposed advancement screen. The matched random arm tied PCA on macro pAUC and had higher recall at the same observed FPR. B1 had the highest pAUC and lowest observed FPR among these five methods. Clean B5 had the highest recall at its fitted operating point. The comparison uses one fixed random seed and one clean source-development panel. Noise robustness and target-domain performance remain unmeasured for these PANNs arms.

## Reproduction steps

Use the pinned CPU environment from the [PANNs setup](panns_mobilenetv1_smoke.md#reproduction-on-windows). From the repository root, run the archive preflight and the generated integration check.

```powershell
$pannsPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path (Get-Location) '.runtime/panns-mobilenetv1-v1/locked-packages'
    .\.venv-recovery\Scripts\python.exe -B scripts/prepare_panns_source_comparison.py
    if ($LASTEXITCODE -ne 0) { throw 'Archived panel preflight failed' }
    .\.venv-recovery\Scripts\python.exe -B scripts/prepare_panns_source_comparison.py --generated
    if ($LASTEXITCODE -ne 0) { throw 'Generated WAV integration failed' }
} finally {
    $env:PYTHONPATH = $pannsPreviousPythonPath
}
```

The approved launch used the same package overlay and six PyTorch intra-op threads. Run the command from the repository root with the overlay active.

```powershell
.\.venv-recovery\Scripts\python.exe -u -B scripts/run_panns_source_comparison.py --torch-threads 6
```

The launcher reserves `outputs/panns_source_comparison_v1/` and publishes the detailed report and aggregate summary there. An existing destination prevents a second launch from overwriting the run.
