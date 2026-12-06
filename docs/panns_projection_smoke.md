# PANNs normal-only projection

Fit one 64-dimensional linear PCA projection to L2-normalized embeddings from the official, frozen PANNs MobileNetV1 checkpoint. Full SVD learns the training mean and orthogonal projection weights in one fit. PCA preserves directions with high variance among normal recordings. Its effect on anomaly detection must be measured on held-out development recordings.

The generated run compared the original 1,024-dimensional embeddings with the 64-dimensional projections. Both arms used the same recordings, upstream preprocessing and section-wise shrinkage Mahalanobis scorer. Each arm fitted its own reference on 72 generated training normals, calibrated its threshold on the same 18 separate generated normals using the existing 10% cap and scored the same 12 generated selection inputs. The lineage guard authorized the generated parents before extraction. The encoder state hash stayed identical through fitting and scoring. The fit produced a 64 × 1,024 weight matrix, and a fresh process reproduced the receipt byte for byte. This run supplies software integration evidence. Real detection quality is still unmeasured. [Configuration](../configs/experiments/panns_projection_smoke_v1.toml) · [Run receipt](../results/experiments/panns_projection_smoke_v1/report.json)

## Reproduce on Windows

Use the pinned checkpoint, upstream code and package overlay from the [PANNs setup](panns_mobilenetv1_smoke.md#reproduction-on-windows). Run from the repository root.

```powershell
$pannsPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path (Get-Location) '.runtime/panns-mobilenetv1-v1/locked-packages'
    .\.venv-recovery\Scripts\python.exe -B scripts/run_panns_projection_smoke.py
    if ($LASTEXITCODE -ne 0) { throw 'PANNs projection check failed' }
} finally {
    $env:PYTHONPATH = $pannsPreviousPythonPath
}
```

## Source-development comparison

After the separate B4 execution scope is recorded, fit the fixed 64-dimensional projection on permitted source-training normal windows. Compare pretrained MobileNetV1 with and without PCA, and keep the matched random encoder as a control for the contribution of pretraining. Use five windows per recording and mean-score aggregation. Fit every threshold on the same 60 source calibration normals. Evaluate on the 120-recording source-development panel alongside B1 and clean B5. Report macro and per-section standardized pAUC@0.10, ROC-AUC, observed FPR and recall. Freeze the comparison and criteria before inspecting those scores. [Recorded sequencing decision](audits/day41_baseline_and_target_sequence_v1/decision_record.json) · [Day 41 panel](day41_review.md)
