# PANNs MobileNetV1 compatibility check

Argus B4 previously evaluated frozen random weights. This check uses the authors’ AudioSet-pretrained MobileNetV1 and its matching PyTorch frontend. It verifies checkpoint compatibility, stable embedding output and laptop CPU cost before the real-data B4 pilot. [PANNs paper](https://arxiv.org/abs/1912.10211) · [Checkpoint release](https://zenodo.org/records/3987831) · [Upstream source](https://github.com/qiuqiangkong/audioset_tagging_cnn/tree/d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4)

The runner generates two two-second, 16 kHz inputs in memory. It validates each window with `development_cache_write` before extraction, checks the parent-byte SHA-256 and bounds, and explicitly resamples to 32 kHz using `scipy.signal.resample_poly`. The upstream frontend consumes the resampled waveform. Pass requires two distinct, finite, bitwise-repeatable 1,024-dimensional FP32 embeddings from a strict CPU checkpoint load. Only embedding hashes and profile measurements appear in the receipt. No waveform or embedding cache is written.

The 23.6 MB checkpoint is distributed under CC BY 4.0 and the upstream Python code under MIT. The files belong in ignored local runtime storage. Provenance and the input, frontend and measurement settings are in the [smoke configuration](../configs/experiments/panns_mobilenetv1_smoke_v1.toml).

## Measured result on 2026-12-03

Both runs passed on the Ryzen 5 7430U laptop under Windows 11 with PyTorch 2.7.1 CPU. Fresh Python processes produced the same SHA-256 for each embedding. The loaded model contains 5,879,759 parameters, including the fixed spectrogram and mel filterbank coefficients. The paper reports 4,796,303 parameters for the network.

| Run | Model construction and checkpoint load | First window | Warm p50 | Warm p95 | Peak process working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 58.13 s | 279.60 ms | 45.65 ms | 54.82 ms | 502.3 MiB |
| Repeat | 4.95 s | 59.22 ms | 45.57 ms | 59.65 ms | 404.3 MiB |

Each row uses 30 timed windows after warm-up. Startup and peak process memory varied between runs. [First receipt](../results/experiments/panns_mobilenetv1_smoke_v1/report.json) · [Repeat receipt](../results/experiments/panns_mobilenetv1_smoke_v1/repeat_report.json)

## Reproduction on Windows

From the repository root, use the Argus Python 3.12.10 CPU environment with the existing [CNN lock](../requirements-day22-cnn-lock.txt). Stage the pinned assets and install the smoke dependencies into an isolated overlay.

```powershell
$pannsRuntime = Join-Path (Get-Location) '.runtime/panns-mobilenetv1-v1'
$pannsAssets = Join-Path $pannsRuntime 'assets'
New-Item -ItemType Directory -Path $pannsAssets -Force | Out-Null
$pannsUpstream = 'https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4'
foreach ($pannsAsset in @('pytorch/models.py', 'pytorch/pytorch_utils.py', 'LICENSE.MIT')) {
    $pannsDestination = Join-Path $pannsAssets (Split-Path -Leaf $pannsAsset)
    curl.exe --fail --location "$pannsUpstream/$pannsAsset" --output $pannsDestination
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $pannsAsset" }
}
$pannsCheckpoint = Join-Path $pannsAssets 'MobileNetV1_mAP=0.389.pth'
curl.exe --fail --location 'https://zenodo.org/records/3987831/files/MobileNetV1_mAP=0.389.pth' --output $pannsCheckpoint
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint download failed' }

$pannsOverlay = Join-Path $pannsRuntime 'locked-packages'
uv pip install --no-deps --target $pannsOverlay --python .\.venv-recovery\Scripts\python.exe -r requirements-panns-mobilenetv1-smoke-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Runtime setup failed' }
$pannsOldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $pannsOverlay
    .\.venv-recovery\Scripts\python.exe -B scripts/run_panns_mobilenetv1_smoke.py
    if ($LASTEXITCODE -ne 0) { throw 'PANNs smoke check failed' }
} finally {
    $env:PYTHONPATH = $pannsOldPythonPath
}
```

The [runner](../scripts/run_panns_mobilenetv1_smoke.py) checks both checkpoint digests and the upstream code digests before loading. The timed path covers resampling and the full upstream forward pass, batch size one, with one intra-op thread. Cold window latency starts after checkpoint loading. The Windows memory figure is the peak working set of the Python process and includes the runtime, model loading and inference.

## Proposed real-data pilot

Compare frozen pretrained MobileNetV1 with a frozen random MobileNetV1. Use identical two-second window boundaries, waveform preprocessing, embedding normalization, section-wise shrinkage Mahalanobis scoring and recording aggregation. Fit each normal reference on the permitted source training normals. Use the common 60 source calibration normals for the existing 10% threshold rule. Compare on the pinned 120-recording source-selection panel and report macro standardized pAUC@0.10, ROC-AUC, observed FPR, recall and section-level results alongside B1 and clean B5. Pin the full recipe and advancement criteria before scoring.

The smoke check supplies no anomaly detection, noise robustness, domain generalization or edge deployment result. The real-data pilot needs its execution scope recorded separately from the Model P approval. PSD Gate 6 governs first target evaluation. [Recorded sequencing decision](audits/day41_baseline_and_target_sequence_v1/decision_record.json) · [Development access policy](development_access_policy_v2.md)
