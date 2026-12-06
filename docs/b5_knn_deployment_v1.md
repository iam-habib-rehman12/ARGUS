# B5 cosine 5-NN deployment candidate

On 2026-12-03, the deployment freeze pinned all three clean B5 encoders and normalizers, the five-neighbor scorer and the thresholds from the completed comparison. The three reference banks were rebuilt from 2,700 admitted source training normals. Each waveform was opened once, and its identity and window bounds matched the original experiment lineage. The previous comparison kept scores and thresholds. This freeze supplies the first saved reference-bank hashes. [Freeze manifest](../results/experiments/b5_knn_deployment_v1/manifest.json) · [Source comparison](b5_cosine_5nn_comparison.md)

Each bank stores 900 parents per pump section, five windows per parent and 128 FP32 values per window. The embedding arrays occupy **6.59 MiB per seed**. The ignored local bank files also contain the ordered parent IDs. The manifest binds the bank bytes and thresholds to the archived encoder and normalizer. [Candidate configuration](../configs/experiments/b5_knn_deployment_v1.toml)

## Laptop timing and memory

The benchmark chose `22082026`, the first seed in the frozen order, for timing. The score path reads one 10-second mono 16 kHz PCM WAV buffer, computes five log-mel windows, standardizes them, encodes them and applies section-aware cosine 5-NN. It averages the five scores and applies the frozen threshold. A Ryzen 5 7430U laptop running Windows 11 and CPU PyTorch used one thread. The run timed 60 generated WAV inputs after eight warm-up calls and verified repeatable scores and decisions. [Measurement receipt](../results/experiments/b5_knn_deployment_v1/laptop_profile.json)

| Stage | Warm p50 | Warm p95 |
| --- | ---: | ---: |
| WAV decode, log-mel and standardization | 8.01 ms | 8.34 ms |
| B5 encoder, five windows | 4.72 ms | 4.99 ms |
| Cosine scoring, mean and threshold | 1.08 ms | 1.19 ms |
| Full WAV-to-score path | **13.83 ms** | **14.35 ms** |

The first recording took 19.92 ms after setup. Peak Windows process working set before export was **308.1 MiB**, including Python, PyTorch, loading and the benchmark. The timings start with a WAV buffer in memory and exclude the time to acquire ten seconds of audio. On the same laptop the in-memory ONNX encoder export succeeded at opset 17. The profiler counted 45,131 parameters and estimated 7.83 million multiply-adds per input window. Its leaf-module inventory found zero operators outside the configured list. Exported inference parity, executed INT8 performance, and physical edge-device measurements remain pending. [Native score path](../src/argus/edge/b5_knn_runtime.py) · [Encoder profiler](../src/argus/edge/profiling.py)

## Reproduction

The freeze launcher uses the admitted source-training catalog and the original local freeze artifacts. Its output directory is reserved on first execution. Profiling can reload the saved candidate without reading the machine waveforms. Run from the repository root with the existing [Python package overlay](panns_mobilenetv1_smoke.md#reproduction-on-windows) and the isolated encoder-export packages active.

```powershell
uv pip install --target .runtime/b5_knn_deployment/packages --python .\.venv-recovery\Scripts\python.exe --no-deps onnx==1.18.0 protobuf==5.29.5
$b5PreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Join-Path (Get-Location) '.runtime/b5_knn_deployment/packages') + ';' + (Join-Path (Get-Location) '.runtime/panns-mobilenetv1-v1/locked-packages')
    .\.venv-recovery\Scripts\python.exe -B scripts/profile_b5_knn_deployment.py
} finally {
    $env:PYTHONPATH = $b5PreviousPythonPath
}
```

Verification checked the saved bank SHA-256 values, ordered parent memberships, preserved thresholds, source SHA-256 values and timing receipt. All 188 focused runtime, scorer and data-access tests passed. Raw calibration, selection, noise and protected waveforms were outside this rebuild and profile.
