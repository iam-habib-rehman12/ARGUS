"""Exercise the official PANNs checkpoint on generated audio and emit a JSON receipt."""

from __future__ import annotations

import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter
import tomllib

import numpy as np
import psutil
from scipy.signal import resample_poly
import torch

from argus.data.leakage import (
    RecordingIdentity,
    STRICT_DG,
    load_leakage_spec,
    validate_derivative_records,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/panns_mobilenetv1_smoke_v1.toml"
ASSETS = ROOT / ".runtime/panns-mobilenetv1-v1/assets"
DEPENDENCY_LOCK = ROOT / "requirements-panns-mobilenetv1-smoke-lock.txt"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_encoder(config):
    for name, expected in config["upstream_sha256"].items():
        if digest((ASSETS / name).read_bytes()) != expected:
            raise ValueError(f"Upstream asset differs from the pinned SHA-256: {name}")
    checkpoint = config["checkpoint"]
    path = ASSETS / checkpoint["name"]
    content = path.read_bytes()
    if hashlib.md5(content, usedforsecurity=False).hexdigest() != checkpoint["published_md5"]:
        raise ValueError("Checkpoint differs from the publisher's checksum")
    checkpoint_hash = digest(content)
    if checkpoint_hash != checkpoint["sha256"]:
        raise ValueError("Checkpoint differs from the pinned SHA-256")

    sys.path.insert(0, str(ASSETS))
    from models import MobileNetV1

    encoder = MobileNetV1(**config["frontend"])
    state = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    encoder.load_state_dict(state["model"], strict=True)
    return encoder.eval().requires_grad_(False), checkpoint_hash


def generate_verified_windows(config):
    smoke = config["smoke"]
    rate = smoke["input_rate_hz"]
    time = np.arange(smoke["window_samples"], dtype=np.float64) / rate
    parents, windows, waveforms = {}, [], []
    for index, (low, high) in enumerate(smoke["fixture_frequencies_hz"]):
        signal = 0.30 * np.sin(2 * np.pi * low * time) + 0.12 * np.sin(2 * np.pi * high * time)
        signal = signal.astype("<f4")
        file_id = f"synthetic:panns-smoke:{index}"
        parent = RecordingIdentity(
            file_id=file_id,
            relative_path="generated-in-memory",
            file_sha256=digest(signal.tobytes()),
            section="00",
            domain="source",
            provided_partition="synthetic",
            task_role="synthetic",
            condition_label="normal",
            parent_recording_lineage=file_id,
            exact_duplicate_group_id="none",
            split_role="model_train_source_normal",
            access_class="fit",
        )
        parents[file_id] = parent
        windows.append({
            "artifact_id": f"{file_id}:window:0",
            "artifact_kind": "window",
            "parent_file_id": file_id,
            "parent_file_sha256": parent.file_sha256,
            "inherited_split_role": parent.split_role,
            "inherited_access_class": parent.access_class,
            "parent_recording_lineage": parent.parent_recording_lineage,
            "start_sample": 0,
            "end_sample": int(time.size),
        })
        waveforms.append(signal)

    policy_path = ROOT / config["leakage_config"]
    policy = load_leakage_spec(policy_path, ROOT)
    lineage = validate_derivative_records(
        policy, parents, windows, operation="development_cache_write", protocol_family=STRICT_DG,
    )
    for row, signal in zip(windows, waveforms, strict=True):
        if (row["end_sample"] != signal.size or not np.isfinite(signal).all()
                or digest(signal.tobytes()) != row["parent_file_sha256"]):
            raise ValueError("Generated parent bytes or sample bounds differ from the window lineage")
    return waveforms, windows, lineage


def main() -> None:
    config_bytes = CONFIG.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("Unsupported smoke configuration schema")
    smoke = config["smoke"]
    input_rate = smoke["input_rate_hz"]
    output_rate = config["frontend"]["sample_rate"]
    if output_rate != 2 * input_rate:
        raise ValueError("The smoke resampler requires an exact 2:1 output/input rate")
    torch.set_num_threads(smoke["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    waveforms, windows, lineage = generate_verified_windows(config)
    memory_at_start = psutil.Process().memory_info().rss
    start = perf_counter()
    encoder, checkpoint_hash = load_encoder(config)
    load_ms = 1000 * (perf_counter() - start)

    @torch.inference_mode()
    def embed(waveform):
        resampled = resample_poly(waveform, up=2, down=1)
        if resampled.shape != (2 * waveform.size,) or resampled.dtype != np.float32:
            raise ValueError("Unexpected resampler output")
        input_tensor = torch.from_numpy(resampled).unsqueeze(0)
        return encoder(input_tensor)["embedding"]

    start = perf_counter()
    first = embed(waveforms[0])
    first_ms = 1000 * (perf_counter() - start)
    outputs = [first, *(embed(waveform) for waveform in waveforms[1:])]
    expected_shape = (1, smoke["embedding_dimension"])
    if any(value.shape != expected_shape or value.dtype != torch.float32
           or not torch.isfinite(value).all() for value in outputs):
        raise ValueError("Unexpected embedding shape, type or non-finite values")
    if torch.equal(outputs[0], outputs[1]):
        raise ValueError("Distinct fixtures produced identical embeddings")
    for waveform, expected in zip(waveforms, outputs, strict=True):
        if not torch.equal(embed(waveform), expected):
            raise ValueError("Embedding changed on identical input")
    for _ in range(smoke["warmup_runs"]):
        embed(waveforms[0])
    latency = []
    for iteration in range(smoke["measured_runs"]):
        start = perf_counter()
        embed(waveforms[iteration % len(waveforms)])
        latency.append(1000 * (perf_counter() - start))

    memory = psutil.Process().memory_info()
    report = {
        "experiment_id": config["experiment_id"],
        "evidence_type": "synthetic_cpu_compatibility_only",
        "status": "pass",
        "schema_version": config["schema_version"],
        "config_sha256": digest(config_bytes),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "dependency_lock_sha256": digest(DEPENDENCY_LOCK.read_bytes()),
        "upstream_revision": config["upstream_revision"],
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_bytes": (ASSETS / config["checkpoint"]["name"]).stat().st_size,
        "parameters": sum(parameter.numel() for parameter in encoder.parameters()),
        "frontend": config["frontend"],
        "fixtures": windows,
        "lineage": lineage,
        "input_sample_rate_hz": input_rate,
        "embedding_shape": list(expected_shape),
        "embedding_sha256": [digest(value.numpy().astype("<f4").tobytes()) for value in outputs],
        "distinct_fixtures_produce_distinct_embeddings": True,
        "bitwise_repeatable_in_process": True,
        "cpu_profile": {
            "batch_size": 1,
            "torch_threads": torch.get_num_threads(),
            "load_ms": load_ms,
            "cold_first_window_ms": first_ms,
            "warm_p50_ms": float(np.percentile(latency, 50)),
            "warm_p95_ms": float(np.percentile(latency, 95)),
            "warm_samples_ms": latency,
            "preload_process_rss_bytes": memory_at_start,
            "peak_process_working_set_bytes": getattr(memory, "peak_wset", None),
        },
        "runtime": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "torch", "torchlibrosa", "librosa", "numpy", "scipy", "psutil",
            )},
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
