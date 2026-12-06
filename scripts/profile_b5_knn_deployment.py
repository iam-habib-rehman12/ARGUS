"""Measure the frozen B5 and 5-NN pipeline on generated audio in a fresh process."""

from io import BytesIO
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
import tomllib

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import torch

from argus.data.leakage import RecordingIdentity, STRICT_DG, validate_derivative_records
from argus.edge.b5_knn_runtime import B5KnnDetector
from argus.edge.profiling import EdgeHardwareLimits, profile_candidate_architecture
from argus.models.b5_cosine_knn import NormalNeighborBank
from argus.models.compact_cnn import SECTION_TO_CLASS
from argus.models.matched_reference_augmentation import _parent_rows, _wav_bytes
from argus.models.matched_reference_frozen_selection import _state_hashes
from freeze_b5_knn_deployment import DESTINATION, ROOT, digest, load_context, pinned, publish


def load_bank(record, width, per_section):
    if record["bank_file"] != f"{record['seed']}-normal-bank.npz":
        raise ValueError("Unexpected deployment bank path")
    path = DESTINATION / record["bank_file"]
    with np.load(BytesIO(pinned((path.relative_to(ROOT).as_posix(), record["bank_sha256"]))), allow_pickle=False) as arrays:
        blocks, parent_ids = [], set()
        for section in SECTION_TO_CLASS:
            block, ids = arrays[f"bank_{section}"], arrays[f"parents_{section}"].tolist()
            if (block.shape != (per_section, 5, width) or block.dtype != np.float32 or len(ids) != per_section
                    or ids != sorted(set(ids)) or parent_ids.intersection(ids)
                    or not np.allclose(np.linalg.norm(block, axis=2), 1.0, atol=1e-6, rtol=0)):
                raise ValueError("Deployment bank shape, normalization or parent grouping differs")
            parent_ids.update(ids)
            block.setflags(write=False)
            blocks.append(block)
    if sum(block.nbytes for block in blocks) != record["bank_embedding_bytes"]:
        raise ValueError("Deployment embedding byte count differs")
    return NormalNeighborBank(tuple(blocks))


def generated_benchmark(policy, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(160000, dtype=np.float64) / 16000
    parents, windows, fixtures = {}, [], []
    for index, section in enumerate(SECTION_TO_CLASS):
        frequency = 190 + 130 * index + rng.uniform(-4, 4)
        phase = rng.uniform(0, 2 * np.pi)
        samples = 0.28 * np.sin(2 * np.pi * frequency * t + phase) + 0.09 * np.sin(4 * np.pi * frequency * t)
        wav_bytes = _wav_bytes(samples)
        key = f"synthetic:b5-deployment:{section}"
        parent = RecordingIdentity(key, key, digest(wav_bytes), section, "source", "synthetic", "synthetic", "normal",
                                   key, "none", "model_selection_source", "development")
        parents[key] = parent
        windows.extend(_parent_rows(parent))
        fixtures.append((wav_bytes, section))
    lineage = validate_derivative_records(policy, parents, windows,
                                          operation="development_cache_write", protocol_family=STRICT_DG)
    return fixtures, lineage


def run():
    process = psutil.Process()
    loaded_at = perf_counter_ns()
    config_hash, config, summary, contract, features, states, _, _ = load_context()
    raw = (DESTINATION / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest["status"] != "frozen_candidate" or manifest["configuration_sha256"] != config_hash
            or manifest["candidate_id"] != config["candidate_id"]
            or [entry["seed"] for entry in manifest["states"]] != config["seed_order"]):
        raise ValueError("Unexpected deployment freeze")
    for state, sealed, existing in zip(states, manifest["states"], summary["runs"], strict=True):
        if (state.seed != sealed["seed"] or sealed["encoder_and_normalizer_sha256"] != _state_hashes(state)[0]
                or sealed["threshold"] != existing["paired"]["cosine_5nn"]["threshold"]):
            raise ValueError("Deployment state or threshold differs from the completed comparison")
    state, sealed = next((a, b) for a, b in zip(states, manifest["states"], strict=True) if a.seed == config["profile_seed"])
    spec = contract.model
    bank = load_bank(sealed, spec.embedding_dimension, config["training_parents_per_section"])
    torch.set_num_threads(spec.cpu_threads)
    torch.use_deterministic_algorithms(True)
    detector = B5KnnDetector(state, spec, features, bank, sealed["threshold"]["threshold"])
    fixtures, lineage = generated_benchmark(contract.leakage, config["benchmark_fixture_seed"])
    initialized_ms = (perf_counter_ns() - loaded_at) / 1e6
    stats, expected = [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        _, _, cold = detector.score(*fixtures[0])
        for index in range(config["warmup_recordings"] + config["timed_recordings"]):
            fixture = fixtures[index % len(fixtures)]
            score, alarm, timing = detector.score(*fixture)
            if expected.setdefault(fixture[1], (score, alarm)) != (score, alarm):
                raise ValueError("Repeated generated audio produced a different score or decision")
            if index >= config["warmup_recordings"]:
                stats.append(timing)
    memory = process.memory_info()
    phases = {}
    for name in cold:
        values = [row[name] for row in stats]
        phases[name] = {"p50": median(values), "p95": float(np.percentile(values, 95)), "max": max(values)}

    profile_config = tomllib.loads(pinned(config["bindings"]["encoder_profile_limits"]).decode())
    limits = EdgeHardwareLimits(**{key: profile_config["hardware_budget"][key]
                                  for key in EdgeHardwareLimits.__dataclass_fields__})
    with threadpool_limits(limits=1, user_api="blas"):
        architecture = profile_candidate_architecture(state.encoder, tuple(profile_config["tensor_shape"].values()), limits)
    result = {"status": "completed", "evidence_type": "laptop_cpu_generated_wav_timing",
              "configuration_sha256": config_hash, "deployment_manifest_sha256": digest(raw),
              "profile_seed": state.seed, "seed_choice": "first_in_frozen_seed_order",
              "bank_sha256": sealed["bank_sha256"], "embedding_bank_bytes": sealed["bank_embedding_bytes"],
              "runtime": {"platform": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
                          "cpu_threads": spec.cpu_threads},
              "generated_lineage": lineage, "warmup_recordings": config["warmup_recordings"], "timed_recordings": len(stats),
              "setup_ms": initialized_ms, "cold_first_recording_ms": cold, "warm_phase_ms": phases,
              "peak_process_working_set_before_export_bytes": getattr(memory, "peak_wset", None),
              "resident_process_working_set_before_export_bytes": memory.rss,
              "encoder_architecture": {"parameters": architecture.total_parameters, "estimated_macs_per_window": architecture.total_macs,
                                       "estimated_peak_int8_activation_pair_bytes": architecture.peak_activation_ram_bytes_int8,
                                       "unlisted_leaf_operators": list(architecture.unsupported_operators),
                                       "export_engine": architecture.export_engine,
                                       "encoder_onnx_exported": architecture.onnx_export_success and architecture.export_engine == "onnx"},
              "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in (
                  Path(__file__), Path(__file__).with_name("freeze_b5_knn_deployment.py"), ROOT / "src/argus/edge/b5_knn_runtime.py")}}
    publish(DESTINATION / "laptop_profile.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
