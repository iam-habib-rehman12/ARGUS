"""Config-driven SNR augmentation with split-preserving provenance.

Day 30 exercises this pipeline on generated signals only. It does not open
MIMII or external noise recordings and does not train/evaluate a model.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from argus.audio.noise_augmentation import mix_waveforms_at_snr


TRAIN_ROLE = "model_train_source_normal"
DEVELOPMENT_EVAL_ROLES = {"model_selection_source"}
FINAL_EVAL_ROLES = {"final_source_test", "final_target_test"}

PROVENANCE_FIELDS = (
    "artifact_id", "artifact_kind", "condition_id", "parent_recording_id",
    "parent_recording_sha256", "parent_recording_lineage", "split_role",
    "window_index", "window_start_sample", "window_end_sample", "epoch",
    "view_index", "augmentation_applied", "augmentation_probability",
    "augmentation_probability_draw", "noise_source_id", "noise_source_kind", "noise_source_seed", "noise_source_role",
    "noise_source_sha256", "requested_snr_db", "achieved_snr_db",
    "snr_error_db", "rng_seed", "noise_segment_start_sample",
    "noise_segment_end_sample", "parent_waveform_sha256",
    "derived_waveform_sha256", "sample_rate_hz",
)


@dataclass(frozen=True)
class NoisePipelineSpec:
    """Validated Day 30 configuration plus pinned immutable inputs."""

    repository_root: Path
    config_path: Path
    experiment_id: str
    split_csv_path: Path
    split_csv_sha256: str
    split_metadata_path: Path
    split_metadata_sha256: str
    leakage_report_path: Path
    leakage_report_sha256: str
    model_config_path: Path
    model_config_sha256: str
    feature_config_path: Path
    feature_config_sha256: str
    training_seed: int
    train_probability: float
    train_snr_db_choices: tuple[float, ...]
    augmentation_seed: int
    train_noise_source_id: str
    train_noise_seed: int
    train_noise_sample_count: int
    test_noise_source_id: str
    test_noise_seed: int
    test_noise_sample_count: int
    test_snr_db_values: tuple[float, ...]
    sample_rate_hz: int
    window_sample_count: int
    training_example_count: int
    validation_example_count: int
    development_test_example_count: int
    peak_limit: float
    remove_noise_mean: bool
    maximum_snr_error_db: float
    provenance_csv_path: Path
    report_json_path: Path
    allow_final_test_derivation: bool


@dataclass(frozen=True)
class SyntheticNoiseSource:
    """Deterministic synthetic noise vector with its provenance identity."""

    source_id: str
    source_role: str
    seed: int
    sample_rate_hz: int
    samples: np.ndarray
    sha256: str


@dataclass(frozen=True)
class AugmentationOutput:
    """Waveform and audit row returned by one deterministic transform."""

    waveform: np.ndarray
    provenance: Mapping[str, object]


def _repo_path(root: Path, relative: object, field: str) -> Path:
    path_value = Path(str(relative))
    if path_value.is_absolute() or ".." in path_value.parts:
        raise ValueError(f"{field} must be a repository-relative path")
    resolved = (root / path_value).resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def waveform_sha256(samples: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(samples, dtype="<f4"))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("waveform must be a non-empty finite mono vector")
    digest = hashlib.sha256()
    digest.update(json.dumps(list(values.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\n<f4\n")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def load_noise_pipeline_spec(config_path: Path, repository_root: Path) -> NoisePipelineSpec:
    """Load Day 30 settings and fail if frozen split/model/features drift."""
    root = repository_root.resolve()
    config_file = _repo_path(root, config_path.resolve().relative_to(root), "config_path")
    payload = tomllib.loads(config_file.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("experiment_id") != "day30-snr-augmentation-pipeline-smoke-v1":
        raise ValueError("Unexpected Day 30 pipeline identity")
    if payload.get("evidence_type") != "synthetic_noise_pipeline_validation_only":
        raise ValueError("Day 30 evidence must remain synthetic-only")

    immutable = payload.get("immutable_inputs", {})
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for name in ("split_csv", "split_metadata", "leakage_report", "model_config", "feature_config"):
        path = _repo_path(root, immutable[f"{name}_path"], f"{name}_path")
        expected_hash = str(immutable[f"{name}_sha256"])
        if len(expected_hash) != 64 or _sha256_file(path) != expected_hash:
            raise ValueError(f"Frozen {name} identity mismatch")
        paths[name] = path
        hashes[name] = expected_hash

    split_metadata = json.loads(paths["split_metadata"].read_text(encoding="utf-8"))
    if split_metadata.get("evidence_type") != "recording_level_split_metadata":
        raise ValueError("The frozen source must be the accepted recording-level split")
    if split_metadata.get("final_test", {}).get("may_source_augmentation") is not False:
        raise ValueError("The split metadata must prohibit final-test augmentation")
    leakage = json.loads(paths["leakage_report"].read_text(encoding="utf-8"))
    if leakage.get("overall_status") != "pass_with_known_lineage_limitation":
        raise ValueError("Unexpected leakage report status")
    leakage_checks = {item.get("check"): item.get("status") for item in leakage.get("check_results", [])}
    for check in ("recording_id_exclusivity", "exact_byte_identity_exclusivity", "role_and_access_class_inheritance"):
        if leakage_checks.get(check) != "pass":
            raise ValueError(f"Frozen leakage report did not pass {check}")
    if leakage_checks.get("known_parent_lineage_single_role") != "not_evaluable_all_lineage_unknown":
        raise ValueError("Day 30 requires the known-lineage limitation to remain explicit")

    pair = payload.get("experiment_pair", {})
    if pair.get("model_architecture_change") is not False or pair.get("feature_change") is not False or pair.get("split_change") is not False:
        raise ValueError("Augmentation must be the only planned experimental variable")
    if pair.get("validation_policy") != "clean_deterministic_no_augmentation":
        raise ValueError("Validation must remain clean and deterministic")
    if pair.get("primary_test_policy") != "untouched_separate_derived_conditions_only":
        raise ValueError("Primary test must remain untouched")
    if pair.get("same_optimizer_schedule_epochs") is not True or pair.get("same_parent_examples") is not True:
        raise ValueError("Paired conditions must share parents and the complete model-training schedule")

    train = payload.get("train_augmentation", {})
    if train.get("segment_selection") != "seeded_uniform_contiguous_crop_without_wrap":
        raise ValueError("Unsupported noise segment policy")
    probability = float(train.get("probability", -1.0))
    train_snr = tuple(float(value) for value in train.get("snr_db_choices", []))
    if not 0.0 <= probability <= 1.0 or not train_snr or not all(math.isfinite(v) for v in train_snr):
        raise ValueError("Invalid training augmentation probability or SNR choices")

    train_source = payload.get("train_noise_source", {})
    test_source = payload.get("derived_test_conditions", {})
    if train_source.get("source_kind") != "synthetic_standard_normal_white_noise" or train_source.get("source_role") != "augmentation_noise_train_only":
        raise ValueError("Day 30 training noise must be synthetic and train-only")
    if test_source.get("source_kind") != "synthetic_standard_normal_white_noise" or test_source.get("source_role") != "augmentation_noise_test_only":
        raise ValueError("Day 30 test noise must be synthetic and test-only")
    if int(train_source["seed"]) == int(test_source["seed"]):
        raise ValueError("Training/evaluation synthetic noise seeds must differ")
    if test_source.get("segment_selection") != "seeded_uniform_contiguous_crop_without_wrap":
        raise ValueError("Unsupported derived-test noise segment policy")
    smoke = payload.get("smoke_fixture", {})
    smoke_sample_rate = int(smoke["sample_rate_hz"])
    smoke_window_size = int(smoke["window_sample_count"])
    if train.get("enabled_for_smoke_fixture") is not True or test_source.get("enabled_for_synthetic_fixture") is not True:
        raise ValueError("Both synthetic train and derived-test paths must be exercised")
    for label, source in (("train", train_source), ("test", test_source)):
        if int(source["sample_rate_hz"]) != smoke_sample_rate:
            raise ValueError(f"{label} noise source sample rate differs from the smoke fixture")
        if int(source["sample_count"]) < smoke_window_size:
            raise ValueError(f"{label} noise source is shorter than the smoke window")
        peak = float(source["peak_fraction"])
        if not math.isfinite(peak) or not 0.0 < peak <= 1.0:
            raise ValueError(f"Invalid {label} noise source peak fraction")
    if not str(train_source.get("source_id", "")) or not str(test_source.get("source_id", "")) or train_source["source_id"] == test_source["source_id"]:
        raise ValueError("Train and test noise source IDs must be distinct and non-empty")
    test_snr_values = tuple(float(value) for value in test_source.get("snr_db_values", []))
    if not test_snr_values or len(set(test_snr_values)) != len(test_snr_values) or not all(math.isfinite(v) for v in test_snr_values):
        raise ValueError("Derived-test SNR values must be finite, non-empty and distinct")
    scope = payload.get("scope", {})
    required_false = (
        "load_dataset_audio", "load_dataset_manifest_rows", "read_demand",
        "read_other_external_noise", "apply_augmentation_to_dataset",
        "fit_features_or_normalization", "train_model", "fit_threshold",
        "calculate_dataset_metrics", "access_normal_validation_audio",
        "access_target_audio", "access_primary_test_audio", "access_final_source_test",
        "access_final_target_test", "claim_noise_robustness",
        "claim_domain_generalisation", "claim_model_improvement",
        "claim_false_alarms_per_hour",
    )
    if any(scope.get(field) is not False for field in required_false):
        raise ValueError("Day 30 scope cannot access data or claim experimental results")
    if scope.get("hash_split_inputs_only") is not True or scope.get("generate_synthetic_noise_only") is not True:
        raise ValueError("Day 30 may only hash frozen split evidence and generate synthetic noise")

    output = payload.get("output", {})
    return NoisePipelineSpec(
        repository_root=root,
        config_path=config_file,
        experiment_id=str(payload["experiment_id"]),
        split_csv_path=paths["split_csv"], split_csv_sha256=hashes["split_csv"],
        split_metadata_path=paths["split_metadata"], split_metadata_sha256=hashes["split_metadata"],
        leakage_report_path=paths["leakage_report"], leakage_report_sha256=hashes["leakage_report"],
        model_config_path=paths["model_config"], model_config_sha256=hashes["model_config"],
        feature_config_path=paths["feature_config"], feature_config_sha256=hashes["feature_config"],
        training_seed=int(pair["training_seed"]), train_probability=probability,
        train_snr_db_choices=train_snr, augmentation_seed=int(train["global_seed"]),
        train_noise_source_id=str(train_source["source_id"]), train_noise_seed=int(train_source["seed"]),
        train_noise_sample_count=int(train_source["sample_count"]),
        test_noise_source_id=str(test_source["source_id"]), test_noise_seed=int(test_source["seed"]),
        test_noise_sample_count=int(test_source["sample_count"]),
        test_snr_db_values=test_snr_values,
        sample_rate_hz=smoke_sample_rate, window_sample_count=smoke_window_size,
        training_example_count=int(smoke["training_example_count"]),
        validation_example_count=int(smoke["validation_example_count"]),
        development_test_example_count=int(smoke["development_test_example_count"]),
        peak_limit=float(train["peak_limit"]), remove_noise_mean=bool(train["remove_noise_mean"]),
        maximum_snr_error_db=float(train["maximum_absolute_snr_error_db"]),
        provenance_csv_path=_repo_path(root, output["provenance_csv_path"], "provenance_csv_path"),
        report_json_path=_repo_path(root, output["report_json_path"], "report_json_path"),
        allow_final_test_derivation=bool(test_source.get("primary_final_test_access_authorized", False)),
    )


def make_synthetic_noise_source(
    source_id: str, source_role: str, seed: int, sample_rate_hz: int,
    sample_count: int, peak_fraction: float,
) -> SyntheticNoiseSource:
    """Generate a deterministic bounded Gaussian-white-noise fixture."""
    if source_role not in {"augmentation_noise_train_only", "augmentation_noise_test_only"}:
        raise ValueError("Synthetic noise requires a distinct train-only or test-only role")
    if sample_count <= 0 or sample_rate_hz <= 0 or not 0.0 < peak_fraction <= 1.0:
        raise ValueError("Invalid synthetic noise dimensions or peak")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    values = rng.standard_normal(sample_count).astype(np.float64)
    values *= float(peak_fraction) / float(np.max(np.abs(values)))
    samples = np.asarray(values, dtype=np.float32)
    return SyntheticNoiseSource(
        source_id=source_id, source_role=source_role, seed=int(seed),
        sample_rate_hz=int(sample_rate_hz), samples=samples,
        sha256=waveform_sha256(samples),
    )


def _example_seed(spec: NoisePipelineSpec, example: Mapping[str, object], epoch: int, view_index: int) -> int:
    material = "\0".join((
        str(spec.augmentation_seed), spec.experiment_id,
        str(example["parent_recording_id"]), str(example["window_index"]),
        str(epoch), str(view_index),
    )).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:16], "little")


def _required_example(example: Mapping[str, object]) -> dict[str, object]:
    required = ("parent_recording_id", "parent_recording_sha256", "parent_recording_lineage", "split_role", "window_index", "start_sample", "end_sample", "sample_rate_hz")
    row = {field: example.get(field) for field in required}
    for field, value in row.items():
        if value is None or str(value) == "":
            raise ValueError(f"Missing provenance field: {field}")
    if re.fullmatch(r"[0-9a-f]{64}", str(row["parent_recording_sha256"])) is None:
        raise ValueError("parent_recording_sha256 must be a SHA-256 hex digest")
    for field in ("window_index", "start_sample", "end_sample"):
        if isinstance(row[field], bool) or int(row[field]) < 0:
            raise ValueError(f"{field} must be a non-negative integer")
    if int(row["end_sample"]) <= int(row["start_sample"]):
        raise ValueError("end_sample must be greater than start_sample")
    if isinstance(row["sample_rate_hz"], bool) or int(row["sample_rate_hz"]) <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    return row


def _artifact_id(kind: str, parent_id: str, condition: str, seed: int | str) -> str:
    encoded = f"{kind}\0{parent_id}\0{condition}\0{seed}".encode("utf-8")
    return f"{kind}:{hashlib.sha256(encoded).hexdigest()[:24]}"


def _clean_provenance(example: Mapping[str, object], samples: np.ndarray, condition_id: str, artifact_kind: str) -> dict[str, object]:
    parent = _required_example(example)
    parent_id = str(parent["parent_recording_id"])
    seed_value = example.get("seed")
    seed: int | str = "none" if seed_value is None else int(seed_value)
    return {
        "artifact_id": _artifact_id(artifact_kind, parent_id, condition_id, seed),
        "artifact_kind": artifact_kind,
        "condition_id": condition_id,
        "parent_recording_id": parent_id,
        "parent_recording_sha256": str(parent["parent_recording_sha256"]),
        "parent_recording_lineage": str(parent["parent_recording_lineage"]),
        "split_role": str(parent["split_role"]),
        "window_index": int(parent["window_index"]),
        "window_start_sample": int(parent["start_sample"]),
        "window_end_sample": int(parent["end_sample"]),
        "epoch": int(example.get("epoch", 0)),
        "view_index": int(example.get("view_index", 0)),
        "augmentation_applied": False,
        "augmentation_probability": 0.0,
        "augmentation_probability_draw": "none",
        "noise_source_id": "none", "noise_source_kind": "none", "noise_source_seed": "none", "noise_source_role": "none", "noise_source_sha256": "none",
        "requested_snr_db": "none", "achieved_snr_db": "none", "snr_error_db": "none",
        "rng_seed": seed, "noise_segment_start_sample": "none", "noise_segment_end_sample": "none",
        "parent_waveform_sha256": waveform_sha256(samples),
        "derived_waveform_sha256": waveform_sha256(samples),
        "sample_rate_hz": int(parent["sample_rate_hz"]),
    }


def _require_exact_window(parent: Mapping[str, object], samples: np.ndarray) -> None:
    expected = int(parent["end_sample"]) - int(parent["start_sample"])
    if samples.size != expected:
        raise ValueError("Waveform length differs from its recorded parent sample bounds")


def clean_training_view(clean: np.ndarray, example: Mapping[str, object], condition_id: str = "clean_training") -> AugmentationOutput:
    """Create an unchanged clean-training view for the paired comparator."""
    parent = _required_example(example)
    if parent["split_role"] != TRAIN_ROLE:
        raise ValueError("Clean training view accepts only source-normal training parents")
    samples = np.asarray(clean, dtype=np.float32).copy()
    _require_exact_window(parent, samples)
    provenance = _clean_provenance(example, samples, condition_id, "clean_training_view")
    return AugmentationOutput(samples, provenance)


def augment_training_window(
    clean: np.ndarray, example: Mapping[str, object], source: SyntheticNoiseSource,
    spec: NoisePipelineSpec, *, epoch: int, view_index: int,
) -> AugmentationOutput:
    """Apply seeded probability/SNR/crop augmentation only to train normals."""
    parent = _required_example(example)
    if parent["split_role"] != TRAIN_ROLE:
        raise ValueError("Noise augmentation is allowed only on model_train_source_normal")
    if source.source_role != "augmentation_noise_train_only" or source.source_id != spec.train_noise_source_id:
        raise ValueError("Training transform received a non-training noise source")
    if int(parent["sample_rate_hz"]) != source.sample_rate_hz:
        raise ValueError("Training waveform and noise source sample rates differ")
    clean_values = np.asarray(clean, dtype=np.float32)
    _require_exact_window(parent, clean_values)
    if clean_values.ndim != 1 or clean_values.size == 0 or clean_values.size > source.samples.size:
        raise ValueError("Training window length is invalid for the noise bank")
    if not np.all(np.isfinite(clean_values)) or np.max(np.abs(clean_values)) > 1.0:
        raise ValueError("Training waveform must be finite and normalized")

    seed = _example_seed(spec, example, epoch, view_index)
    rng = np.random.Generator(np.random.PCG64(seed))
    parent_digest = waveform_sha256(clean_values)
    probability_draw = float(rng.random())
    if probability_draw >= spec.train_probability:
        provenance = _clean_provenance({**example, "epoch": epoch, "view_index": view_index, "seed": seed}, clean_values, "snr_augmented_training", "training_view_not_augmented_by_probability")
        provenance["augmentation_probability"] = spec.train_probability
        provenance["augmentation_probability_draw"] = probability_draw
        provenance["epoch"] = epoch
        provenance["view_index"] = view_index
        provenance["parent_waveform_sha256"] = parent_digest
        return AugmentationOutput(clean_values.copy(), provenance)

    snr_db = spec.train_snr_db_choices[int(rng.integers(0, len(spec.train_snr_db_choices)))]
    maximum_start = source.samples.size - clean_values.size
    segment_start = int(rng.integers(0, maximum_start + 1)) if maximum_start else 0
    segment_end = segment_start + clean_values.size
    noise_segment = source.samples[segment_start:segment_end]
    mixed = mix_waveforms_at_snr(
        clean_values, noise_segment, snr_db,
        peak_limit=spec.peak_limit,
        remove_noise_mean=spec.remove_noise_mean,
    )
    if mixed.absolute_snr_error_db > spec.maximum_snr_error_db:
        raise AssertionError("Achieved SNR exceeds the configured software tolerance")
    artifact_condition = f"snr-{snr_db:g}db"
    provenance = {
        "artifact_id": _artifact_id("train-aug", str(parent["parent_recording_id"]), artifact_condition, seed),
        "artifact_kind": "training_augmented_view",
        "condition_id": "snr_augmented_training",
        "parent_recording_id": str(parent["parent_recording_id"]),
        "parent_recording_sha256": str(parent["parent_recording_sha256"]),
        "parent_recording_lineage": str(parent["parent_recording_lineage"]),
        "split_role": TRAIN_ROLE,
        "window_index": int(parent["window_index"]),
        "window_start_sample": int(parent["start_sample"]),
        "window_end_sample": int(parent["end_sample"]),
        "epoch": int(epoch), "view_index": int(view_index),
        "augmentation_applied": True,
        "augmentation_probability": spec.train_probability,
        "augmentation_probability_draw": probability_draw,
        "noise_source_id": source.source_id,
        "noise_source_kind": "synthetic_standard_normal_white_noise",
        "noise_source_seed": source.seed,
        "noise_source_role": source.source_role,
        "noise_source_sha256": source.sha256,
        "requested_snr_db": snr_db,
        "achieved_snr_db": mixed.achieved_snr_db,
        "snr_error_db": mixed.absolute_snr_error_db,
        "rng_seed": seed,
        "noise_segment_start_sample": segment_start,
        "noise_segment_end_sample": segment_end,
        "parent_waveform_sha256": parent_digest,
        "derived_waveform_sha256": waveform_sha256(mixed.mixture),
        "sample_rate_hz": source.sample_rate_hz,
    }
    return AugmentationOutput(mixed.mixture.copy(), provenance)


def derive_noisy_evaluation_condition(
    clean: np.ndarray, example: Mapping[str, object], source: SyntheticNoiseSource,
    snr_db: float, spec: NoisePipelineSpec, *, condition_id: str,
    allow_final_access: bool = False,
) -> AugmentationOutput:
    """Create a separate noisy condition without mutating the clean parent.

    Final roles require a separate explicit authorization; Day 30 does not
    exercise final-role access.
    """
    parent = _required_example(example)
    role = str(parent["split_role"])
    if role not in DEVELOPMENT_EVAL_ROLES | FINAL_EVAL_ROLES:
        raise ValueError("Derived noisy evaluation conditions require an evaluation/test role")
    if role in FINAL_EVAL_ROLES and not (allow_final_access and spec.allow_final_test_derivation):
        raise ValueError("Primary final test derivation is not authorized in this gate")
    if source.source_role != "augmentation_noise_test_only" or source.source_id != spec.test_noise_source_id:
        raise ValueError("Evaluation transform requires its separate test-only noise source")
    clean_values = np.asarray(clean, dtype=np.float32)
    _require_exact_window(parent, clean_values)
    if clean_values.ndim != 1 or clean_values.size == 0 or clean_values.size > source.samples.size:
        raise ValueError("Evaluation window length is invalid for the noise bank")
    if int(parent["sample_rate_hz"]) != source.sample_rate_hz:
        raise ValueError("Evaluation waveform and noise source sample rates differ")
    seed_material = f"{spec.augmentation_seed}\0{condition_id}\0{parent['parent_recording_id']}\0{parent['window_index']}\0{source.seed}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:16], "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    maximum_start = source.samples.size - clean_values.size
    segment_start = int(rng.integers(0, maximum_start + 1)) if maximum_start else 0
    segment_end = segment_start + clean_values.size
    parent_hash_before = waveform_sha256(clean_values)
    mixed = mix_waveforms_at_snr(
        clean_values, source.samples[segment_start:segment_end], float(snr_db),
        peak_limit=spec.peak_limit,
        remove_noise_mean=spec.remove_noise_mean,
    )
    if mixed.absolute_snr_error_db > spec.maximum_snr_error_db:
        raise AssertionError("Evaluation condition achieved SNR exceeds tolerance")
    provenance = {
        "artifact_id": _artifact_id("noisy-test", str(parent["parent_recording_id"]), condition_id, seed),
        "artifact_kind": "derived_noisy_test_condition",
        "condition_id": condition_id,
        "parent_recording_id": str(parent["parent_recording_id"]),
        "parent_recording_sha256": str(parent["parent_recording_sha256"]),
        "parent_recording_lineage": str(parent["parent_recording_lineage"]),
        "split_role": role,
        "window_index": int(parent["window_index"]),
        "window_start_sample": int(parent["start_sample"]),
        "window_end_sample": int(parent["end_sample"]),
        "epoch": 0, "view_index": 0,
        "augmentation_applied": True,
        "augmentation_probability": 1.0,
        "augmentation_probability_draw": 0.0,
        "noise_source_id": source.source_id,
        "noise_source_kind": "synthetic_standard_normal_white_noise",
        "noise_source_seed": source.seed,
        "noise_source_role": source.source_role,
        "noise_source_sha256": source.sha256,
        "requested_snr_db": float(snr_db),
        "achieved_snr_db": mixed.achieved_snr_db,
        "snr_error_db": mixed.absolute_snr_error_db,
        "rng_seed": seed,
        "noise_segment_start_sample": segment_start,
        "noise_segment_end_sample": segment_end,
        "parent_waveform_sha256": parent_hash_before,
        "derived_waveform_sha256": waveform_sha256(mixed.mixture),
        "sample_rate_hz": source.sample_rate_hz,
    }
    return AugmentationOutput(mixed.mixture.copy(), provenance)


def validate_augmentation_provenance(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """Reject split-role crossing, duplicate artifacts, or invalid roles."""
    if not rows:
        raise ValueError("Augmentation provenance cannot be empty")
    artifact_ids: set[str] = set()
    parent_roles: dict[str, str] = {}
    parent_identities: dict[str, tuple[str, str]] = {}
    lineage_roles: dict[str, str] = {}
    kinds: dict[str, int] = {}
    for index, row in enumerate(rows, start=1):
        artifact_id = str(row.get("artifact_id", ""))
        parent_id = str(row.get("parent_recording_id", ""))
        role = str(row.get("split_role", ""))
        kind = str(row.get("artifact_kind", ""))
        if not artifact_id or not parent_id or not role or not kind:
            raise ValueError(f"Provenance row {index} is missing identity/role fields")
        if artifact_id in artifact_ids:
            raise ValueError(f"Duplicate derived artifact ID: {artifact_id}")
        artifact_ids.add(artifact_id)
        previous = parent_roles.setdefault(parent_id, role)
        if previous != role:
            raise ValueError(f"Parent recording crosses split roles: {parent_id}")
        parent_identity = (str(row.get("parent_recording_sha256", "")), str(row.get("parent_recording_lineage", "")))
        known_identity = parent_identities.setdefault(parent_id, parent_identity)
        if known_identity != parent_identity:
            raise ValueError(f"Parent identity/lineage changes between derivatives: {parent_id}")
        lineage = parent_identity[1]
        if lineage and lineage.lower() not in {"unknown", "not_provided", "none"}:
            previous_lineage_role = lineage_roles.setdefault(lineage, role)
            if previous_lineage_role != role:
                raise ValueError(f"Known parent recording lineage crosses split roles: {lineage}")
        training_kinds = {"training_augmented_view", "training_view_not_augmented_by_probability", "clean_training_view"}
        if kind in training_kinds and role != TRAIN_ROLE:
            raise ValueError("A training derivative does not inherit the train-normal role")
        if kind == "derived_noisy_test_condition" and role not in DEVELOPMENT_EVAL_ROLES | FINAL_EVAL_ROLES:
            raise ValueError("A noisy evaluation derivative has a training/reserved role")
        if kind == "clean_validation_view" and (role != "normal_validation_source" or bool(row.get("augmentation_applied"))):
            raise ValueError("Validation derivatives must remain clean and inherit the normal-validation role")
        if kind not in training_kinds | {"clean_validation_view", "derived_noisy_test_condition"}:
            raise ValueError(f"Unknown derivative kind: {kind}")
        if bool(row.get("augmentation_applied")):
            expected_noise_role = "augmentation_noise_test_only" if kind == "derived_noisy_test_condition" else "augmentation_noise_train_only"
            if row.get("noise_source_role") != expected_noise_role:
                raise ValueError("Augmented provenance has a noise source role that crosses the train/test boundary")
            if row.get("requested_snr_db") == "none" or row.get("achieved_snr_db") == "none":
                raise ValueError("Augmented provenance lacks requested/achieved SNR")
        elif kind in training_kinds | {"clean_validation_view"}:
            if row.get("noise_source_role") != "none" or row.get("requested_snr_db") != "none":
                raise ValueError("Clean derivative contains noise-source/SNR provenance")
        kinds[kind] = kinds.get(kind, 0) + 1
    return {"artifact_count": len(rows), "parent_recording_count": len(parent_roles), "artifact_kind_counts": dict(sorted(kinds.items())), "parent_role_crossings": 0}


def serialize_provenance_csv(rows: Sequence[Mapping[str, object]]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=PROVENANCE_FIELDS, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def _synthetic_clean_waveform(index: int, sample_count: int, sample_rate_hz: int) -> np.ndarray:
    time = np.arange(sample_count, dtype=np.float64) / sample_rate_hz
    frequency = 170.0 + 23.0 * index
    phase = 0.17 * index
    values = 0.36 * np.sin(2.0 * np.pi * frequency * time + phase)
    values += 0.14 * np.sin(2.0 * np.pi * (frequency * 2.1) * time)
    return np.asarray(values, dtype=np.float32)


def run_noise_pipeline_smoke(config_path: Path, repository_root: Path) -> tuple[Mapping[str, object], bytes]:
    """Run paired clean/augmented synthetic fixtures and derived conditions."""
    spec = load_noise_pipeline_spec(config_path, repository_root)
    payload = tomllib.loads(spec.config_path.read_text(encoding="utf-8"))
    train_source_payload = payload["train_noise_source"]
    test_source_payload = payload["derived_test_conditions"]
    train_source = make_synthetic_noise_source(
        spec.train_noise_source_id, "augmentation_noise_train_only", spec.train_noise_seed,
        spec.sample_rate_hz, spec.train_noise_sample_count, float(train_source_payload["peak_fraction"]),
    )
    test_source = make_synthetic_noise_source(
        spec.test_noise_source_id, "augmentation_noise_test_only", spec.test_noise_seed,
        spec.sample_rate_hz, spec.test_noise_sample_count, float(test_source_payload["peak_fraction"]),
    )
    if train_source.sha256 == test_source.sha256:
        raise AssertionError("Independent train and test noise sources unexpectedly match")

    provenance: list[Mapping[str, object]] = []
    for index in range(spec.training_example_count):
        clean = _synthetic_clean_waveform(index, spec.window_sample_count, spec.sample_rate_hz)
        parent_id = f"synthetic-training-parent-{index:03d}"
        record = {
            "parent_recording_id": parent_id,
            "parent_recording_sha256": hashlib.sha256(parent_id.encode()).hexdigest(),
            "parent_recording_lineage": f"synthetic-lineage/{parent_id}",
            "split_role": TRAIN_ROLE,
            "window_index": 0,
            "start_sample": 0,
            "end_sample": spec.window_sample_count,
            "sample_rate_hz": spec.sample_rate_hz,
        }
        clean_view = clean_training_view(clean, record)
        augmented_view = augment_training_window(clean, record, train_source, spec, epoch=0, view_index=0)
        provenance.extend((clean_view.provenance, augmented_view.provenance))

    clean_validation_hashes = []
    for index in range(spec.validation_example_count):
        clean = _synthetic_clean_waveform(100 + index, spec.window_sample_count, spec.sample_rate_hz)
        original_hash = waveform_sha256(clean)
        record = {
            "parent_recording_id": f"synthetic-validation-parent-{index:03d}",
            "parent_recording_sha256": hashlib.sha256(f"val-{index}".encode()).hexdigest(),
            "parent_recording_lineage": f"synthetic-lineage/val-{index}",
            "split_role": "normal_validation_source", "window_index": 0,
            "start_sample": 0, "end_sample": spec.window_sample_count,
            "sample_rate_hz": spec.sample_rate_hz,
        }
        if waveform_sha256(clean) != original_hash:
            raise AssertionError("Validation waveform changed")
        clean_validation_hashes.append(original_hash)
        # Validation is recorded as a clean pass-through, not sent to the train transform.
        clean_row = _clean_provenance(record, clean, "clean_deterministic_validation", "clean_validation_view")
        provenance.append(clean_row)

    derived_test_provenance: list[Mapping[str, object]] = []
    for index in range(spec.development_test_example_count):
        clean = _synthetic_clean_waveform(200 + index, spec.window_sample_count, spec.sample_rate_hz)
        parent_id = f"synthetic-development-eval-parent-{index:03d}"
        record = {
            "parent_recording_id": parent_id,
            "parent_recording_sha256": hashlib.sha256(parent_id.encode()).hexdigest(),
            "parent_recording_lineage": f"synthetic-lineage/{parent_id}",
            "split_role": "model_selection_source", "window_index": 0,
            "start_sample": 0, "end_sample": spec.window_sample_count,
            "sample_rate_hz": spec.sample_rate_hz,
        }
        clean_hash_before = waveform_sha256(clean)
        for snr_db in spec.test_snr_db_values:
            condition = f"derived-synthetic-noise-{snr_db:g}db"
            result = derive_noisy_evaluation_condition(clean, record, test_source, snr_db, spec, condition_id=condition)
            if waveform_sha256(clean) != clean_hash_before:
                raise AssertionError("Primary clean evaluation waveform was mutated")
            derived_test_provenance.append(result.provenance)
            provenance.append(result.provenance)

    validation_summary = validate_augmentation_provenance(provenance)
    csv_bytes = serialize_provenance_csv(provenance)
    rows_by_condition: dict[str, list[Mapping[str, object]]] = {}
    for row in provenance:
        rows_by_condition.setdefault(str(row["condition_id"]), []).append(row)

    report = {
        "schema_version": 1,
        "experiment_id": spec.experiment_id,
        "evidence_type": "synthetic_noise_pipeline_validation_only",
        "conclusion": "SNR mixing, seeded probability/segment selection, provenance, clean validation, and separate derived synthetic development-evaluation conditions are exercised. No MIMII experiment or model result was produced.",
        "frozen_input_identities": {
            "split_csv_sha256": spec.split_csv_sha256,
            "split_metadata_sha256": spec.split_metadata_sha256,
            "leakage_report_sha256": spec.leakage_report_sha256,
            "model_config_sha256": spec.model_config_sha256,
            "feature_config_sha256": spec.feature_config_sha256,
        },
        "known_split_limitations": {
            "recording_id_and_byte_identity_exclusivity": "passed in pinned split leakage receipt",
            "parent_recording_lineage": "not evaluable; all source lineage is unknown in the frozen split",
            "section_as_physical_machine_identity": "not verified; sections are stratification/reporting labels only",
            "major_real_data_experiment_authorized": False,
        },
        "paired_experiment_plan": {
            "conditions": ["clean_training", "snr_augmented_training"],
            "same_model": "B5 compact CNN; model configuration hash pinned",
            "same_features": "Day 9 feature configuration hash pinned",
            "same_original_split": True,
            "same_training_seed": spec.training_seed,
            "only_planned_variable": "train-only SNR-controlled additive noise augmentation",
            "model_trained": False,
        },
        "augmentation_contract": {
            "noise_source_id": train_source.source_id,
            "noise_source_kind": "generated_standard_normal_white_noise",
            "noise_source_sha256": train_source.sha256,
            "probability": spec.train_probability,
            "snr_db_choices": list(spec.train_snr_db_choices),
            "segment_selection": "seeded uniform contiguous crop without wrap",
            "global_seed": spec.augmentation_seed,
            "noise_bank_seed": train_source.seed,
            "achieved_snr_error_max_db": max(
                (float(row["snr_error_db"]) for row in provenance if row["snr_error_db"] != "none"), default=0.0
            ),
        },
        "evaluation_conditions": {
            "validation": "clean deterministic; no augmentation transform called",
            "primary_final_test_accessed": False,
            "primary_clean_evaluation_immutable": True,
            "separate_derived_conditions": list(spec.test_snr_db_values),
            "noise_source_id": test_source.source_id,
            "noise_source_sha256": test_source.sha256,
            "noise_bank_seed": test_source.seed,
            "train_test_noise_seeds_distinct": train_source.seed != test_source.seed,
            "synthetic_draws_are_not_unseen_noise_domains": True,
        },
        "lineage_validation": validation_summary,
        "provenance_rows": len(provenance),
        "condition_row_counts": {key: len(value) for key, value in sorted(rows_by_condition.items())},
        "clean_validation_waveform_sha256": clean_validation_hashes,
        "derived_test_condition_rows": len(derived_test_provenance),
        "provenance_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "metrics": {
            "roc_auc": "not_calculated_no_model_scores",
            "pauc": "not_calculated_no_model_scores",
            "false_alarms_per_hour": "not_calculated_requires_streaming_alarm_event_and_exposure_policy",
            "accuracy": "not_calculated_no_model_scores",
        },
        "scope_guard": {
            "dataset_audio_loaded": False,
            "demand_accessed": False,
            "dataset_augmentation_applied": False,
            "model_trained": False,
            "threshold_fitted": False,
            "dataset_metrics_calculated": False,
            "normal_validation_augmented": False,
            "primary_test_mutated": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "real_noise_robustness_claimed": False,
            "domain_generalisation_claimed": False,
        },
    }
    return report, csv_bytes
