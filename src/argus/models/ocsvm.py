"""Provenance-checked handcrafted-feature One-Class SVM development baseline."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Callable, Iterable, Mapping, Sequence
from uuid import uuid4
import wave
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.svm import OneClassSVM

from argus.audio.waveform import (
    WaveformSpec,
    _load_audit,
    calculate_window_bounds,
    load_waveform_spec,
)
from argus.data.leakage import (
    STRICT_DG,
    RecordingIdentity,
    authorize_operation,
    load_and_validate_recordings,
    load_leakage_spec,
    membership_sha256,
    recording_index,
    validate_derivative_records,
)
from argus.data.manifest import sha256_file, sha256_text_lf
from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.features.logmel import (
    FeatureSpec,
    calculate_frame_features,
    frame_samples,
    load_feature_spec,
    mel_filterbank,
    orthonormal_dct2_basis,
    periodic_hann,
    summarize_features,
)


EXPECTED_VERSIONS = {
    "numpy": "2.3.5",
    "scipy": "1.18.1",
    "scikit_learn": "1.9.0",
}
DEVELOPMENT_ROLES = (
    "model_train_source_normal",
    "model_selection_source",
    "threshold_calibration_source",
)
PROHIBITED_ROLES = frozenset(
    {
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)
SECTIONS = ("00", "01", "02")
SCORE_COLUMNS = (
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "split_role",
    "window_count",
    "score",
)


@dataclass(frozen=True)
class OCSVMModelSpec:
    """Strict model, feature, search, and threshold contract."""

    repository_root: Path
    model_config_id: str
    protocol_family: str
    seed: int
    feature_config_path: Path
    waveform_config_path: Path
    feature_count: int
    nu_values: tuple[float, ...]
    gamma_multipliers: tuple[float, ...]
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float
    tolerance: float
    cache_size_mb: float
    maximum_iterations: int


@dataclass(frozen=True)
class OCSVMExperimentSpec:
    """Strict Day 12 data-role and artifact contract."""

    repository_root: Path
    experiment_id: str
    protocol_family: str
    seed: int
    model_config_path: Path
    evaluation_config_path: Path
    leakage_config_path: Path
    split_csv_path: Path
    split_metadata_path: Path
    manifest_csv_path: Path
    audio_audit_csv_path: Path
    run_directory: Path
    feature_cache_path: Path
    feature_cache_metadata_path: Path
    model_directory: Path
    local_score_csv_path: Path
    local_report_path: Path
    curated_score_csv_path: Path
    curated_report_path: Path
    sections: tuple[str, ...]


@dataclass(frozen=True)
class FeatureCache:
    """In-memory development feature rows with parent identities."""

    features: np.ndarray
    feature_names: tuple[str, ...]
    artifact_ids: np.ndarray
    file_ids: np.ndarray
    file_sha256s: np.ndarray
    lineages: np.ndarray
    roles: np.ndarray
    access_classes: np.ndarray
    sections: np.ndarray
    domains: np.ndarray
    conditions: np.ndarray
    labels: np.ndarray
    window_indices: np.ndarray


@dataclass(frozen=True)
class FeatureKernel:
    """Precomputed constants for the frozen Day 9 representation."""

    analysis_window: np.ndarray
    analysis_window_energy: float
    frequencies: np.ndarray
    mel_filters: np.ndarray
    dct_basis: np.ndarray


@dataclass(frozen=True)
class SectionModel:
    """One section's training-only scaler and fitted OCSVM."""

    section: str
    mean: np.ndarray
    scale: np.ndarray
    estimator: OneClassSVM


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the repository: {path}") from exc


def _require_exact_runtime() -> None:
    observed = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if observed != EXPECTED_VERSIONS:
        raise ValueError(
            f"Day 12 runtime differs from the lock: {observed!r}"
        )


def load_model_spec(config_path: Path, repository_root: Path) -> OCSVMModelSpec:
    """Load the reviewed OCSVM settings and reject methodological drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported OCSVM model schema")
    if payload.get("model_config_id") != "argus-handcrafted-ocsvm-v1":
        raise ValueError("Unreviewed OCSVM model identity")
    if payload.get("estimator") != "sklearn.svm.OneClassSVM":
        raise ValueError("Day 12 estimator must remain sklearn OneClassSVM")
    if payload.get("protocol_family") != STRICT_DG:
        raise ValueError("Day 12 must remain strict source-only DG")

    runtime = payload["runtime"]
    expected_runtime = {
        "numpy_version": "2.3.5",
        "scipy_version": "1.18.1",
        "scikit_learn_version": "1.9.0",
        "calculation_dtype": "float64",
        "random_seed": 1201,
        "deterministic_algorithm": True,
    }
    for field, expected in expected_runtime.items():
        if runtime.get(field) != expected:
            raise ValueError(f"Unreviewed OCSVM runtime setting: {field}")

    representation = payload["representation"]
    expected_representation = {
        "feature_count": 166,
        "window_duration_seconds": 2.0,
        "window_hop_seconds": 2.0,
        "tail_policy": "drop",
        "recording_score_aggregation": "arithmetic_mean_of_window_scores",
    }
    for field, expected in expected_representation.items():
        if representation.get(field) != expected:
            raise ValueError(f"Unreviewed OCSVM representation setting: {field}")

    normalization = payload["normalization"]
    expected_normalization = {
        "method": "standard_score",
        "fit_role": "model_train_source_normal",
        "fit_condition": "normal",
        "fit_domain": "source",
        "per_section": True,
        "zero_variance_scale": 1.0,
    }
    for field, expected in expected_normalization.items():
        if normalization.get(field) != expected:
            raise ValueError(f"Unsafe normalization setting: {field}")

    model = payload["model"]
    expected_model = {
        "kernel": "rbf",
        "score_direction": "negative_decision_function_higher_is_more_anomalous",
        "per_section": True,
        "shrinking": True,
        "tolerance": 0.001,
        "cache_size_mb": 512.0,
        "maximum_iterations": -1,
    }
    for field, expected in expected_model.items():
        if model.get(field) != expected:
            raise ValueError(f"Unreviewed OCSVM estimator setting: {field}")

    search = payload["search"]
    expected_search = {
        "selection_role": "model_selection_source",
        "objective": "macro_section_roc_auc",
        "tie_break": "higher_pauc_then_lower_nu_then_gamma_multiplier_closest_to_one_then_lower_gamma",
        "maximum_false_positive_rate": 0.1,
    }
    for field, expected in expected_search.items():
        if search.get(field) != expected:
            raise ValueError(f"Unreviewed hyperparameter-search setting: {field}")
    nu_values = tuple(float(value) for value in search["nu_values"])
    gamma_values = tuple(
        float(value)
        for value in search["gamma_multipliers_over_inverse_feature_count"]
    )
    if nu_values != (0.01, 0.05, 0.1):
        raise ValueError("Day 12 nu grid differs from the reviewed values")
    if gamma_values != (0.5, 1.0, 2.0):
        raise ValueError("Day 12 gamma grid differs from the reviewed values")

    threshold = payload["threshold"]
    expected_threshold = {
        "method": "conservative_empirical_normal_fpr",
        "fit_role": "threshold_calibration_source",
        "fit_condition": "normal",
        "fit_domain": "source",
        "maximum_normal_false_positive_rate": 0.1,
        "comparison": "score_greater_than_or_equal",
    }
    for field, expected in expected_threshold.items():
        if threshold.get(field) != expected:
            raise ValueError(f"Unsafe threshold setting: {field}")

    scope = payload["scope"]
    required_true = {
        "fit_training_standardizer",
        "train_one_class_svm",
        "select_hyperparameters_on_model_selection",
        "fit_threshold_on_normal_calibration",
        "calculate_development_scores",
    }
    if any(scope.get(field) is not True for field in required_true):
        raise ValueError("Required Day 12 model scope is disabled")
    prohibited = {
        field
        for field, value in scope.items()
        if field not in required_true and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 12 model scope violation: {sorted(prohibited)}")

    return OCSVMModelSpec(
        repository_root=repository_root,
        model_config_id=str(payload["model_config_id"]),
        protocol_family=str(payload["protocol_family"]),
        seed=int(runtime["random_seed"]),
        feature_config_path=_repository_path(
            repository_root,
            representation["feature_config_path"],
            "representation.feature_config_path",
        ),
        waveform_config_path=_repository_path(
            repository_root,
            representation["waveform_config_path"],
            "representation.waveform_config_path",
        ),
        feature_count=int(representation["feature_count"]),
        nu_values=nu_values,
        gamma_multipliers=gamma_values,
        maximum_false_positive_rate=float(search["maximum_false_positive_rate"]),
        maximum_normal_false_positive_rate=float(
            threshold["maximum_normal_false_positive_rate"]
        ),
        tolerance=float(model["tolerance"]),
        cache_size_mb=float(model["cache_size_mb"]),
        maximum_iterations=int(model["maximum_iterations"]),
    )


def load_experiment_spec(
    config_path: Path, repository_root: Path
) -> OCSVMExperimentSpec:
    """Load and validate the Day 12 development-only experiment contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 12 experiment schema")
    if payload.get("experiment_id") != "day12-ocsvm-development-v1":
        raise ValueError("Unreviewed Day 12 experiment identity")
    if payload.get("protocol_family") != STRICT_DG or payload.get("seed") != 1201:
        raise ValueError("Day 12 protocol or seed differs from the reviewed values")

    roles = payload["roles"]
    expected_roles = {
        "model_fit": ["model_train_source_normal"],
        "hyperparameter_selection": ["model_selection_source"],
        "threshold_fit": ["threshold_calibration_source"],
        "feature_cache": list(DEVELOPMENT_ROLES),
        "prohibited": [
            "normal_validation_source",
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ],
    }
    for field, expected in expected_roles.items():
        if roles.get(field) != expected:
            raise ValueError(f"Unsafe Day 12 role assignment: {field}")

    reporting = payload["reporting"]
    expected_reporting = {
        "development_domain": "source",
        "sections": ["00", "01", "02"],
        "score_rows": ["model_selection_source", "threshold_calibration_source"],
        "report_accuracy_as_headline": False,
        "claim_final_performance": False,
    }
    for field, expected in expected_reporting.items():
        if reporting.get(field) != expected:
            raise ValueError(f"Unsafe Day 12 reporting setting: {field}")

    scope = payload["scope"]
    required_true = {
        "load_benchmark_audio",
        "extract_development_features",
        "train_model",
        "calculate_development_scores",
    }
    if any(scope.get(field) is not True for field in required_true):
        raise ValueError("Required Day 12 experiment scope is disabled")
    prohibited = {
        field
        for field, value in scope.items()
        if field not in required_true and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 12 experiment scope violation: {sorted(prohibited)}")

    source = payload["source"]
    output = payload["output"]
    return OCSVMExperimentSpec(
        repository_root=repository_root,
        experiment_id=str(payload["experiment_id"]),
        protocol_family=str(payload["protocol_family"]),
        seed=int(payload["seed"]),
        model_config_path=_repository_path(
            repository_root, source["model_config_path"], "source.model_config_path"
        ),
        evaluation_config_path=_repository_path(
            repository_root,
            source["evaluation_config_path"],
            "source.evaluation_config_path",
        ),
        leakage_config_path=_repository_path(
            repository_root,
            source["leakage_config_path"],
            "source.leakage_config_path",
        ),
        split_csv_path=_repository_path(
            repository_root, source["split_csv_path"], "source.split_csv_path"
        ),
        split_metadata_path=_repository_path(
            repository_root,
            source["split_metadata_path"],
            "source.split_metadata_path",
        ),
        manifest_csv_path=_repository_path(
            repository_root,
            source["manifest_csv_path"],
            "source.manifest_csv_path",
        ),
        audio_audit_csv_path=_repository_path(
            repository_root,
            source["audio_audit_csv_path"],
            "source.audio_audit_csv_path",
        ),
        run_directory=_repository_path(
            repository_root, output["run_directory"], "output.run_directory"
        ),
        feature_cache_path=_repository_path(
            repository_root,
            output["feature_cache_path"],
            "output.feature_cache_path",
        ),
        feature_cache_metadata_path=_repository_path(
            repository_root,
            output["feature_cache_metadata_path"],
            "output.feature_cache_metadata_path",
        ),
        model_directory=_repository_path(
            repository_root,
            output["model_directory"],
            "output.model_directory",
        ),
        local_score_csv_path=_repository_path(
            repository_root,
            output["local_score_csv_path"],
            "output.local_score_csv_path",
        ),
        local_report_path=_repository_path(
            repository_root,
            output["local_report_path"],
            "output.local_report_path",
        ),
        curated_score_csv_path=_repository_path(
            repository_root,
            output["curated_score_csv_path"],
            "output.curated_score_csv_path",
        ),
        curated_report_path=_repository_path(
            repository_root,
            output["curated_report_path"],
            "output.curated_report_path",
        ),
        sections=tuple(str(value) for value in reporting["sections"]),
    )


def _feature_kernel(feature_spec: FeatureSpec) -> FeatureKernel:
    analysis_window = periodic_hann(feature_spec.window_length_samples)
    mel_filters, _ = mel_filterbank(feature_spec)
    return FeatureKernel(
        analysis_window=analysis_window,
        analysis_window_energy=float(np.sum(analysis_window**2)),
        frequencies=np.fft.rfftfreq(
            feature_spec.n_fft, d=1.0 / feature_spec.sample_rate_hz
        ),
        mel_filters=mel_filters,
        dct_basis=orthonormal_dct2_basis(
            feature_spec.mel_band_count, feature_spec.mfcc_coefficient_count
        ),
    )


def extract_feature_vector_fast(
    samples: np.ndarray, feature_spec: FeatureSpec, kernel: FeatureKernel
) -> tuple[tuple[str, ...], np.ndarray]:
    """Reproduce Day 9 features while reusing constant transforms."""

    raw_frames = frame_samples(
        samples,
        feature_spec.window_length_samples,
        feature_spec.hop_length_samples,
    )
    transformed = np.fft.rfft(
        raw_frames * kernel.analysis_window,
        n=feature_spec.n_fft,
        axis=1,
    )
    power = (np.abs(transformed) ** 2) / kernel.analysis_window_energy
    mel_power = power @ kernel.mel_filters.T
    log_mel = 10.0 * np.log10(
        np.maximum(mel_power, feature_spec.minimum_power)
    )
    mfcc = log_mel @ kernel.dct_basis.T
    frame_features = calculate_frame_features(
        raw_frames, power, kernel.frequencies, feature_spec
    )
    return summarize_features(log_mel, mfcc, frame_features, feature_spec)


def fit_standardizer(training_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit an explicit population standardizer on training rows only."""

    values = np.asarray(training_features, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        raise ValueError("Training feature matrix has an invalid shape")
    if not np.all(np.isfinite(values)):
        raise ValueError("Training feature matrix contains non-finite values")
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return mean, scale


def apply_standardizer(
    features: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or mean.shape != scale.shape or values.shape[1:] != mean.shape:
        raise ValueError("Standardizer and feature dimensions differ")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(mean)):
        raise ValueError("Standardization inputs must be finite")
    if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
        raise ValueError("Standardizer scales must be finite and positive")
    result = (values - mean) / scale
    if not np.all(np.isfinite(result)):
        raise ValueError("Standardized features are non-finite")
    return result


def aggregate_recording_scores(
    file_ids: Sequence[str], window_scores: Sequence[float]
) -> Mapping[str, float]:
    """Calculate one arithmetic-mean anomaly score per parent recording."""

    ids = np.asarray(file_ids)
    scores = np.asarray(window_scores, dtype=np.float64)
    if ids.ndim != 1 or scores.ndim != 1 or ids.size == 0 or ids.size != scores.size:
        raise ValueError("Window score identities and values must align")
    if any(not str(value) for value in ids) or not np.all(np.isfinite(scores)):
        raise ValueError("Window scores require non-blank IDs and finite values")
    grouped: dict[str, list[float]] = defaultdict(list)
    for file_id, score in zip(ids, scores, strict=True):
        grouped[str(file_id)].append(float(score))
    return {
        file_id: float(np.mean(values, dtype=np.float64))
        for file_id, values in sorted(grouped.items())
    }


def select_candidate(candidate_results: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    """Select one global candidate with a frozen deterministic tie-break."""

    if not candidate_results:
        raise ValueError("Candidate search cannot be empty")
    required = {"nu", "gamma_multiplier", "macro_section_roc_auc", "macro_section_standardized_pauc"}
    for result in candidate_results:
        if not required.issubset(result):
            raise ValueError("Candidate result is incomplete")
        if any(
            not math.isfinite(float(result[field]))
            for field in required
        ):
            raise ValueError("Candidate result contains a non-finite value")
    return min(
        candidate_results,
        key=lambda result: (
            -float(result["macro_section_roc_auc"]),
            -float(result["macro_section_standardized_pauc"]),
            float(result["nu"]),
            abs(float(result["gamma_multiplier"]) - 1.0),
            float(result["gamma_multiplier"]),
        ),
    )


def validate_development_recordings(
    recordings: Iterable[RecordingIdentity],
) -> Mapping[str, object]:
    """Reject any protected role before raw audio or features are accessed."""

    rows = tuple(recordings)
    if not rows:
        raise ValueError("Day 12 development selection cannot be empty")
    roles = {row.split_role for row in rows}
    unexpected = roles - set(DEVELOPMENT_ROLES)
    if unexpected:
        raise ValueError(f"Protected role entered Day 12: {sorted(unexpected)}")
    if any(row.domain != "source" for row in rows):
        raise ValueError("Day 12 strict development selection must remain source-only")
    training = [row for row in rows if row.split_role == "model_train_source_normal"]
    if any(row.condition_label != "normal" for row in training):
        raise ValueError("Anomaly entered One-Class SVM training")
    return {
        "recording_count": len(rows),
        "role_counts": dict(sorted(Counter(row.split_role for row in rows).items())),
        "section_counts": dict(sorted(Counter(row.section for row in rows).items())),
        "domain_counts": dict(sorted(Counter(row.domain for row in rows).items())),
        "final_test_recording_count": 0,
    }


def _decode_numpy_pcm16(
    waveform_spec: WaveformSpec,
    recording: RecordingIdentity,
    audit_row: Mapping[str, str],
) -> np.ndarray:
    """Hash-check and decode the audited mono PCM16 recording using NumPy."""

    if audit_row.get("file_id") != recording.file_id:
        raise ValueError("Audit and split recording IDs differ")
    if audit_row.get("relative_path") != recording.relative_path:
        raise ValueError("Audit and split recording paths differ")
    if audit_row.get("integrity_status") != "verified" or audit_row.get("decode_status") != "ok":
        raise ValueError("Recording did not pass the frozen decoded-audio audit")
    if audit_row.get("observed_file_sha256") != recording.file_sha256:
        raise ValueError("Audit and split hashes differ")
    raw_root = waveform_spec.raw_root_path.resolve()
    path = waveform_spec.raw_root_path / Path(recording.relative_path)
    try:
        path.resolve(strict=False).relative_to(raw_root)
    except ValueError as exc:
        raise ValueError("Recording path resolves outside the raw root") from exc
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Recording is missing or unsafe: {recording.file_id}")
    if path.stat().st_size != int(audit_row["observed_file_size_bytes"]):
        raise ValueError("Recording size differs from its audit")
    if sha256_file(path, waveform_spec.hash_chunk_bytes) != recording.file_sha256:
        raise ValueError("Recording bytes differ from the frozen split")
    with wave.open(str(path), "rb") as stream:
        if stream.getcomptype() != "NONE":
            raise ValueError("Compressed WAV is not supported")
        channels = stream.getnchannels()
        width = stream.getsampwidth()
        sample_rate = stream.getframerate()
        frames = stream.getnframes()
        payload = stream.readframes(frames)
        if stream.readframes(1):
            raise ValueError("WAV contains undeclared trailing frames")
    if channels != 1 or width != 2 or sample_rate != 16_000:
        raise ValueError("Recording differs from the frozen mono PCM16/16 kHz policy")
    if frames != int(audit_row["frame_count"]) or len(payload) != frames * 2:
        raise ValueError("Decoded frame count differs from the audit")
    pcm = np.frombuffer(payload, dtype="<i2")
    samples = pcm.astype(np.float64) / 32_768.0
    if samples.shape != (frames,) or not np.all(np.isfinite(samples)):
        raise ValueError("Decoded waveform has invalid values")
    if np.min(samples) < -1.0 or np.max(samples) >= 1.0:
        raise ValueError("Decoded waveform lies outside the reviewed range")
    return samples


def _npy_bytes(array: np.ndarray) -> bytes:
    stream = BytesIO()
    np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)
    return stream.getvalue()


def _deterministic_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, array in sorted(arrays.items()):
            info = ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, _npy_bytes(array), compresslevel=9)
    return stream.getvalue()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, payload: str) -> None:
    _atomic_write_bytes(path, payload.encode("utf-8"))


def _artifact_id(feature_config_id: str, file_id: str, window_index: int) -> str:
    value = f"{feature_config_id}\0{file_id}\0{window_index}".encode("utf-8")
    return f"argus-development-feature-{hashlib.sha256(value).hexdigest()}"


def _cache_arrays(cache: FeatureCache) -> Mapping[str, np.ndarray]:
    return {
        "features": cache.features,
        "feature_names": np.asarray(cache.feature_names),
        "artifact_ids": cache.artifact_ids,
        "file_ids": cache.file_ids,
        "file_sha256s": cache.file_sha256s,
        "lineages": cache.lineages,
        "roles": cache.roles,
        "access_classes": cache.access_classes,
        "sections": cache.sections,
        "domains": cache.domains,
        "conditions": cache.conditions,
        "labels": cache.labels,
        "window_indices": cache.window_indices,
    }


def load_feature_cache(path: Path) -> FeatureCache:
    """Load the non-pickle deterministic development feature cache."""

    with np.load(path, allow_pickle=False) as payload:
        names = set(payload.files)
        expected = set(_cache_arrays(
            FeatureCache(
                features=np.empty((0, 0)),
                feature_names=(),
                artifact_ids=np.empty(0),
                file_ids=np.empty(0),
                file_sha256s=np.empty(0),
                lineages=np.empty(0),
                roles=np.empty(0),
                access_classes=np.empty(0),
                sections=np.empty(0),
                domains=np.empty(0),
                conditions=np.empty(0),
                labels=np.empty(0),
                window_indices=np.empty(0),
            )
        ))
        if names != expected:
            raise ValueError("Development feature cache members differ from schema")
        cache = FeatureCache(
            features=np.asarray(payload["features"], dtype=np.float64),
            feature_names=tuple(str(value) for value in payload["feature_names"]),
            artifact_ids=np.asarray(payload["artifact_ids"]),
            file_ids=np.asarray(payload["file_ids"]),
            file_sha256s=np.asarray(payload["file_sha256s"]),
            lineages=np.asarray(payload["lineages"]),
            roles=np.asarray(payload["roles"]),
            access_classes=np.asarray(payload["access_classes"]),
            sections=np.asarray(payload["sections"]),
            domains=np.asarray(payload["domains"]),
            conditions=np.asarray(payload["conditions"]),
            labels=np.asarray(payload["labels"], dtype=np.int64),
            window_indices=np.asarray(payload["window_indices"], dtype=np.int64),
        )
    row_count = cache.features.shape[0]
    if cache.features.ndim != 2 or cache.features.shape[1] != 166:
        raise ValueError("Development feature cache has an invalid matrix shape")
    arrays = (
        cache.artifact_ids,
        cache.file_ids,
        cache.file_sha256s,
        cache.lineages,
        cache.roles,
        cache.access_classes,
        cache.sections,
        cache.domains,
        cache.conditions,
        cache.labels,
        cache.window_indices,
    )
    if any(array.shape != (row_count,) for array in arrays):
        raise ValueError("Development feature cache columns have unequal lengths")
    if not np.all(np.isfinite(cache.features)):
        raise ValueError("Development feature cache contains non-finite values")
    if set(str(value) for value in cache.roles) - set(DEVELOPMENT_ROLES):
        raise ValueError("Development feature cache contains a protected role")
    return cache


def build_feature_cache(
    model_spec: OCSVMModelSpec,
    experiment_spec: OCSVMExperimentSpec,
    *,
    progress: Callable[[str], None] | None = None,
) -> tuple[FeatureCache, Mapping[str, object]]:
    """Extract all and only model-fit, selection, and calibration features."""

    _require_exact_runtime()
    feature_spec = load_feature_spec(
        model_spec.feature_config_path, model_spec.repository_root
    )
    waveform_spec = load_waveform_spec(
        model_spec.waveform_config_path, model_spec.repository_root
    )
    leakage_spec = load_leakage_spec(
        experiment_spec.leakage_config_path, model_spec.repository_root
    )
    if leakage_spec.split_csv_path.resolve() != experiment_spec.split_csv_path.resolve():
        raise ValueError("Experiment and leakage split paths differ")
    if waveform_spec.split_csv_path.resolve() != experiment_spec.split_csv_path.resolve():
        raise ValueError("Experiment and waveform split paths differ")
    recording_rows, split_metadata, _ = load_and_validate_recordings(leakage_spec)
    recordings = recording_index(recording_rows)
    selected = tuple(
        sorted(
            (row for row in recording_rows if row.split_role in DEVELOPMENT_ROLES),
            key=lambda row: (DEVELOPMENT_ROLES.index(row.split_role), row.section, row.file_id),
        )
    )
    selection_summary = validate_development_recordings(selected)
    selected_ids = [row.file_id for row in selected]
    authorization = authorize_operation(
        leakage_spec,
        recordings,
        operation="development_cache_write",
        protocol_family=STRICT_DG,
        input_file_ids=selected_ids,
    )
    training_ids = [row.file_id for row in selected if row.split_role == "model_train_source_normal"]
    selection_ids = [row.file_id for row in selected if row.split_role == "model_selection_source"]
    calibration_rows = [row for row in selected if row.split_role == "threshold_calibration_source"]
    calibration_normal_ids = [row.file_id for row in calibration_rows if row.condition_label == "normal"]
    operation_authorizations = {
        "model_fitting": authorize_operation(
            leakage_spec,
            recordings,
            operation="model_fitting",
            protocol_family=STRICT_DG,
            input_file_ids=training_ids,
        ),
        "normalization_fitting": authorize_operation(
            leakage_spec,
            recordings,
            operation="normalization_fitting",
            protocol_family=STRICT_DG,
            input_file_ids=training_ids,
        ),
        "hyperparameter_selection": authorize_operation(
            leakage_spec,
            recordings,
            operation="hyperparameter_selection",
            protocol_family=STRICT_DG,
            input_file_ids=selection_ids,
        ),
        "normal_only_threshold_fitting": authorize_operation(
            leakage_spec,
            recordings,
            operation="normal_only_threshold_fitting",
            protocol_family=STRICT_DG,
            input_file_ids=calibration_normal_ids,
        ),
        "threshold_diagnostics": authorize_operation(
            leakage_spec,
            recordings,
            operation="threshold_diagnostics",
            protocol_family=STRICT_DG,
            input_file_ids=[row.file_id for row in calibration_rows],
        ),
    }
    audit, audit_metadata = _load_audit(waveform_spec)
    kernel = _feature_kernel(feature_spec)
    feature_vectors: list[np.ndarray] = []
    feature_names: tuple[str, ...] | None = None
    artifact_ids: list[str] = []
    file_ids: list[str] = []
    file_hashes: list[str] = []
    lineages: list[str] = []
    roles: list[str] = []
    access_classes: list[str] = []
    sections: list[str] = []
    domains: list[str] = []
    conditions: list[str] = []
    labels: list[int] = []
    window_indices: list[int] = []
    derivative_rows: list[Mapping[str, object]] = []
    for recording_number, recording in enumerate(selected, start=1):
        samples = _decode_numpy_pcm16(waveform_spec, recording, audit[recording.file_id])
        bounds = calculate_window_bounds(
            samples.size,
            waveform_spec.window_samples,
            waveform_spec.hop_samples,
            waveform_spec.tail_policy,
        )
        for bound in bounds:
            names, vector = extract_feature_vector_fast(
                samples[bound.start_sample : bound.end_sample],
                feature_spec,
                kernel,
            )
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise AssertionError("Feature names changed within the cache")
            artifact_id = _artifact_id(
                feature_spec.feature_config_id,
                recording.file_id,
                bound.window_index,
            )
            feature_vectors.append(vector)
            artifact_ids.append(artifact_id)
            file_ids.append(recording.file_id)
            file_hashes.append(recording.file_sha256)
            lineages.append(recording.parent_recording_lineage)
            roles.append(recording.split_role)
            access_classes.append(recording.access_class)
            sections.append(recording.section)
            domains.append(recording.domain)
            conditions.append(recording.condition_label)
            labels.append(1 if recording.condition_label == "anomaly" else 0)
            window_indices.append(bound.window_index)
            derivative_rows.append(
                {
                    "artifact_id": artifact_id,
                    "artifact_kind": "handcrafted_feature_vector",
                    "parent_file_id": recording.file_id,
                    "parent_file_sha256": recording.file_sha256,
                    "parent_recording_lineage": recording.parent_recording_lineage,
                    "inherited_split_role": recording.split_role,
                    "inherited_access_class": recording.access_class,
                }
            )
        if progress is not None and (
            recording_number % 100 == 0 or recording_number == len(selected)
        ):
            progress(
                f"features: {recording_number}/{len(selected)} recordings; "
                f"{len(feature_vectors)} windows"
            )
    if feature_names is None:
        raise AssertionError("Feature extraction produced no rows")
    derivative_summary = validate_derivative_records(
        leakage_spec,
        recordings,
        derivative_rows,
        operation="development_cache_write",
        protocol_family=STRICT_DG,
    )
    cache = FeatureCache(
        features=np.vstack(feature_vectors).astype(np.float64, copy=False),
        feature_names=feature_names,
        artifact_ids=np.asarray(artifact_ids),
        file_ids=np.asarray(file_ids),
        file_sha256s=np.asarray(file_hashes),
        lineages=np.asarray(lineages),
        roles=np.asarray(roles),
        access_classes=np.asarray(access_classes),
        sections=np.asarray(sections),
        domains=np.asarray(domains),
        conditions=np.asarray(conditions),
        labels=np.asarray(labels, dtype=np.int64),
        window_indices=np.asarray(window_indices, dtype=np.int64),
    )
    cache_bytes = _deterministic_npz_bytes(_cache_arrays(cache))
    _atomic_write_bytes(experiment_spec.feature_cache_path, cache_bytes)
    module_path = Path(__file__).resolve()
    metadata = {
        "schema_version": 1,
        "evidence_type": "development_handcrafted_feature_cache_metadata",
        "experiment_id": experiment_spec.experiment_id,
        "builder": {
            "module_path": _portable_path(module_path, model_spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "model_config_path": _portable_path(
                experiment_spec.model_config_path, model_spec.repository_root
            ),
            "model_config_sha256": sha256_text_lf(experiment_spec.model_config_path),
            "experiment_config_path": _portable_path(
                config_path := model_spec.repository_root
                / "configs/experiments/day12_ocsvm_development_v1.toml",
                model_spec.repository_root,
            ),
            "experiment_config_sha256": sha256_text_lf(config_path),
            "runtime_dependencies": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "deterministic_runtime_timestamp_omitted": True,
        },
        "source": {
            "feature_config_path": _portable_path(
                model_spec.feature_config_path, model_spec.repository_root
            ),
            "feature_config_sha256": sha256_text_lf(model_spec.feature_config_path),
            "waveform_config_path": _portable_path(
                model_spec.waveform_config_path, model_spec.repository_root
            ),
            "waveform_config_sha256": sha256_text_lf(model_spec.waveform_config_path),
            "leakage_config_path": _portable_path(
                experiment_spec.leakage_config_path, model_spec.repository_root
            ),
            "leakage_config_sha256": sha256_text_lf(experiment_spec.leakage_config_path),
            "split_csv_path": _portable_path(
                experiment_spec.split_csv_path, model_spec.repository_root
            ),
            "split_csv_sha256": sha256_text_lf(experiment_spec.split_csv_path),
            "audio_audit_csv_path": _portable_path(
                waveform_spec.audit_csv_path, model_spec.repository_root
            ),
            "audio_audit_csv_sha256": sha256_text_lf(waveform_spec.audit_csv_path),
            "audit_metadata_status": audit_metadata["overall_status"],
        },
        "selection": {
            **selection_summary,
            "recording_ids_sha256": membership_sha256(selected_ids),
            "operation_authorization": authorization,
            "operation_authorizations": operation_authorizations,
        },
        "cache": {
            "path": _portable_path(experiment_spec.feature_cache_path, model_spec.repository_root),
            "sha256": hashlib.sha256(cache_bytes).hexdigest(),
            "feature_matrix_shape": list(cache.features.shape),
            "feature_count": len(cache.feature_names),
            "feature_names_sha256": hashlib.sha256(
                "\n".join(cache.feature_names).encode("utf-8")
            ).hexdigest(),
            "recording_count": len(set(file_ids)),
            "window_count": len(file_ids),
            "windows_per_recording_counts": dict(
                sorted(Counter(Counter(file_ids).values()).items())
            ),
            "role_window_counts": dict(sorted(Counter(roles).items())),
            "section_window_counts": dict(sorted(Counter(sections).items())),
            "non_finite_feature_count": 0,
        },
        "leakage_guard": derivative_summary,
        "scope_guard": {
            "benchmark_development_audio_loaded": True,
            "model_train_recordings_loaded": len(training_ids),
            "model_selection_recordings_loaded": len(selection_ids),
            "threshold_calibration_recordings_loaded": len(calibration_rows),
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_test_audio_accessed": False,
            "final_test_features_calculated": False,
            "final_test_scores_calculated": False,
        },
    }
    _atomic_write_text(
        experiment_spec.feature_cache_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return cache, metadata


def load_or_build_feature_cache(
    model_spec: OCSVMModelSpec,
    experiment_spec: OCSVMExperimentSpec,
    *,
    rebuild: bool,
    progress: Callable[[str], None] | None = None,
) -> tuple[FeatureCache, Mapping[str, object]]:
    """Reuse only a hash-checked cache built by the current code/configuration."""

    if rebuild or not (
        experiment_spec.feature_cache_path.is_file()
        and experiment_spec.feature_cache_metadata_path.is_file()
    ):
        return build_feature_cache(model_spec, experiment_spec, progress=progress)
    metadata = json.loads(
        experiment_spec.feature_cache_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.get("evidence_type") != "development_handcrafted_feature_cache_metadata":
        raise ValueError("Feature cache metadata has an invalid evidence type")
    checks = {
        metadata["builder"]["module_sha256"]: sha256_text_lf(Path(__file__).resolve()),
        metadata["builder"]["model_config_sha256"]: sha256_text_lf(
            experiment_spec.model_config_path
        ),
        metadata["source"]["feature_config_sha256"]: sha256_text_lf(
            model_spec.feature_config_path
        ),
        metadata["source"]["waveform_config_sha256"]: sha256_text_lf(
            model_spec.waveform_config_path
        ),
        metadata["source"]["leakage_config_sha256"]: sha256_text_lf(
            experiment_spec.leakage_config_path
        ),
        metadata["source"]["split_csv_sha256"]: sha256_text_lf(
            experiment_spec.split_csv_path
        ),
        metadata["source"]["audio_audit_csv_sha256"]: sha256_text_lf(
            experiment_spec.audio_audit_csv_path
        ),
    }
    if any(expected != observed for expected, observed in checks.items()):
        raise ValueError("Feature cache provenance differs from current sources")
    if hashlib.sha256(experiment_spec.feature_cache_path.read_bytes()).hexdigest() != metadata["cache"]["sha256"]:
        raise ValueError("Feature cache bytes differ from metadata")
    cache = load_feature_cache(experiment_spec.feature_cache_path)
    if list(cache.features.shape) != metadata["cache"]["feature_matrix_shape"]:
        raise ValueError("Feature cache shape differs from metadata")
    return cache, metadata


def _window_mask(cache: FeatureCache, *, role: str, section: str) -> np.ndarray:
    return (cache.roles == role) & (cache.sections == section)


def fit_section_models(
    cache: FeatureCache,
    model_spec: OCSVMModelSpec,
    *,
    nu: float,
    gamma_multiplier: float,
) -> Mapping[str, SectionModel]:
    """Fit section-specific scalers and OCSVMs from normal training windows."""

    models: dict[str, SectionModel] = {}
    gamma = gamma_multiplier / model_spec.feature_count
    for section in SECTIONS:
        mask = _window_mask(cache, role="model_train_source_normal", section=section)
        if not np.any(mask):
            raise ValueError(f"No training windows for section {section}")
        if set(cache.conditions[mask]) != {"normal"} or set(cache.domains[mask]) != {"source"}:
            raise ValueError("OCSVM fit contains non-source-normal data")
        mean, scale = fit_standardizer(cache.features[mask])
        training = apply_standardizer(cache.features[mask], mean, scale)
        estimator = OneClassSVM(
            kernel="rbf",
            nu=nu,
            gamma=gamma,
            shrinking=True,
            tol=model_spec.tolerance,
            cache_size=model_spec.cache_size_mb,
            max_iter=model_spec.maximum_iterations,
        )
        estimator.fit(training)
        if estimator.fit_status_ != 0:
            raise RuntimeError(f"OCSVM fit failed for section {section}")
        models[section] = SectionModel(section, mean, scale, estimator)
    return models


def score_role_recordings(
    cache: FeatureCache,
    models: Mapping[str, SectionModel],
    *,
    role: str,
) -> tuple[Mapping[str, object], ...]:
    """Calculate one mean window anomaly score per recording in a named role."""

    rows: list[Mapping[str, object]] = []
    for section in SECTIONS:
        mask = _window_mask(cache, role=role, section=section)
        if not np.any(mask):
            raise ValueError(f"No {role} windows for section {section}")
        model = models[section]
        standardized = apply_standardizer(
            cache.features[mask], model.mean, model.scale
        )
        window_scores = -model.estimator.decision_function(standardized)
        aggregated = aggregate_recording_scores(cache.file_ids[mask], window_scores)
        for file_id, score in aggregated.items():
            row_mask = mask & (cache.file_ids == file_id)
            indices = np.flatnonzero(row_mask)
            first = int(indices[0])
            identity_fields = {
                "section": str(cache.sections[first]),
                "domain": str(cache.domains[first]),
                "condition_label": str(cache.conditions[first]),
                "label": int(cache.labels[first]),
                "split_role": str(cache.roles[first]),
                "parent_file_sha256": str(cache.file_sha256s[first]),
                "parent_recording_lineage": str(cache.lineages[first]),
                "inherited_access_class": str(cache.access_classes[first]),
            }
            for index in indices:
                if any(
                    str(cache.sections[index]) != identity_fields["section"]
                    or str(cache.domains[index]) != identity_fields["domain"]
                    or str(cache.conditions[index]) != identity_fields["condition_label"]
                    or int(cache.labels[index]) != identity_fields["label"]
                    or str(cache.roles[index]) != identity_fields["split_role"]
                    for _ in (0,)
                ):
                    raise ValueError("Windows disagree on parent recording identity")
            rows.append(
                {
                    "record_id": file_id,
                    **identity_fields,
                    "window_count": int(indices.size),
                    "score": float(score),
                }
            )
    return tuple(sorted(rows, key=lambda row: (str(row["section"]), str(row["record_id"]))))


def _group_auc(rows: Sequence[Mapping[str, object]], maximum_fpr: float) -> Mapping[str, float]:
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    pauc = partial_roc_auc_binary(labels, scores, maximum_fpr)
    return {
        "roc_auc": roc_auc_binary(labels, scores),
        "raw_pauc": float(pauc["raw_area"]),
        "standardized_pauc": float(pauc["standardized_area"]),
    }


def evaluate_candidate(
    score_rows: Sequence[Mapping[str, object]],
    *,
    nu: float,
    gamma_multiplier: float,
    maximum_fpr: float,
) -> Mapping[str, object]:
    section_metrics = {
        section: _group_auc(
            [row for row in score_rows if row["section"] == section], maximum_fpr
        )
        for section in SECTIONS
    }
    return {
        "nu": nu,
        "gamma_multiplier": gamma_multiplier,
        "gamma": gamma_multiplier / 166.0,
        "macro_section_roc_auc": float(
            np.mean([section_metrics[section]["roc_auc"] for section in SECTIONS])
        ),
        "macro_section_standardized_pauc": float(
            np.mean(
                [section_metrics[section]["standardized_pauc"] for section in SECTIONS]
            )
        ),
        "overall_descriptive": _group_auc(score_rows, maximum_fpr),
        "section_metrics": section_metrics,
    }


def _score_distribution(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for condition in ("normal", "anomaly"):
        scores = np.asarray(
            [float(row["score"]) for row in rows if row["condition_label"] == condition],
            dtype=np.float64,
        )
        if scores.size == 0:
            raise ValueError(f"Missing {condition} score distribution")
        quantiles = np.quantile(scores, [0.0, 0.25, 0.5, 0.75, 1.0], method="linear")
        result[condition] = {
            "count": int(scores.size),
            "minimum": float(np.min(scores)),
            "maximum": float(np.max(scores)),
            "mean": float(np.mean(scores)),
            "standard_deviation_ddof_0": float(np.std(scores, ddof=0)),
            "quantiles": {
                name: float(value)
                for name, value in zip(
                    ("0.00", "0.25", "0.50", "0.75", "1.00"),
                    quantiles,
                    strict=True,
                )
            },
        }
    return result


def _serialize_scores(rows: Sequence[Mapping[str, object]]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=SCORE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda item: (str(item["split_role"]), str(item["section"]), str(item["record_id"]))):
        writer.writerow(
            {
                "record_id": row["record_id"],
                "section": row["section"],
                "domain": row["domain"],
                "condition_label": row["condition_label"],
                "label": row["label"],
                "split_role": row["split_role"],
                "window_count": row["window_count"],
                "score": f"{float(row['score']):.17g}",
            }
        )
    return stream.getvalue()


def validate_score_provenance(
    experiment_spec: OCSVMExperimentSpec,
    rows: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Rejoin every recording score to the split and authorize its purpose."""

    if not rows:
        raise ValueError("Development score rows cannot be empty")
    leakage_spec = load_leakage_spec(
        experiment_spec.leakage_config_path, experiment_spec.repository_root
    )
    recording_rows, _, _ = load_and_validate_recordings(leakage_spec)
    recordings = recording_index(recording_rows)
    summaries: dict[str, object] = {}
    operation_by_role = {
        "model_selection_source": "hyperparameter_selection",
        "threshold_calibration_source": "threshold_diagnostics",
    }
    observed_roles = {str(row.get("split_role", "")) for row in rows}
    if observed_roles != set(operation_by_role):
        raise ValueError("Score rows differ from the two reviewed development roles")
    for role, operation in operation_by_role.items():
        role_rows = [row for row in rows if row["split_role"] == role]
        derivative_rows: list[Mapping[str, object]] = []
        for row in role_rows:
            file_id = str(row["record_id"])
            if file_id not in recordings:
                raise ValueError(f"Score has unknown parent recording: {file_id}")
            parent = recordings[file_id]
            expected = {
                "section": parent.section,
                "domain": parent.domain,
                "condition_label": parent.condition_label,
                "label": 1 if parent.condition_label == "anomaly" else 0,
                "split_role": parent.split_role,
                "parent_file_sha256": parent.file_sha256,
                "parent_recording_lineage": parent.parent_recording_lineage,
                "inherited_access_class": parent.access_class,
            }
            for field, expected_value in expected.items():
                if str(row.get(field, "")) != str(expected_value):
                    raise ValueError(
                        f"Score {file_id} does not inherit {field} from its parent"
                    )
            artifact_payload = (
                f"{experiment_spec.experiment_id}\0{role}\0{file_id}".encode("utf-8")
            )
            derivative_rows.append(
                {
                    "artifact_id": "argus-recording-score-"
                    + hashlib.sha256(artifact_payload).hexdigest(),
                    "artifact_kind": "recording_anomaly_score",
                    "parent_file_id": file_id,
                    "parent_file_sha256": parent.file_sha256,
                    "parent_recording_lineage": parent.parent_recording_lineage,
                    "inherited_split_role": parent.split_role,
                    "inherited_access_class": parent.access_class,
                }
            )
        summaries[role] = validate_derivative_records(
            leakage_spec,
            recordings,
            derivative_rows,
            operation=operation,
            protocol_family=STRICT_DG,
        )
    return summaries


def _git_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().lower()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "git_commit": commit,
        "working_tree_clean": not status,
        "code_state": (
            "clean_reproducible_run"
            if not status
            else "precommit_development_run_requires_clean_rerun_before_freeze"
        ),
    }


def run_development_baseline(
    model_spec: OCSVMModelSpec,
    experiment_spec: OCSVMExperimentSpec,
    experiment_config_path: Path,
    *,
    rebuild_features: bool,
    progress: Callable[[str], None] | None = None,
) -> Mapping[str, object]:
    """Run the development-only OCSVM search, calibration, and reporting path."""

    _require_exact_runtime()
    cache, cache_metadata = load_or_build_feature_cache(
        model_spec,
        experiment_spec,
        rebuild=rebuild_features,
        progress=progress,
    )
    candidate_results: list[Mapping[str, object]] = []
    candidate_models: dict[tuple[float, float], Mapping[str, SectionModel]] = {}
    for nu in model_spec.nu_values:
        for multiplier in model_spec.gamma_multipliers:
            if progress is not None:
                progress(f"search: nu={nu:g}, gamma_multiplier={multiplier:g}")
            models = fit_section_models(
                cache, model_spec, nu=nu, gamma_multiplier=multiplier
            )
            score_rows = score_role_recordings(
                cache, models, role="model_selection_source"
            )
            result = evaluate_candidate(
                score_rows,
                nu=nu,
                gamma_multiplier=multiplier,
                maximum_fpr=model_spec.maximum_false_positive_rate,
            )
            candidate_results.append(result)
            candidate_models[(nu, multiplier)] = models
    selected = select_candidate(candidate_results)
    selected_key = (float(selected["nu"]), float(selected["gamma_multiplier"]))
    models = candidate_models[selected_key]
    selection_scores = score_role_recordings(
        cache, models, role="model_selection_source"
    )
    calibration_scores = score_role_recordings(
        cache, models, role="threshold_calibration_source"
    )
    calibration_normal = tuple(
        ScoreRecord(
            record_id=str(row["record_id"]),
            fixture_partition="threshold_calibration",
            domain=str(row["domain"]),
            section=str(row["section"]),
            condition_label=str(row["condition_label"]),
            label=int(row["label"]),
            score=float(row["score"]),
            data_role=str(row["split_role"]),
        )
        for row in calibration_scores
        if row["condition_label"] == "normal"
    )
    threshold = fit_conservative_normal_threshold(
        calibration_normal, model_spec.maximum_normal_false_positive_rate
    )
    threshold_value = float(threshold["threshold"])
    calibration_metrics = {
        "overall": {
            **_group_auc(calibration_scores, model_spec.maximum_false_positive_rate),
            "thresholded": threshold_metrics_binary(
                [int(row["label"]) for row in calibration_scores],
                [float(row["score"]) for row in calibration_scores],
                threshold_value,
            ),
            "score_distributions": _score_distribution(calibration_scores),
        },
        "sections": {
            section: {
                **_group_auc(
                    [row for row in calibration_scores if row["section"] == section],
                    model_spec.maximum_false_positive_rate,
                ),
                "thresholded": threshold_metrics_binary(
                    [int(row["label"]) for row in calibration_scores if row["section"] == section],
                    [float(row["score"]) for row in calibration_scores if row["section"] == section],
                    threshold_value,
                ),
                "score_distributions": _score_distribution(
                    [row for row in calibration_scores if row["section"] == section]
                ),
            }
            for section in SECTIONS
        },
    }
    score_rows = tuple(selection_scores) + tuple(calibration_scores)
    score_provenance = validate_score_provenance(experiment_spec, score_rows)
    score_text = _serialize_scores(score_rows)
    score_sha256 = hashlib.sha256(score_text.encode("utf-8")).hexdigest()
    _atomic_write_text(experiment_spec.local_score_csv_path, score_text)
    _atomic_write_text(experiment_spec.curated_score_csv_path, score_text)

    model_artifacts: dict[str, object] = {}
    experiment_spec.model_directory.mkdir(parents=True, exist_ok=True)
    for section, model in sorted(models.items()):
        path = experiment_spec.model_directory / f"section_{section}.joblib"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
        try:
            joblib.dump(
                {
                    "section": section,
                    "mean": model.mean,
                    "scale": model.scale,
                    "estimator": model.estimator,
                    "feature_names": cache.feature_names,
                },
                temporary,
                compress=3,
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        model_artifacts[section] = {
            "path": _portable_path(path, model_spec.repository_root),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "support_vector_count": int(model.estimator.support_vectors_.shape[0]),
            "training_window_count": int(
                np.sum(_window_mask(cache, role="model_train_source_normal", section=section))
            ),
        }

    module_path = Path(__file__).resolve()
    git_state = _git_state(model_spec.repository_root)
    report = {
        "schema_version": 1,
        "evidence_type": "development_only_handcrafted_ocsvm_baseline",
        "experiment_id": experiment_spec.experiment_id,
        "run_status": (
            "development_result_requires_clean_commit_rerun"
            if not git_state["working_tree_clean"]
            else "clean_development_result"
        ),
        "question": "Can a training-normal-only handcrafted OCSVM rank held-out source development anomalies above normals?",
        "builder": {
            **git_state,
            "module_path": _portable_path(module_path, model_spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "experiment_config_path": _portable_path(
                experiment_config_path, model_spec.repository_root
            ),
            "experiment_config_sha256": sha256_text_lf(experiment_config_path),
            "model_config_path": _portable_path(
                experiment_spec.model_config_path, model_spec.repository_root
            ),
            "model_config_sha256": sha256_text_lf(experiment_spec.model_config_path),
            "seed": model_spec.seed,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
                "platform_system": platform.system(),
                "platform_machine": platform.machine(),
                "logical_cpu_count": os.cpu_count(),
            },
        },
        "data": {
            "feature_cache_metadata_path": _portable_path(
                experiment_spec.feature_cache_metadata_path, model_spec.repository_root
            ),
            "feature_cache_sha256": cache_metadata["cache"]["sha256"],
            "feature_matrix_shape": list(cache.features.shape),
            "recording_role_counts": cache_metadata["selection"]["role_counts"],
            "window_role_counts": cache_metadata["cache"]["role_window_counts"],
            "score_csv_path": _portable_path(
                experiment_spec.curated_score_csv_path, model_spec.repository_root
            ),
            "score_csv_sha256": score_sha256,
            "score_row_count": len(score_rows),
            "score_provenance": score_provenance,
        },
        "method": {
            "feature_count": model_spec.feature_count,
            "normalization": "per-section training-only population standard score",
            "model": "one RBF OneClassSVM per section",
            "score_direction": "negative decision_function; higher is more anomalous",
            "window_to_recording_aggregation": "arithmetic mean",
            "search_objective": "macro section source model-selection ROC-AUC",
            "candidate_count": len(candidate_results),
            "selected": selected,
            "model_artifacts_local_ignored": model_artifacts,
        },
        "development_results": {
            "model_selection": {
                "role": "model_selection_source",
                "warning": "used for hyperparameter selection; not an unbiased final estimate",
                "selected_candidate_metrics": evaluate_candidate(
                    selection_scores,
                    nu=selected_key[0],
                    gamma_multiplier=selected_key[1],
                    maximum_fpr=model_spec.maximum_false_positive_rate,
                ),
                "candidate_grid": candidate_results,
                "score_distributions": _score_distribution(selection_scores),
            },
            "threshold_calibration": {
                "role": "threshold_calibration_source",
                "warning": "threshold-fit and diagnostic evidence; not final performance",
                "threshold_fit_normal_only": threshold,
                "metrics": calibration_metrics,
            },
            "target_domain": {
                "status": "not_calculated",
                "reason": "all strict target evaluation recordings are protected final test",
            },
        },
        "conclusion_scope": {
            "software_application": "reproducible classical anomaly-scoring baseline pipeline",
            "engineering_contribution": "role-checked extraction, training-only scaling, score lineage, and deterministic artifacts",
            "research_contribution": "not established by this single development run",
            "publication_quality": False,
        },
        "known_limitations": [
            "this is one deterministic development run, not a multiple-seed estimate",
            "model-selection metrics are optimistic because they selected the hyperparameters",
            "threshold-calibration metrics are diagnostic and not final-test performance",
            "target-domain performance is intentionally unknown until the final protocol is frozen",
            "parent-recording lineage remains unknown beyond exact file identity",
            "a dirty working tree requires a clean-commit rerun before this result can be frozen",
        ],
        "scope_guard": {
            "benchmark_development_audio_loaded": True,
            "normal_training_features_fitted": True,
            "model_selection_scores_calculated": True,
            "threshold_fitted_on_normal_calibration_only": True,
            "threshold_calibration_scores_calculated": True,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "final_metrics_calculated": False,
        },
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(experiment_spec.local_report_path, report_text)
    _atomic_write_text(experiment_spec.curated_report_path, report_text)
    return report
