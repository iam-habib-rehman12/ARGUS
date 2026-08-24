"""Deterministic log-mel, MFCC, and handcrafted audio summary features."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4

import numpy as np

from argus.audio.waveform import (
    WINDOW_MANIFEST_COLUMNS,
    WindowBounds,
    decode_verified_waveform,
    extract_window_samples,
    load_waveform_spec,
)
from argus.data.audio_audit import AUDIT_COLUMNS
from argus.data.leakage import (
    STRICT_DG,
    RecordingIdentity,
    load_and_validate_recordings,
    load_leakage_spec,
    recording_index,
    validate_derivative_records,
)
from argus.data.manifest import sha256_text_lf


NUMPY_VERSION = "2.3.5"
LINEAGE_COLUMNS = (
    "artifact_id",
    "artifact_kind",
    "feature_config_id",
    "parent_window_id",
    "parent_file_id",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_split_role",
    "inherited_access_class",
    "section",
    "domain",
    "condition_label",
    "window_index",
    "start_sample",
    "end_sample",
    "sample_rate_hz",
    "stft_frame_count",
    "mel_band_count",
    "mfcc_coefficient_count",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Reviewed Day 9 numerical conventions and source identities."""

    repository_root: Path
    feature_config_id: str
    builder_id: str
    numpy_version: str
    serialization_decimal_places: int
    waveform_config_path: Path
    window_manifest_csv_path: Path
    window_manifest_metadata_path: Path
    leakage_config_path: Path
    sample_rate_hz: int
    n_fft: int
    window_length_samples: int
    hop_length_samples: int
    mel_band_count: int
    minimum_frequency_hz: float
    maximum_frequency_hz: float
    minimum_power: float
    mfcc_coefficient_count: int
    spectral_rolloff_fraction: float
    spectral_epsilon: float
    frame_features: tuple[str, ...]
    output_csv_path: Path
    output_metadata_path: Path


@dataclass(frozen=True)
class FeatureResult:
    """Numerical feature evidence for one waveform window."""

    power_spectrogram: np.ndarray
    log_mel_db: np.ndarray
    mfcc: np.ndarray
    frame_features: Mapping[str, np.ndarray]
    feature_names: tuple[str, ...]
    feature_vector: np.ndarray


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


def load_feature_spec(config_path: Path, repository_root: Path) -> FeatureSpec:
    """Load Day 9 conventions and reject methodological drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported feature schema: {payload.get('schema_version')!r}"
        )
    if payload.get("feature_config_id") != "mimii-due-pump-features-v1":
        raise ValueError("Unreviewed feature configuration identity")
    if payload.get("builder_id") != "argus-logmel-summary-builder-v1":
        raise ValueError("Unreviewed feature builder identity")

    runtime = payload["runtime"]
    if runtime.get("numpy_version") != NUMPY_VERSION:
        raise ValueError("Feature configuration must pin NumPy 2.3.5")
    if runtime.get("calculation_dtype") != "float64":
        raise ValueError("Feature calculations must remain float64")
    decimal_places = int(runtime["serialization_decimal_places"])
    if decimal_places != 9:
        raise ValueError("Feature serialization must remain fixed at 9 decimals")

    stft = payload["stft"]
    expected_stft = {
        "sample_rate_hz": 16_000,
        "n_fft": 1_024,
        "window_length_samples": 400,
        "hop_length_samples": 160,
        "window": "periodic_hann",
        "center": False,
        "pad": False,
        "power": 2.0,
        "power_normalization": "divide_by_window_energy",
    }
    for field, expected in expected_stft.items():
        if stft.get(field) != expected:
            raise ValueError(f"Unsafe or unreviewed STFT convention: {field}")
    if int(stft["n_fft"]) < int(stft["window_length_samples"]):
        raise ValueError("n_fft cannot be shorter than the analysis window")

    mel = payload["mel"]
    expected_mel = {
        "band_count": 64,
        "minimum_frequency_hz": 0.0,
        "maximum_frequency_hz": 8_000.0,
        "scale": "htk",
        "filter_shape": "triangular_peak_one",
        "area_normalization": "none",
    }
    for field, expected in expected_mel.items():
        if mel.get(field) != expected:
            raise ValueError(f"Unsafe or unreviewed mel convention: {field}")

    log_policy = payload["log"]
    expected_log = {
        "conversion": "10_log10_power",
        "minimum_power": 1e-10,
        "reference_power": 1.0,
        "top_db": "none",
    }
    for field, expected in expected_log.items():
        if log_policy.get(field) != expected:
            raise ValueError(f"Unsafe or unreviewed log convention: {field}")

    mfcc = payload["mfcc"]
    expected_mfcc = {
        "coefficient_count": 13,
        "dct_type": 2,
        "normalization": "ortho",
        "include_coefficient_zero": True,
    }
    for field, expected in expected_mfcc.items():
        if mfcc.get(field) != expected:
            raise ValueError(f"Unsafe or unreviewed MFCC convention: {field}")

    summary = payload["summary"]
    if summary.get("statistics") != ["mean", "std"]:
        raise ValueError("Feature summaries must remain mean and population std")
    if summary.get("standard_deviation_ddof") != 0:
        raise ValueError("Feature standard deviation must use ddof=0")
    if summary.get("spectral_rolloff_fraction") != 0.85:
        raise ValueError("Spectral roll-off fraction must remain 0.85")
    if summary.get("spectral_epsilon") != 1e-12:
        raise ValueError("Spectral epsilon must remain 1e-12")
    frame_features = tuple(str(value) for value in summary["frame_features"])
    expected_frame_features = (
        "rms",
        "zero_crossing_rate",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_rolloff_85_hz",
        "spectral_flatness",
    )
    if frame_features != expected_frame_features:
        raise ValueError("Frame summary feature order differs from the reviewed set")

    scope = payload["scope"]
    if scope.get("extract_log_mel") is not True or scope.get(
        "extract_handcrafted_summary"
    ) is not True:
        raise ValueError("Day 9 must enable the reviewed feature extraction")
    prohibited = {
        name
        for name, value in scope.items()
        if name not in {"extract_log_mel", "extract_handcrafted_summary"}
        and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 9 scope violation: {sorted(prohibited)}")

    source = payload["source"]
    output = payload["output"]
    return FeatureSpec(
        repository_root=repository_root,
        feature_config_id=str(payload["feature_config_id"]),
        builder_id=str(payload["builder_id"]),
        numpy_version=str(runtime["numpy_version"]),
        serialization_decimal_places=decimal_places,
        waveform_config_path=_repository_path(
            repository_root,
            source["waveform_config_path"],
            "source.waveform_config_path",
        ),
        window_manifest_csv_path=_repository_path(
            repository_root,
            source["window_manifest_csv_path"],
            "source.window_manifest_csv_path",
        ),
        window_manifest_metadata_path=_repository_path(
            repository_root,
            source["window_manifest_metadata_path"],
            "source.window_manifest_metadata_path",
        ),
        leakage_config_path=_repository_path(
            repository_root,
            source["leakage_config_path"],
            "source.leakage_config_path",
        ),
        sample_rate_hz=int(stft["sample_rate_hz"]),
        n_fft=int(stft["n_fft"]),
        window_length_samples=int(stft["window_length_samples"]),
        hop_length_samples=int(stft["hop_length_samples"]),
        mel_band_count=int(mel["band_count"]),
        minimum_frequency_hz=float(mel["minimum_frequency_hz"]),
        maximum_frequency_hz=float(mel["maximum_frequency_hz"]),
        minimum_power=float(log_policy["minimum_power"]),
        mfcc_coefficient_count=int(mfcc["coefficient_count"]),
        spectral_rolloff_fraction=float(summary["spectral_rolloff_fraction"]),
        spectral_epsilon=float(summary["spectral_epsilon"]),
        frame_features=frame_features,
        output_csv_path=_repository_path(
            repository_root,
            output["feature_csv_path"],
            "output.feature_csv_path",
        ),
        output_metadata_path=_repository_path(
            repository_root, output["metadata_path"], "output.metadata_path"
        ),
    )


def periodic_hann(length: int) -> np.ndarray:
    """Return a periodic Hann window with the formula frozen in code."""

    if length <= 1:
        raise ValueError("Periodic Hann length must be greater than one")
    indices = np.arange(length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * indices / length)


def frame_samples(
    samples: np.ndarray, window_length: int, hop_length: int
) -> np.ndarray:
    """Create non-centered, non-padded, sample-exact analysis frames."""

    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Feature input must be a one-dimensional waveform")
    if not np.all(np.isfinite(values)):
        raise ValueError("Feature input contains non-finite samples")
    if window_length <= 0 or hop_length <= 0:
        raise ValueError("Frame and hop lengths must be positive")
    if values.size < window_length:
        raise ValueError("Waveform window is shorter than one STFT frame")
    views = np.lib.stride_tricks.sliding_window_view(values, window_length)
    return np.array(views[::hop_length], dtype=np.float64, copy=True)


def power_spectrogram(
    samples: np.ndarray, spec: FeatureSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate window-energy-normalized one-sided power spectra."""

    frames = frame_samples(
        samples, spec.window_length_samples, spec.hop_length_samples
    )
    window = periodic_hann(spec.window_length_samples)
    window_energy = float(np.sum(window * window))
    if not window_energy > 0.0:
        raise ValueError("Analysis window has zero energy")
    transformed = np.fft.rfft(frames * window, n=spec.n_fft, axis=1)
    power = (np.abs(transformed) ** 2) / window_energy
    frequencies = np.fft.rfftfreq(spec.n_fft, d=1.0 / spec.sample_rate_hz)
    if power.shape[1] != frequencies.size:
        raise AssertionError("FFT frequency and power shapes differ")
    return power.astype(np.float64, copy=False), frequencies.astype(
        np.float64, copy=False
    )


def hz_to_htk_mel(frequency_hz: np.ndarray | float) -> np.ndarray:
    """Convert hertz to the frozen HTK mel convention."""

    frequencies = np.asarray(frequency_hz, dtype=np.float64)
    if np.any(frequencies < 0.0):
        raise ValueError("Mel conversion does not accept negative frequency")
    return 2595.0 * np.log10(1.0 + frequencies / 700.0)


def htk_mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    """Convert the frozen HTK mel convention back to hertz."""

    values = np.asarray(mel, dtype=np.float64)
    if np.any(values < 0.0):
        raise ValueError("Hertz conversion does not accept negative mel")
    return 700.0 * (np.power(10.0, values / 2595.0) - 1.0)


def mel_filterbank(spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    """Construct peak-one triangular filters on FFT-bin center frequencies."""

    frequencies = np.fft.rfftfreq(spec.n_fft, d=1.0 / spec.sample_rate_hz)
    mel_min = float(hz_to_htk_mel(spec.minimum_frequency_hz).item())
    mel_max = float(hz_to_htk_mel(spec.maximum_frequency_hz).item())
    mel_edges = np.linspace(mel_min, mel_max, spec.mel_band_count + 2)
    hz_edges = htk_mel_to_hz(mel_edges)
    filters = np.zeros((spec.mel_band_count, frequencies.size), dtype=np.float64)
    for band in range(spec.mel_band_count):
        left, center, right = hz_edges[band : band + 3]
        if not left < center < right:
            raise ValueError("Mel filter edges must be strictly increasing")
        rising = (frequencies - left) / (center - left)
        falling = (right - frequencies) / (right - center)
        filters[band] = np.maximum(0.0, np.minimum(rising, falling))
        if not np.any(filters[band] > 0.0):
            raise ValueError(f"Mel band {band} contains no FFT bin")
    return filters, hz_edges[1:-1]


def log_mel_spectrogram(power: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Project power to mel bands and convert absolute power to decibels."""

    values = np.asarray(power, dtype=np.float64)
    expected_bins = spec.n_fft // 2 + 1
    if values.ndim != 2 or values.shape[1] != expected_bins:
        raise ValueError("Power spectrogram shape differs from feature policy")
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("Power spectrogram must be finite and non-negative")
    filters, _ = mel_filterbank(spec)
    mel_power = values @ filters.T
    with np.errstate(divide="raise", invalid="raise"):
        log_mel = 10.0 * np.log10(np.maximum(mel_power, spec.minimum_power))
    if not np.all(np.isfinite(log_mel)):
        raise ValueError("Log-mel result contains non-finite values")
    return log_mel


def orthonormal_dct2_basis(input_count: int, output_count: int) -> np.ndarray:
    """Create an explicit orthonormal DCT-II basis including coefficient zero."""

    if input_count <= 0 or not 0 < output_count <= input_count:
        raise ValueError("DCT dimensions are invalid")
    positions = np.arange(input_count, dtype=np.float64) + 0.5
    coefficients = np.arange(output_count, dtype=np.float64)[:, None]
    basis = np.cos(np.pi * coefficients * positions / input_count)
    basis[0] *= math.sqrt(1.0 / input_count)
    if output_count > 1:
        basis[1:] *= math.sqrt(2.0 / input_count)
    return basis


def mfcc_from_log_mel(log_mel_db: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Calculate 13 orthonormal type-II cepstral coefficients per frame."""

    values = np.asarray(log_mel_db, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != spec.mel_band_count:
        raise ValueError("Log-mel shape differs from MFCC policy")
    basis = orthonormal_dct2_basis(
        spec.mel_band_count, spec.mfcc_coefficient_count
    )
    result = values @ basis.T
    if not np.all(np.isfinite(result)):
        raise ValueError("MFCC result contains non-finite values")
    return result


def calculate_frame_features(
    raw_frames: np.ndarray,
    power: np.ndarray,
    frequencies: np.ndarray,
    spec: FeatureSpec,
) -> Mapping[str, np.ndarray]:
    """Calculate transparent time and spectral measures for each STFT frame."""

    frames = np.asarray(raw_frames, dtype=np.float64)
    spectra = np.asarray(power, dtype=np.float64)
    if frames.ndim != 2 or spectra.ndim != 2:
        raise ValueError("Frame feature inputs must be two-dimensional")
    if frames.shape[0] != spectra.shape[0]:
        raise ValueError("Time and frequency frame counts differ")

    rms = np.sqrt(np.mean(frames * frames, axis=1))
    sign_changes = np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1])
    zcr = np.mean(sign_changes, axis=1)
    total_power = np.sum(spectra, axis=1)
    active = total_power > spec.spectral_epsilon
    safe_total = np.where(active, total_power, 1.0)
    centroid = np.sum(spectra * frequencies[None, :], axis=1) / safe_total
    centroid = np.where(active, centroid, 0.0)
    bandwidth = np.sqrt(
        np.sum(
            spectra * (frequencies[None, :] - centroid[:, None]) ** 2,
            axis=1,
        )
        / safe_total
    )
    bandwidth = np.where(active, bandwidth, 0.0)

    cumulative = np.cumsum(spectra, axis=1)
    targets = spec.spectral_rolloff_fraction * total_power
    rolloff_indices = np.zeros(frames.shape[0], dtype=np.int64)
    for frame_index in range(frames.shape[0]):
        if active[frame_index]:
            rolloff_indices[frame_index] = int(
                np.searchsorted(
                    cumulative[frame_index], targets[frame_index], side="left"
                )
            )
    rolloff = frequencies[np.minimum(rolloff_indices, frequencies.size - 1)]
    rolloff = np.where(active, rolloff, 0.0)

    arithmetic_mean = np.mean(spectra, axis=1)
    geometric_mean = np.exp(
        np.mean(np.log(np.maximum(spectra, spec.spectral_epsilon)), axis=1)
    )
    flatness = np.zeros_like(arithmetic_mean)
    np.divide(
        geometric_mean,
        arithmetic_mean,
        out=flatness,
        where=arithmetic_mean > spec.spectral_epsilon,
    )
    result = {
        "rms": rms,
        "zero_crossing_rate": zcr,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_rolloff_85_hz": rolloff,
        "spectral_flatness": flatness,
    }
    if tuple(result) != spec.frame_features:
        raise AssertionError("Frame feature ordering differs from configuration")
    if any(not np.all(np.isfinite(values)) for values in result.values()):
        raise ValueError("Frame feature result contains non-finite values")
    return result


def summarize_features(
    log_mel_db: np.ndarray,
    mfcc: np.ndarray,
    frame_features: Mapping[str, np.ndarray],
    spec: FeatureSpec,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Create a fixed 166-value per-window feature vector."""

    names: list[str] = []
    values: list[float] = []
    for statistic in ("mean", "std"):
        statistic_values = (
            np.mean(log_mel_db, axis=0)
            if statistic == "mean"
            else np.std(log_mel_db, axis=0, ddof=0)
        )
        for band, value in enumerate(statistic_values):
            names.append(f"logmel_{statistic}_band_{band:02d}_db")
            values.append(float(value))
    for statistic in ("mean", "std"):
        statistic_values = (
            np.mean(mfcc, axis=0)
            if statistic == "mean"
            else np.std(mfcc, axis=0, ddof=0)
        )
        for coefficient, value in enumerate(statistic_values):
            names.append(f"mfcc_{statistic}_coefficient_{coefficient:02d}")
            values.append(float(value))
    for statistic in ("mean", "std"):
        for feature_name in spec.frame_features:
            feature_values = frame_features[feature_name]
            value = (
                np.mean(feature_values)
                if statistic == "mean"
                else np.std(feature_values, ddof=0)
            )
            names.append(f"{feature_name}_{statistic}")
            values.append(float(value))
    vector = np.asarray(values, dtype=np.float64)
    if len(names) != 166 or vector.shape != (166,):
        raise AssertionError("Feature vector does not contain the reviewed 166 values")
    if len(set(names)) != len(names):
        raise AssertionError("Feature names are not unique")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Summary feature vector contains non-finite values")
    return tuple(names), vector


def extract_window_features(samples: np.ndarray, spec: FeatureSpec) -> FeatureResult:
    """Run the complete deterministic Day 9 representation for one window."""

    raw_frames = frame_samples(
        samples, spec.window_length_samples, spec.hop_length_samples
    )
    power, frequencies = power_spectrogram(samples, spec)
    if raw_frames.shape[0] != power.shape[0]:
        raise AssertionError("Raw and spectral frame counts differ")
    log_mel = log_mel_spectrogram(power, spec)
    mfcc = mfcc_from_log_mel(log_mel, spec)
    frame_feature_values = calculate_frame_features(
        raw_frames, power, frequencies, spec
    )
    names, vector = summarize_features(
        log_mel, mfcc, frame_feature_values, spec
    )
    return FeatureResult(
        power_spectrogram=power,
        log_mel_db=log_mel,
        mfcc=mfcc,
        frame_features=frame_feature_values,
        feature_names=names,
        feature_vector=vector,
    )


def restore_window_manifest_types(
    rows: Iterable[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    """Restore integer fields lost at the CSV serialization boundary."""

    integer_fields = (
        "window_index",
        "start_sample",
        "end_sample",
        "actual_sample_count",
        "padding_sample_count",
        "sample_rate_hz",
        "window_samples",
        "hop_samples",
    )
    restored: list[dict[str, object]] = []
    for row_number, source in enumerate(rows, start=1):
        row = dict(source)
        for field in integer_fields:
            value = row.get(field)
            if isinstance(value, bool):
                raise ValueError(
                    f"Window row {row_number} has invalid integer {field}"
                )
            try:
                parsed = int(str(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Window row {row_number} has invalid integer {field}"
                ) from exc
            if str(parsed) != str(value):
                raise ValueError(
                    f"Window row {row_number} has non-canonical integer {field}"
                )
            row[field] = parsed
        restored.append(row)
    return tuple(restored)


def _load_window_sources(
    spec: FeatureSpec,
) -> tuple[
    tuple[dict[str, str], ...],
    Mapping[str, object],
    Mapping[str, RecordingIdentity],
    Mapping[str, Mapping[str, str]],
    object,
]:
    if np.__version__ != spec.numpy_version:
        raise ValueError(
            f"NumPy runtime differs from lock: {np.__version__} != {spec.numpy_version}"
        )
    metadata = json.loads(
        spec.window_manifest_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.get("evidence_type") != "waveform_preprocessing_smoke_metadata":
        raise ValueError("Day 9 source is not waveform smoke evidence")
    expected_window_path = _portable_path(
        spec.window_manifest_csv_path, spec.repository_root
    )
    if metadata["window_manifest"]["csv_path"] != expected_window_path:
        raise ValueError("Window manifest path differs from Day 8 metadata")
    if metadata["window_manifest"]["csv_sha256"] != hashlib.sha256(
        spec.window_manifest_csv_path.read_bytes()
    ).hexdigest():
        raise ValueError("Window manifest differs from its Day 8 hash")
    if metadata["scope_guard"]["final_test_accessed"] is not False:
        raise ValueError("Day 8 source reports final-test access")
    if metadata["selection"]["split_role"] != "model_train_source_normal":
        raise ValueError("Day 8 source selection is not source-normal training")

    with spec.window_manifest_csv_path.open(
        encoding="utf-8", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != WINDOW_MANIFEST_COLUMNS:
            raise ValueError("Window manifest columns differ from Day 8 schema")
        window_rows = restore_window_manifest_types(reader)
    if len(window_rows) != int(metadata["window_manifest"]["row_count"]):
        raise ValueError("Window row count differs from Day 8 metadata")

    waveform_spec = load_waveform_spec(
        spec.waveform_config_path, spec.repository_root
    )
    if sha256_text_lf(spec.waveform_config_path) != metadata["builder"][
        "config_sha256"
    ]:
        raise ValueError("Waveform config differs from Day 8 evidence")
    leakage_spec = load_leakage_spec(
        spec.leakage_config_path, spec.repository_root
    )
    recording_rows, _, _ = load_and_validate_recordings(leakage_spec)
    recordings = recording_index(recording_rows)
    validate_derivative_records(
        leakage_spec,
        recordings,
        window_rows,
        operation="development_cache_write",
        protocol_family=STRICT_DG,
    )

    audit_metadata_path = waveform_spec.audit_metadata_path
    audit_metadata = json.loads(audit_metadata_path.read_text(encoding="utf-8"))
    if audit_metadata.get("evidence_type") != "decoded_audio_audit_metadata":
        raise ValueError("Waveform audit metadata has an invalid evidence type")
    if audit_metadata["audit"]["csv_sha256"] != sha256_text_lf(
        waveform_spec.audit_csv_path
    ):
        raise ValueError("Audio audit CSV differs from Day 8 provenance")
    with waveform_spec.audit_csv_path.open(
        encoding="utf-8", newline=""
    ) as stream:
        audit_reader = csv.DictReader(stream)
        if tuple(audit_reader.fieldnames or ()) != AUDIT_COLUMNS:
            raise ValueError("Audio audit columns differ from their schema")
        audit_rows = tuple(audit_reader)
    audit_by_id = {row["file_id"]: row for row in audit_rows}
    if len(audit_by_id) != len(audit_rows):
        raise ValueError("Audio audit contains duplicate IDs")
    return window_rows, metadata, recordings, audit_by_id, waveform_spec


def _feature_artifact_id(feature_config_id: str, parent_window_id: str) -> str:
    payload = f"{feature_config_id}\0{parent_window_id}".encode("utf-8")
    return f"argus-feature-{hashlib.sha256(payload).hexdigest()}"


def validate_feature_lineage(
    feature_rows: Iterable[Mapping[str, object]],
    window_rows: Iterable[Mapping[str, object]],
) -> Mapping[str, int]:
    """Prove one feature vector derives from exactly one guarded window."""

    windows = tuple(window_rows)
    window_by_id = {str(row["artifact_id"]): row for row in windows}
    if len(window_by_id) != len(windows):
        raise ValueError("Window manifest contains duplicate artifact IDs")
    features = tuple(feature_rows)
    if not features:
        raise ValueError("Feature manifest cannot be empty")
    feature_ids: set[str] = set()
    parent_window_ids: list[str] = []
    inherited_fields = (
        "parent_file_id",
        "parent_file_sha256",
        "parent_recording_lineage",
        "inherited_split_role",
        "inherited_access_class",
        "section",
        "domain",
        "condition_label",
        "window_index",
        "start_sample",
        "end_sample",
        "sample_rate_hz",
    )
    for row in features:
        feature_id = str(row.get("artifact_id", ""))
        parent_window_id = str(row.get("parent_window_id", ""))
        if not feature_id or feature_id in feature_ids:
            raise ValueError("Feature artifact IDs must be non-empty and unique")
        feature_ids.add(feature_id)
        if parent_window_id not in window_by_id:
            raise ValueError(f"Feature has unknown parent window: {parent_window_id}")
        parent = window_by_id[parent_window_id]
        for field in inherited_fields:
            if str(row.get(field, "")) != str(parent[field]):
                raise ValueError(
                    f"Feature {feature_id} does not inherit {field} from its window"
                )
        parent_window_ids.append(parent_window_id)
    if len(parent_window_ids) != len(set(parent_window_ids)):
        raise ValueError("More than one feature vector claims the same parent window")
    return {
        "feature_row_count": len(features),
        "unique_feature_id_count": len(feature_ids),
        "unique_parent_window_count": len(set(parent_window_ids)),
        "available_window_count": len(windows),
    }


def _format_feature(value: float, decimal_places: int) -> str:
    if not math.isfinite(value):
        raise ValueError("Cannot serialize non-finite feature value")
    return f"{value:.{decimal_places}f}"


def serialize_feature_csv(
    rows: Iterable[Mapping[str, object]], feature_names: tuple[str, ...]
) -> str:
    """Serialize one portable feature row per guarded parent window."""

    stream = StringIO(newline="")
    columns = LINEAGE_COLUMNS + feature_names
    writer = csv.DictWriter(
        stream, fieldnames=columns, lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _summary(values: np.ndarray) -> Mapping[str, float]:
    return {
        "minimum": round(float(np.min(values)), 9),
        "maximum": round(float(np.max(values)), 9),
        "mean": round(float(np.mean(values)), 9),
        "standard_deviation": round(float(np.std(values, ddof=0)), 9),
    }


def build_feature_smoke(
    spec: FeatureSpec, config_path: Path
) -> tuple[str, Mapping[str, object]]:
    """Extract 166-value features for all 30 approved Day 8 windows."""

    (
        window_rows,
        window_metadata,
        recordings,
        audit_by_id,
        waveform_spec,
    ) = _load_window_sources(spec)
    leakage_spec = load_leakage_spec(
        spec.leakage_config_path, spec.repository_root
    )
    windows_by_parent: dict[str, list[Mapping[str, str]]] = {}
    for window_row in window_rows:
        windows_by_parent.setdefault(window_row["parent_file_id"], []).append(
            window_row
        )

    feature_rows: list[dict[str, object]] = []
    feature_names: tuple[str, ...] | None = None
    log_mel_shape_counts: Counter[str] = Counter()
    mfcc_shape_counts: Counter[str] = Counter()
    vector_values: list[np.ndarray] = []
    for parent_file_id in sorted(windows_by_parent):
        if parent_file_id not in recordings or parent_file_id not in audit_by_id:
            raise ValueError(f"Feature parent is missing source evidence: {parent_file_id}")
        recording = recordings[parent_file_id]
        waveform = decode_verified_waveform(
            waveform_spec, recording, audit_by_id[parent_file_id]
        )
        for window_row in sorted(
            windows_by_parent[parent_file_id], key=lambda row: int(row["window_index"])
        ):
            bounds = WindowBounds(
                window_index=int(window_row["window_index"]),
                start_sample=int(window_row["start_sample"]),
                end_sample=int(window_row["end_sample"]),
                actual_sample_count=int(window_row["actual_sample_count"]),
                padding_sample_count=int(window_row["padding_sample_count"]),
            )
            samples = np.asarray(
                extract_window_samples(waveform, bounds), dtype=np.float64
            )
            result = extract_window_features(samples, spec)
            if feature_names is None:
                feature_names = result.feature_names
            elif feature_names != result.feature_names:
                raise AssertionError("Feature name order changed between windows")
            log_mel_shape_counts[
                f"{result.log_mel_db.shape[0]}x{result.log_mel_db.shape[1]}"
            ] += 1
            mfcc_shape_counts[
                f"{result.mfcc.shape[0]}x{result.mfcc.shape[1]}"
            ] += 1
            vector_values.append(result.feature_vector)
            row: dict[str, object] = {
                "artifact_id": _feature_artifact_id(
                    spec.feature_config_id, window_row["artifact_id"]
                ),
                "artifact_kind": "feature_vector",
                "feature_config_id": spec.feature_config_id,
                "parent_window_id": window_row["artifact_id"],
                "parent_file_id": window_row["parent_file_id"],
                "parent_file_sha256": window_row["parent_file_sha256"],
                "parent_recording_lineage": window_row[
                    "parent_recording_lineage"
                ],
                "inherited_split_role": window_row["inherited_split_role"],
                "inherited_access_class": window_row[
                    "inherited_access_class"
                ],
                "section": window_row["section"],
                "domain": window_row["domain"],
                "condition_label": window_row["condition_label"],
                "window_index": window_row["window_index"],
                "start_sample": window_row["start_sample"],
                "end_sample": window_row["end_sample"],
                "sample_rate_hz": window_row["sample_rate_hz"],
                "stft_frame_count": result.log_mel_db.shape[0],
                "mel_band_count": result.log_mel_db.shape[1],
                "mfcc_coefficient_count": result.mfcc.shape[1],
            }
            row.update(
                {
                    name: _format_feature(value, spec.serialization_decimal_places)
                    for name, value in zip(
                        result.feature_names, result.feature_vector, strict=True
                    )
                }
            )
            feature_rows.append(row)

    if feature_names is None:
        raise ValueError("No feature vectors were produced")
    lineage = validate_feature_lineage(feature_rows, window_rows)
    derivative_guard = validate_derivative_records(
        leakage_spec,
        recordings,
        feature_rows,
        operation="development_cache_write",
        protocol_family=STRICT_DG,
    )
    csv_text = serialize_feature_csv(feature_rows, feature_names)
    csv_hash = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    matrix = np.vstack(vector_values)
    if matrix.shape != (len(feature_rows), 166) or not np.all(np.isfinite(matrix)):
        raise ValueError("Feature matrix has an invalid shape or non-finite values")
    module_path = Path(__file__).resolve()
    metadata = {
        "schema_version": 1,
        "evidence_type": "audio_feature_smoke_metadata",
        "feature_config_id": spec.feature_config_id,
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": _portable_path(config_path, spec.repository_root),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/extract_features.py",
            "python_constraint": ">=3.12,<3.13",
            "runtime_dependencies": [f"numpy=={np.__version__}"],
            "deterministic_runtime_timestamp_omitted": True,
        },
        "source": {
            "waveform_config_path": _portable_path(
                spec.waveform_config_path, spec.repository_root
            ),
            "waveform_config_sha256": sha256_text_lf(spec.waveform_config_path),
            "window_manifest_csv_path": _portable_path(
                spec.window_manifest_csv_path, spec.repository_root
            ),
            "window_manifest_csv_sha256": window_metadata["window_manifest"][
                "csv_sha256"
            ],
            "window_manifest_metadata_path": _portable_path(
                spec.window_manifest_metadata_path, spec.repository_root
            ),
            "window_manifest_metadata_sha256": sha256_text_lf(
                spec.window_manifest_metadata_path
            ),
            "leakage_config_path": _portable_path(
                spec.leakage_config_path, spec.repository_root
            ),
            "leakage_config_sha256": sha256_text_lf(spec.leakage_config_path),
            "selected_file_ids_sha256": window_metadata["selection"][
                "selected_file_ids_sha256"
            ],
        },
        "representation": {
            "calculation_dtype": "float64",
            "serialized_decimal_places": spec.serialization_decimal_places,
            "stft": {
                "sample_rate_hz": spec.sample_rate_hz,
                "n_fft": spec.n_fft,
                "window_length_samples": spec.window_length_samples,
                "hop_length_samples": spec.hop_length_samples,
                "window": "periodic_hann",
                "center": False,
                "pad": False,
                "power": 2.0,
                "normalization": "divide_by_window_energy",
            },
            "mel": {
                "band_count": spec.mel_band_count,
                "minimum_frequency_hz": spec.minimum_frequency_hz,
                "maximum_frequency_hz": spec.maximum_frequency_hz,
                "scale": "htk",
                "filter_shape": "triangular_peak_one",
                "area_normalization": "none",
            },
            "log": {
                "conversion": "10_log10_power",
                "minimum_power": spec.minimum_power,
                "reference_power": 1.0,
                "top_db": None,
            },
            "mfcc": {
                "coefficient_count": spec.mfcc_coefficient_count,
                "dct_type": 2,
                "normalization": "ortho",
                "includes_coefficient_zero": True,
            },
            "summary_statistics": ["mean", "std_ddof_0"],
            "frame_features": list(spec.frame_features),
        },
        "feature_schema": {
            "lineage_columns": list(LINEAGE_COLUMNS),
            "numeric_feature_count": len(feature_names),
            "numeric_feature_names": list(feature_names),
        },
        "observed_summary": {
            "feature_row_count": len(feature_rows),
            "unique_parent_window_count": lineage["unique_parent_window_count"],
            "unique_parent_recording_count": len(
                {str(row["parent_file_id"]) for row in feature_rows}
            ),
            "section_counts": dict(
                sorted(Counter(str(row["section"]) for row in feature_rows).items())
            ),
            "log_mel_shape_counts": dict(sorted(log_mel_shape_counts.items())),
            "mfcc_shape_counts": dict(sorted(mfcc_shape_counts.items())),
            "feature_matrix_shape": list(matrix.shape),
            "finite_value_count": int(np.isfinite(matrix).sum()),
            "non_finite_value_count": int((~np.isfinite(matrix)).sum()),
            "feature_value_summary": _summary(matrix),
        },
        "lineage_validation": lineage,
        "day7_derivative_guard": derivative_guard,
        "feature_csv": {
            "path": _portable_path(spec.output_csv_path, spec.repository_root),
            "sha256": csv_hash,
            "row_count": len(feature_rows),
            "column_count": len(LINEAGE_COLUMNS) + len(feature_names),
            "encoding": "utf-8",
            "line_ending": "LF",
            "ordering": "parent file ID, then Day 8 window index",
        },
        "known_limitations": [
            "feature smoke evidence covers only the 30 approved Day 8 source-training windows",
            "two-second window duration remains a versioned candidate",
            "no dataset-level normalization is fitted or implied",
            "log-mel matrices are not cached or committed",
            "visual sanity inspection is deferred to Day 10",
        ],
        "scope_guard": {
            "real_window_features_extracted": True,
            "real_feature_rows_checked_by_day7_guard": len(feature_rows),
            "log_mel_matrices_cached": False,
            "dataset_normalization_fitted": False,
            "augmentation_performed": False,
            "threshold_fitted": False,
            "anomaly_scores_calculated": False,
            "model_trained": False,
            "plots_created": False,
            "final_test_accessed": False,
        },
    }
    return csv_text, metadata


def write_feature_smoke(
    spec: FeatureSpec, config_path: Path
) -> Mapping[str, object]:
    """Atomically publish deterministic Day 9 features and metadata."""

    csv_text, metadata = build_feature_smoke(spec, config_path)
    _atomic_write_text(spec.output_csv_path, csv_text)
    _atomic_write_text(
        spec.output_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata
