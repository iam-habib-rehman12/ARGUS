"""Governed deterministic full 2D log-mel cache construction."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np

from argus.audio.waveform import (
    _load_audit,
    calculate_window_bounds,
    load_waveform_spec,
)
from argus.data.leakage import (
    STRICT_DG,
    authorize_operation,
    load_and_validate_recordings,
    load_leakage_spec,
    membership_sha256,
    recording_index,
    validate_derivative_records,
)
from argus.features.logmel import (
    FeatureSpec,
    extract_window_features,
    frame_samples,
    load_feature_spec,
    mel_filterbank,
    periodic_hann,
)
from argus.models.ocsvm import (
    DEVELOPMENT_ROLES,
    PROHIBITED_ROLES,
    FeatureCache,
    _decode_numpy_pcm16,
    load_feature_cache,
)


EXPECTED_NUMPY_VERSION = "2.3.5"
EXPECTED_SECTIONS = ("00", "01", "02")
BUILDER_PATHS = (
    "src/argus/features/logmel_cache.py",
    "scripts/build_logmel_cache.py",
    "configs/preprocessing/day21_logmel_cache_v1.toml",
    "docs/logmel_cache_protocol.md",
)
LINEAGE_COLUMNS = (
    "row_index",
    "artifact_id",
    "parent_day12_artifact_id",
    "parent_file_id",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_split_role",
    "inherited_access_class",
    "section",
    "domain",
    "condition_label",
    "label",
    "window_index",
    "start_sample",
    "end_sample",
    "time_frame_count",
    "mel_band_count",
    "storage_dtype",
)
SOURCE_FIELDS = (
    "feature_config",
    "waveform_config",
    "leakage_config",
    "split_csv",
    "split_metadata",
    "audio_audit_csv",
    "audio_audit_metadata",
    "day12_cache",
    "day12_cache_metadata",
)


@dataclass(frozen=True)
class LogMelCacheSpec:
    """Frozen Day 21 cache, source, parity, and scope contract."""

    repository_root: Path
    config_path: Path
    cache_id: str
    builder_id: str
    protocol_family: str
    source_paths: Mapping[str, Path]
    source_hashes: Mapping[str, str]
    roles: tuple[str, ...]
    prohibited_roles: frozenset[str]
    sections: tuple[str, ...]
    expected_recording_count: int
    expected_window_count: int
    expected_windows_per_recording: int
    expected_role_recording_counts: tuple[int, ...]
    expected_section_window_count: int
    time_frame_count: int
    mel_band_count: int
    cache_shape: tuple[int, int, int]
    expected_npy_file_bytes: int
    summary_feature_count: int
    summary_tolerance: float
    reference_windows_per_stratum: int
    expected_reference_window_count: int
    reference_tolerance: float
    storage_tolerance: float
    cache_path: Path
    lineage_csv_path: Path
    metadata_path: Path
    report_path: Path


@dataclass(frozen=True)
class LogMelKernel:
    """Precomputed constants for the frozen Day 9 log-mel transform."""

    analysis_window: np.ndarray
    analysis_window_energy: float
    mel_filters: np.ndarray


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative")
    return repository_root / candidate


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the repository: {path}") from exc


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _require_hash(value: object, field: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return text


def load_logmel_cache_spec(config_path: Path, repository_root: Path) -> LogMelCacheSpec:
    """Load Day 21 configuration and reject methodological drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    expected_identity = {
        "schema_version": 1,
        "cache_id": "day21-logmel-cache-v1",
        "builder_id": "argus-development-logmel-cache-builder-v1",
        "protocol_family": STRICT_DG,
    }
    for field, expected in expected_identity.items():
        if payload.get(field) != expected:
            raise ValueError(f"Unreviewed Day 21 identity: {field}")

    runtime = payload["runtime"]
    expected_runtime = {
        "numpy_version": EXPECTED_NUMPY_VERSION,
        "calculation_dtype": "float64",
        "storage_dtype": "little_endian_float32",
        "npy_format_version": "1.0",
    }
    if runtime != expected_runtime:
        raise ValueError("Day 21 runtime or storage policy changed")

    source = payload["source"]
    source_paths: dict[str, Path] = {}
    source_hashes: dict[str, str] = {}
    for field in SOURCE_FIELDS:
        source_paths[field] = _repository_path(
            repository_root, source[f"{field}_path"], f"source.{field}_path"
        )
        source_hashes[field] = _require_hash(
            source[f"{field}_sha256"], f"source.{field}_sha256"
        )

    selection = payload["selection"]
    roles = tuple(str(value) for value in selection["roles"])
    if roles != DEVELOPMENT_ROLES:
        raise ValueError("Day 21 roles differ from the accepted development roles")
    prohibited = frozenset(str(value) for value in selection["prohibited_roles"])
    if prohibited != PROHIBITED_ROLES:
        raise ValueError("Day 21 prohibited roles changed")
    sections = tuple(str(value) for value in selection["sections"])
    if sections != EXPECTED_SECTIONS:
        raise ValueError("Day 21 sections changed")
    expected_selection = {
        "expected_recording_count": 2_940,
        "expected_window_count": 14_700,
        "expected_windows_per_recording": 5,
        "expected_role_recording_counts": [2_700, 120, 120],
        "expected_section_window_count": 4_900,
    }
    for field, expected in expected_selection.items():
        if selection.get(field) != expected:
            raise ValueError(f"Day 21 selection count changed: {field}")

    representation = payload["representation"]
    expected_representation = {
        "orientation": "time_frames_by_mel_bands",
        "time_frame_count": 198,
        "mel_band_count": 64,
        "cache_shape": [14_700, 198, 64],
        "expected_npy_file_bytes": 745_113_728,
        "normalization": "none",
    }
    if representation != expected_representation:
        raise ValueError("Day 21 representation policy changed")

    parity = payload["parity"]
    expected_parity = {
        "summary_feature_count": 128,
        "all_window_summary_max_abs_error": 1e-9,
        "reference_windows_per_available_stratum": 2,
        "expected_reference_window_count": 30,
        "reference_logmel_max_abs_error": 1e-12,
        "float32_roundtrip_max_abs_error": 1e-5,
    }
    if parity != expected_parity:
        raise ValueError("Day 21 parity policy changed")

    scope = payload["scope"]
    required_true = {
        "load_source_development_audio",
        "extract_log_mel",
        "write_local_cache",
    }
    if any(scope.get(field) is not True for field in required_true):
        raise ValueError("Day 21 required cache operation is disabled")
    prohibited_scope = {
        field
        for field, value in scope.items()
        if field not in required_true and bool(value)
    }
    if prohibited_scope:
        raise ValueError(f"Day 21 scope violation: {sorted(prohibited_scope)}")
    expected_scope_fields = required_true | {
        "fit_normalization",
        "perform_augmentation",
        "train_model",
        "fit_threshold",
        "calculate_anomaly_scores",
        "select_architecture",
        "select_hyperparameters",
        "access_normal_validation",
        "access_target_adaptation",
        "access_final_source_test",
        "access_final_target_test",
    }
    if set(scope) != expected_scope_fields:
        raise ValueError("Day 21 scope fields changed")

    output = payload["output"]
    return LogMelCacheSpec(
        repository_root=repository_root,
        config_path=config_path,
        cache_id=str(payload["cache_id"]),
        builder_id=str(payload["builder_id"]),
        protocol_family=str(payload["protocol_family"]),
        source_paths=source_paths,
        source_hashes=source_hashes,
        roles=roles,
        prohibited_roles=prohibited,
        sections=sections,
        expected_recording_count=int(selection["expected_recording_count"]),
        expected_window_count=int(selection["expected_window_count"]),
        expected_windows_per_recording=int(selection["expected_windows_per_recording"]),
        expected_role_recording_counts=tuple(
            int(value) for value in selection["expected_role_recording_counts"]
        ),
        expected_section_window_count=int(selection["expected_section_window_count"]),
        time_frame_count=int(representation["time_frame_count"]),
        mel_band_count=int(representation["mel_band_count"]),
        cache_shape=tuple(int(value) for value in representation["cache_shape"]),
        expected_npy_file_bytes=int(representation["expected_npy_file_bytes"]),
        summary_feature_count=int(parity["summary_feature_count"]),
        summary_tolerance=float(parity["all_window_summary_max_abs_error"]),
        reference_windows_per_stratum=int(
            parity["reference_windows_per_available_stratum"]
        ),
        expected_reference_window_count=int(parity["expected_reference_window_count"]),
        reference_tolerance=float(parity["reference_logmel_max_abs_error"]),
        storage_tolerance=float(parity["float32_roundtrip_max_abs_error"]),
        cache_path=_repository_path(
            repository_root, output["cache_path"], "output.cache_path"
        ),
        lineage_csv_path=_repository_path(
            repository_root, output["lineage_csv_path"], "output.lineage_csv_path"
        ),
        metadata_path=_repository_path(
            repository_root, output["metadata_path"], "output.metadata_path"
        ),
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def validate_frozen_sources(spec: LogMelCacheSpec) -> Mapping[str, str]:
    """Hash-check every frozen source before audio access."""

    observed: dict[str, str] = {}
    for field in SOURCE_FIELDS:
        path = spec.source_paths[field]
        if not path.is_file():
            raise ValueError(f"Day 21 source is missing: {field}")
        observed[field] = _sha256_file(path)
        if observed[field] != spec.source_hashes[field]:
            raise ValueError(f"Day 21 source hash changed: {field}")
    metadata = json.loads(
        spec.source_paths["day12_cache_metadata"].read_text(encoding="utf-8")
    )
    if metadata.get("evidence_type") != "development_handcrafted_feature_cache_metadata":
        raise ValueError("Day 12 cache metadata evidence type changed")
    if metadata["cache"]["sha256"] != spec.source_hashes["day12_cache"]:
        raise ValueError("Day 12 metadata and cache hash differ")
    if metadata["cache"]["feature_matrix_shape"] != [14_700, 166]:
        raise ValueError("Day 12 feature cache shape changed")
    if metadata["scope_guard"].get("normal_validation_accessed"):
        raise ValueError("Day 12 metadata reports normal-validation access")
    if metadata["scope_guard"].get("target_adaptation_accessed"):
        raise ValueError("Day 12 metadata reports target access")
    if metadata["scope_guard"].get("final_test_audio_accessed"):
        raise ValueError("Day 12 metadata reports final-test access")
    return observed


def make_logmel_kernel(feature_spec: FeatureSpec) -> LogMelKernel:
    """Precompute immutable Day 9 log-mel constants."""

    window = periodic_hann(feature_spec.window_length_samples)
    filters, _ = mel_filterbank(feature_spec)
    return LogMelKernel(
        analysis_window=window,
        analysis_window_energy=float(np.sum(window * window)),
        mel_filters=filters,
    )


def extract_logmel_matrix(
    samples: np.ndarray, feature_spec: FeatureSpec, kernel: LogMelKernel
) -> np.ndarray:
    """Calculate one float64 matrix using the frozen Day 9 conventions."""

    frames = frame_samples(
        samples, feature_spec.window_length_samples, feature_spec.hop_length_samples
    )
    transformed = np.fft.rfft(
        frames * kernel.analysis_window, n=feature_spec.n_fft, axis=1
    )
    power = (np.abs(transformed) ** 2) / kernel.analysis_window_energy
    mel_power = power @ kernel.mel_filters.T
    matrix = 10.0 * np.log10(np.maximum(mel_power, feature_spec.minimum_power))
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (198, 64) or not np.all(np.isfinite(matrix)):
        raise ValueError("Day 21 log-mel matrix is invalid")
    return matrix


def select_reference_indices(
    roles: Sequence[object],
    sections: Sequence[object],
    conditions: Sequence[object],
    window_indices: Sequence[int],
    per_stratum: int,
) -> tuple[int, ...]:
    """Select first-window rows from two recordings per available stratum."""

    arrays = tuple(np.asarray(values) for values in (roles, sections, conditions))
    windows = np.asarray(window_indices, dtype=np.int64)
    length = windows.size
    if per_stratum <= 0 or any(values.shape != (length,) for values in arrays):
        raise ValueError("Reference-selection columns are invalid")
    groups: dict[tuple[str, str, str], list[int]] = {}
    for index in range(length):
        if windows[index] != 0:
            continue
        key = tuple(str(values[index]) for values in arrays)
        groups.setdefault(key, []).append(index)
    selected: list[int] = []
    for key in sorted(groups):
        candidates = groups[key]
        if len(candidates) < per_stratum:
            raise ValueError(f"Insufficient Day 21 reference rows in {key}")
        selected.extend(candidates[:per_stratum])
    return tuple(selected)


def _validate_cache_lineage(
    spec: LogMelCacheSpec, cache: FeatureCache
) -> tuple[Mapping[str, object], Mapping[str, object], Mapping[str, object]]:
    row_count = cache.features.shape[0]
    if row_count != spec.expected_window_count:
        raise ValueError("Day 21 window count differs from the frozen contract")
    role_recordings = {
        role: len(set(str(cache.file_ids[index]) for index in np.flatnonzero(cache.roles == role)))
        for role in spec.roles
    }
    expected_roles = dict(zip(spec.roles, spec.expected_role_recording_counts, strict=True))
    if role_recordings != expected_roles:
        raise ValueError("Day 21 role recording counts changed")
    if set(str(value) for value in cache.roles) != set(spec.roles):
        raise ValueError("Day 21 cache roles changed")
    if any(str(value) != "source" for value in cache.domains):
        raise ValueError("Non-source row entered the Day 21 cache")
    training = cache.roles == "model_train_source_normal"
    if any(str(value) != "normal" for value in cache.conditions[training]):
        raise ValueError("Anomaly entered the Day 21 training role")
    file_counts = Counter(str(value) for value in cache.file_ids)
    if len(file_counts) != spec.expected_recording_count or set(file_counts.values()) != {
        spec.expected_windows_per_recording
    }:
        raise ValueError("Day 21 windows-per-recording contract changed")
    section_counts = Counter(str(value) for value in cache.sections)
    if section_counts != Counter(
        {section: spec.expected_section_window_count for section in spec.sections}
    ):
        raise ValueError("Day 21 section window counts changed")
    grouped_indices: dict[str, list[int]] = {}
    for file_id, window_index in zip(cache.file_ids, cache.window_indices, strict=True):
        grouped_indices.setdefault(str(file_id), []).append(int(window_index))
    if any(indices != list(range(spec.expected_windows_per_recording)) for indices in grouped_indices.values()):
        raise ValueError("Day 21 parent windows are not contiguous and ordered")

    leakage_spec = load_leakage_spec(
        spec.source_paths["leakage_config"], spec.repository_root
    )
    rows, _, _ = load_and_validate_recordings(leakage_spec)
    recordings = recording_index(rows)
    unique_ids = tuple(dict.fromkeys(str(value) for value in cache.file_ids))
    for index in range(row_count):
        file_id = str(cache.file_ids[index])
        if file_id not in recordings:
            raise ValueError("Day 21 cache contains an unknown parent")
        parent = recordings[file_id]
        observed = (
            str(cache.file_sha256s[index]),
            str(cache.lineages[index]),
            str(cache.roles[index]),
            str(cache.access_classes[index]),
            str(cache.sections[index]),
            str(cache.domains[index]),
            str(cache.conditions[index]),
        )
        expected = (
            parent.file_sha256,
            parent.parent_recording_lineage,
            parent.split_role,
            parent.access_class,
            parent.section,
            parent.domain,
            parent.condition_label,
        )
        if observed != expected:
            raise ValueError("Day 21 cache row differs from the frozen split")
    authorization = authorize_operation(
        leakage_spec,
        recordings,
        operation="development_cache_write",
        protocol_family=spec.protocol_family,
        input_file_ids=unique_ids,
    )
    summary = {
        "recording_count": len(unique_ids),
        "window_count": row_count,
        "recording_ids_sha256": membership_sha256(unique_ids),
        "role_recording_counts": role_recordings,
        "role_window_counts": dict(sorted(Counter(str(value) for value in cache.roles).items())),
        "section_window_counts": dict(sorted(section_counts.items())),
        "condition_window_counts": dict(
            sorted(Counter(str(value) for value in cache.conditions).items())
        ),
        "windows_per_recording_counts": dict(sorted(Counter(file_counts.values()).items())),
    }
    return summary, authorization, recordings


def _artifact_id(cache_id: str, file_id: str, window_index: int) -> str:
    payload = f"{cache_id}\0{file_id}\0{window_index}".encode("utf-8")
    return f"argus-logmel-{hashlib.sha256(payload).hexdigest()}"


def _csv_text(rows: Sequence[Mapping[str, object]]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=LINEAGE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    committed: dict[str, bytes] = {}
    for path in BUILDER_PATHS:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(BUILDER_PATHS)
    matched = contained and all(
        (repository_root / path).read_bytes() == committed[path] for path in BUILDER_PATHS
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty = sorted(line[3:].split(" -> ")[-1] for line in status if len(line) >= 4)
    preserved = [path for path in dirty if path == "LICENSE"]
    unexpected = [path for path in dirty if path != "LICENSE"]
    return {
        "git_commit_at_run": commit,
        "builder_paths": list(BUILDER_PATHS),
        "builder_sha256": {
            path: _sha256_file(repository_root / path) for path in BUILDER_PATHS
        },
        "git_commit_contains_all_day21_builders": contained,
        "day21_builders_match_git_commit": matched,
        "accepted_committed_builder_rerun": contained and matched and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
    }


def inspect_local_cache(spec: LogMelCacheSpec, expected_hash: str) -> Mapping[str, object]:
    """Verify the materialized cache without loading it all into RAM."""

    if not spec.cache_path.is_file():
        raise ValueError("Day 21 cache file is missing")
    if spec.cache_path.stat().st_size != spec.expected_npy_file_bytes:
        raise ValueError("Day 21 cache byte size changed")
    if _sha256_file(spec.cache_path) != expected_hash:
        raise ValueError("Day 21 cache hash changed")
    array = np.load(spec.cache_path, mmap_mode="r", allow_pickle=False)
    if array.shape != spec.cache_shape or array.dtype != np.dtype("<f4"):
        raise ValueError("Day 21 cache shape or dtype changed")
    non_finite = 0
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, array.shape[0], 256):
        block = np.asarray(array[start : start + 256])
        non_finite += int(block.size - np.count_nonzero(np.isfinite(block)))
        minimum = min(minimum, float(np.min(block)))
        maximum = max(maximum, float(np.max(block)))
    if non_finite:
        raise ValueError("Day 21 cache contains non-finite values")
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "npy_format_version": "1.0",
        "byte_count": spec.cache_path.stat().st_size,
        "sha256": expected_hash,
        "non_finite_value_count": non_finite,
        "minimum_db": minimum,
        "maximum_db": maximum,
        "memory_mappable": True,
    }


def build_logmel_cache(
    config_path: Path,
    repository_root: Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Mapping[str, object]:
    """Build, validate, and retain the complete governed Day 21 cache."""

    if np.__version__ != EXPECTED_NUMPY_VERSION:
        raise RuntimeError(f"Day 21 NumPy drift: {np.__version__}")
    spec = load_logmel_cache_spec(config_path, repository_root)
    observed_sources = validate_frozen_sources(spec)
    feature_spec = load_feature_spec(spec.source_paths["feature_config"], repository_root)
    waveform_spec = load_waveform_spec(
        spec.source_paths["waveform_config"], repository_root
    )
    if waveform_spec.leakage_config_path.resolve() != spec.source_paths[
        "leakage_config"
    ].resolve():
        raise ValueError("Day 21 waveform and leakage configurations differ")
    if waveform_spec.split_csv_path.resolve() != spec.source_paths["split_csv"].resolve():
        raise ValueError("Day 21 waveform and split configurations differ")
    cache = load_feature_cache(spec.source_paths["day12_cache"])
    selection, authorization, recordings = _validate_cache_lineage(spec, cache)
    audit, audit_metadata = _load_audit(waveform_spec)
    if audit_metadata.get("overall_status") != "pass":
        raise ValueError("Day 21 audio audit is not accepted")
    kernel = make_logmel_kernel(feature_spec)
    references = frozenset(
        select_reference_indices(
            cache.roles,
            cache.sections,
            cache.conditions,
            cache.window_indices,
            spec.reference_windows_per_stratum,
        )
    )
    if len(references) != spec.expected_reference_window_count:
        raise ValueError("Day 21 reference-window count changed")

    spec.cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_cache = spec.cache_path.with_name(
        f".{spec.cache_path.name}.{os.getpid()}.{uuid4().hex}.tmp.npy"
    )
    lineage_rows: list[Mapping[str, object]] = []
    derivative_rows: list[Mapping[str, object]] = []
    maximum_summary_error = 0.0
    maximum_reference_error = 0.0
    maximum_storage_error = 0.0
    worst_summary_artifact: str | None = None
    worst_reference_artifact: str | None = None
    worst_storage_artifact: str | None = None
    calculation_minimum = float("inf")
    calculation_maximum = float("-inf")
    matrix = np.lib.format.open_memmap(
        temporary_cache,
        mode="w+",
        dtype=np.dtype("<f4"),
        shape=spec.cache_shape,
        fortran_order=False,
        version=(1, 0),
    )
    try:
        row_index = 0
        unique_ids = tuple(dict.fromkeys(str(value) for value in cache.file_ids))
        for recording_number, file_id in enumerate(unique_ids, start=1):
            recording = recordings[file_id]
            samples = _decode_numpy_pcm16(waveform_spec, recording, audit[file_id])
            bounds = calculate_window_bounds(
                samples.size,
                waveform_spec.window_samples,
                waveform_spec.hop_samples,
                waveform_spec.tail_policy,
            )
            if len(bounds) != spec.expected_windows_per_recording:
                raise ValueError("Day 21 parent window count changed")
            for bound in bounds:
                if str(cache.file_ids[row_index]) != file_id or int(
                    cache.window_indices[row_index]
                ) != bound.window_index:
                    raise ValueError("Day 21 cache ordering differs from Day 12")
                samples_window = samples[bound.start_sample : bound.end_sample]
                logmel = extract_logmel_matrix(samples_window, feature_spec, kernel)
                if logmel.shape != (spec.time_frame_count, spec.mel_band_count):
                    raise ValueError("Day 21 tensor shape changed")
                artifact_id = _artifact_id(spec.cache_id, file_id, bound.window_index)
                summaries = np.concatenate(
                    (
                        np.mean(logmel, axis=0, dtype=np.float64),
                        np.std(logmel, axis=0, ddof=0, dtype=np.float64),
                    )
                )
                summary_error = float(
                    np.max(
                        np.abs(
                            summaries
                            - cache.features[row_index, : spec.summary_feature_count]
                        )
                    )
                )
                if summary_error > maximum_summary_error:
                    maximum_summary_error = summary_error
                    worst_summary_artifact = artifact_id
                if summary_error > spec.summary_tolerance:
                    raise ValueError("Day 21 all-window summary parity failed")
                if row_index in references:
                    reference = extract_window_features(samples_window, feature_spec).log_mel_db
                    reference_error = float(np.max(np.abs(reference - logmel)))
                    if reference_error > maximum_reference_error:
                        maximum_reference_error = reference_error
                        worst_reference_artifact = artifact_id
                    if reference_error > spec.reference_tolerance:
                        raise ValueError("Day 21 complete-reference parity failed")
                stored = np.asarray(logmel, dtype=np.dtype("<f4"))
                storage_error = float(
                    np.max(np.abs(stored.astype(np.float64) - logmel))
                )
                if storage_error > maximum_storage_error:
                    maximum_storage_error = storage_error
                    worst_storage_artifact = artifact_id
                if storage_error > spec.storage_tolerance:
                    raise ValueError("Day 21 float32 storage tolerance failed")
                matrix[row_index] = stored
                calculation_minimum = min(calculation_minimum, float(np.min(logmel)))
                calculation_maximum = max(calculation_maximum, float(np.max(logmel)))
                lineage_row = {
                    "row_index": row_index,
                    "artifact_id": artifact_id,
                    "parent_day12_artifact_id": str(cache.artifact_ids[row_index]),
                    "parent_file_id": file_id,
                    "parent_file_sha256": str(cache.file_sha256s[row_index]),
                    "parent_recording_lineage": str(cache.lineages[row_index]),
                    "inherited_split_role": str(cache.roles[row_index]),
                    "inherited_access_class": str(cache.access_classes[row_index]),
                    "section": str(cache.sections[row_index]),
                    "domain": str(cache.domains[row_index]),
                    "condition_label": str(cache.conditions[row_index]),
                    "label": int(cache.labels[row_index]),
                    "window_index": bound.window_index,
                    "start_sample": bound.start_sample,
                    "end_sample": bound.end_sample,
                    "time_frame_count": spec.time_frame_count,
                    "mel_band_count": spec.mel_band_count,
                    "storage_dtype": "<f4",
                }
                lineage_rows.append(lineage_row)
                derivative_rows.append(
                    {
                        "artifact_id": artifact_id,
                        "artifact_kind": "log_mel_tensor",
                        "parent_file_id": file_id,
                        "parent_file_sha256": str(cache.file_sha256s[row_index]),
                        "parent_recording_lineage": str(cache.lineages[row_index]),
                        "inherited_split_role": str(cache.roles[row_index]),
                        "inherited_access_class": str(cache.access_classes[row_index]),
                    }
                )
                row_index += 1
            if progress is not None and (
                recording_number % 100 == 0 or recording_number == len(unique_ids)
            ):
                progress(
                    f"log-mel cache: {recording_number}/{len(unique_ids)} recordings; "
                    f"{row_index}/{spec.expected_window_count} windows"
                )
        if row_index != spec.expected_window_count:
            raise AssertionError("Day 21 cache row count changed")
        matrix.flush()
    finally:
        del matrix

    try:
        if temporary_cache.stat().st_size != spec.expected_npy_file_bytes:
            raise ValueError("Day 21 temporary cache byte size changed")
        cache_sha256 = _sha256_file(temporary_cache)
        os.replace(temporary_cache, spec.cache_path)
    finally:
        temporary_cache.unlink(missing_ok=True)

    lineage_text = _csv_text(lineage_rows)
    _atomic_write_text(spec.lineage_csv_path, lineage_text)
    lineage_sha256 = hashlib.sha256(lineage_text.encode("utf-8")).hexdigest()
    leakage_spec = load_leakage_spec(
        spec.source_paths["leakage_config"], repository_root
    )
    derivative_summary = validate_derivative_records(
        leakage_spec,
        recordings,
        derivative_rows,
        operation="development_cache_write",
        protocol_family=spec.protocol_family,
    )
    inspected = inspect_local_cache(spec, cache_sha256)
    if abs(inspected["minimum_db"] - calculation_minimum) > spec.storage_tolerance:
        raise ValueError("Day 21 read-back minimum differs from calculation")
    if abs(inspected["maximum_db"] - calculation_maximum) > spec.storage_tolerance:
        raise ValueError("Day 21 read-back maximum differs from calculation")

    builder = _git_builder_state(repository_root)
    report = {
        "schema_version": 1,
        "date": "2026-08-24",
        "cache_id": spec.cache_id,
        "evidence_type": "full_source_development_logmel_cache_validation",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_pending_committed_builder_rerun"
        ),
        "question": (
            "Can all approved source-development windows be represented as a "
            "deterministic, traceable 198x64 log-mel cache before model training?"
        ),
        "configuration": {
            "path": _portable_path(config_path, repository_root),
            "sha256": _sha256_file(config_path),
        },
        "builder": builder,
        "sources": {
            field: {
                "path": _portable_path(spec.source_paths[field], repository_root),
                "sha256": observed_sources[field],
            }
            for field in SOURCE_FIELDS
        },
        "selection": {
            **selection,
            "operation_authorization": authorization,
        },
        "representation": {
            "orientation": "time_frames_by_mel_bands",
            "calculation_dtype": "float64",
            "storage_dtype": "<f4",
            "normalization_fitted": False,
            "augmentation_applied": False,
        },
        "parity": {
            "all_window_summary_comparisons": spec.expected_window_count,
            "summary_feature_count_per_window": spec.summary_feature_count,
            "all_window_summary_max_abs_error": maximum_summary_error,
            "all_window_summary_tolerance": spec.summary_tolerance,
            "worst_summary_artifact_id": worst_summary_artifact,
            "complete_reference_window_count": len(references),
            "complete_reference_max_abs_error": maximum_reference_error,
            "complete_reference_tolerance": spec.reference_tolerance,
            "worst_reference_artifact_id": worst_reference_artifact,
            "float32_roundtrip_max_abs_error": maximum_storage_error,
            "float32_roundtrip_tolerance": spec.storage_tolerance,
            "worst_storage_artifact_id": worst_storage_artifact,
            "all_checks_passed": True,
        },
        "local_cache": {
            "path": _portable_path(spec.cache_path, repository_root),
            **inspected,
        },
        "lineage": {
            "path": _portable_path(spec.lineage_csv_path, repository_root),
            "sha256": lineage_sha256,
            "columns": list(LINEAGE_COLUMNS),
            "row_count": len(lineage_rows),
            "derivative_validation": derivative_summary,
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "scope_guard": {
            "source_development_audio_loaded": True,
            "normalization_fitted": False,
            "augmentation_applied": False,
            "model_trained": False,
            "threshold_fitted": False,
            "anomaly_scores_calculated": False,
            "architecture_selected": False,
            "hyperparameters_selected": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "benchmark_performance_claimed": False,
        },
        "interpretation": (
            "This validates representation identity and storage only; it provides "
            "no CNN, anomaly-detection, domain-generalisation or noise result."
        ),
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(spec.metadata_path, report_text)
    _atomic_write_text(spec.report_path, report_text)
    return report


def verify_existing_logmel_cache(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Reconcile an existing local cache with its retained report."""

    spec = load_logmel_cache_spec(config_path, repository_root)
    validate_frozen_sources(spec)
    if not spec.report_path.is_file() or not spec.metadata_path.is_file():
        raise ValueError("Day 21 report or local metadata is missing")
    report_text = spec.report_path.read_text(encoding="utf-8")
    if spec.metadata_path.read_text(encoding="utf-8") != report_text:
        raise ValueError("Day 21 report and local metadata differ")
    report = json.loads(report_text)
    inspected = inspect_local_cache(spec, report["local_cache"]["sha256"])
    if inspected != {
        field: report["local_cache"][field]
        for field in inspected
    }:
        raise ValueError("Day 21 retained cache inspection differs")
    if _sha256_file(spec.lineage_csv_path) != report["lineage"]["sha256"]:
        raise ValueError("Day 21 lineage hash changed")
    return report
