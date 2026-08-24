"""Transparent, normal-only statistical sanity baselines for Day 15."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)


FIT_ROLE = "model_train_source_normal"
SCORE_ROLES = ("model_selection_source", "threshold_calibration_source")
PERMITTED_ROLES = frozenset((FIT_ROLE, *SCORE_ROLES))
PROHIBITED_ROLES = frozenset(
    {
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)
SECTIONS = ("00", "01", "02")
ENERGY_METHOD = "energy_abs_robust_z"
DIAGONAL_METHOD = "transparent_stats_diagonal_rms_z"
SCORE_COLUMNS = (
    "method_id",
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "split_role",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_access_class",
    "window_count",
    "score",
)
METRIC_COLUMNS = (
    "method_id",
    "primary_sanity_baseline",
    "split_role",
    "section",
    "domain",
    "normal_count",
    "anomaly_count",
    "roc_auc",
    "raw_pauc_at_0_1",
    "standardized_pauc_at_0_1",
    "threshold",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "accuracy_non_headline",
    "interpretation_warning",
)


@dataclass(frozen=True)
class StatisticalSanitySpec:
    """Prospectively frozen Day 15 method contract."""

    repository_root: Path
    model_config_id: str
    energy_feature: str
    energy_floor: float
    diagonal_features: tuple[str, ...]
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float


@dataclass(frozen=True)
class StatisticalSanityExperiment:
    """Input identities, role boundary, and outputs for Day 15."""

    repository_root: Path
    experiment_id: str
    model_config_path: Path
    feature_cache_path: Path
    feature_cache_sha256: str
    feature_cache_metadata_path: Path
    feature_cache_metadata_sha256: str
    frozen_ocsvm_metrics_path: Path
    frozen_ocsvm_metrics_sha256: str
    expected_rows: int
    expected_columns: int
    expected_recordings: int
    windows_per_recording: int
    feature_names_sha256: str
    score_csv_path: Path
    metric_csv_path: Path
    comparison_csv_path: Path
    report_path: Path


@dataclass(frozen=True)
class DevelopmentFeatureCache:
    """Minimal non-pickle view of the frozen Day 12 development cache."""

    features: np.ndarray
    feature_names: tuple[str, ...]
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
class EnergyReference:
    """One section's training-only robust energy reference."""

    section: str
    median_db: float
    scale_db: float
    mad_db: float
    scale_fallback: str


@dataclass(frozen=True)
class DiagonalReference:
    """One section's training-only diagonal statistical reference."""

    section: str
    mean: np.ndarray
    scale: np.ndarray
    zero_scale_feature_count: int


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    """Record whether the run uses committed builders and only known dirty state."""

    commit_process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    commit = commit_process.stdout.strip()
    if len(commit) != 40:
        raise ValueError("Git did not return a full Day 15 commit identity")
    builder_paths = (
        "src/argus/models/statistical_sanity.py",
        "scripts/run_statistical_sanity.py",
        "configs/models/statistical_sanity_v1.toml",
        "configs/experiments/day15_statistical_sanity_v1.toml",
    )
    committed_bytes: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed_bytes[path] = process.stdout
    contained = len(committed_bytes) == len(builder_paths)
    builders_match = contained and all(
        hashlib.sha256((repository_root / path).read_bytes()).digest()
        == hashlib.sha256(committed_bytes[path]).digest()
        for path in builder_paths
    )
    status_process = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    dirty_paths = sorted(
        line[3:].split(" -> ")[-1]
        for line in status_process.stdout.splitlines()
        if len(line) >= 4
    )
    preserved_unrelated_paths = [
        path for path in dirty_paths if path == "LICENSE"
    ]
    unexpected_dirty_paths = [
        path for path in dirty_paths if path != "LICENSE"
    ]
    accepted = contained and builders_match and not unexpected_dirty_paths
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day15_builders": contained,
        "day15_builders_match_git_commit": builders_match,
        "accepted_committed_builder_rerun": accepted,
        "workspace_clean_except_preserved_user_license": (
            dirty_paths == preserved_unrelated_paths
        ),
        "preserved_unrelated_dirty_paths": preserved_unrelated_paths,
        "unexpected_dirty_paths_at_run": unexpected_dirty_paths,
        "module_path": builder_paths[0],
        "module_sha256": _sha256_file(repository_root / builder_paths[0]),
        "script_path": builder_paths[1],
        "script_sha256": _sha256_file(repository_root / builder_paths[1]),
    }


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


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def load_model_spec(config_path: Path, repository_root: Path) -> StatisticalSanitySpec:
    """Load the pre-declared methods and reject post-hoc method drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported statistical-sanity model schema")
    if payload.get("model_config_id") != "argus-statistical-sanity-v1":
        raise ValueError("Unreviewed statistical-sanity model identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 15 must remain strict source-only DG")
    expected_runtime = {
        "numpy_version": "2.3.5",
        "calculation_dtype": "float64",
        "deterministic_algorithm": True,
        "random_seed_not_applicable": True,
    }
    if payload.get("runtime") != expected_runtime:
        raise ValueError("Unreviewed statistical-sanity runtime")
    representation = payload["representation"]
    expected_representation = {
        "feature_count": 166,
        "window_duration_seconds": 2.0,
        "recording_score_aggregation": "arithmetic_mean_of_window_scores",
        "per_section_reference": True,
        "fit_role": FIT_ROLE,
        "fit_condition": "normal",
        "fit_domain": "source",
    }
    if representation != expected_representation:
        raise ValueError("Unreviewed statistical-sanity representation")
    energy = payload["energy_deviation"]
    expected_energy = {
        "method_id": ENERGY_METHOD,
        "primary_sanity_baseline": True,
        "feature_name": "rms_mean",
        "transform": "20_log10_max_floor",
        "rms_floor": 1e-12,
        "location": "training_median",
        "scale": "1.4826_times_training_mad",
        "zero_scale_fallback": "training_population_std_then_one",
        "window_score": "absolute_robust_z",
    }
    if energy != expected_energy:
        raise ValueError("Unreviewed energy-deviation definition")
    diagonal = payload["transparent_diagonal"]
    expected_features = (
        "rms_mean",
        "zero_crossing_rate_mean",
        "spectral_centroid_hz_mean",
        "spectral_bandwidth_hz_mean",
        "spectral_rolloff_85_hz_mean",
        "spectral_flatness_mean",
    )
    expected_diagonal = {
        "method_id": DIAGONAL_METHOD,
        "primary_sanity_baseline": False,
        "feature_names": list(expected_features),
        "location": "training_mean",
        "scale": "training_population_std",
        "zero_scale_fallback": "one",
        "window_score": "root_mean_square_standardized_deviation",
    }
    if diagonal != expected_diagonal:
        raise ValueError("Unreviewed transparent-diagonal definition")
    expected_threshold = {
        "method": "conservative_empirical_normal_fpr",
        "fit_role": "threshold_calibration_source",
        "fit_condition": "normal",
        "fit_domain": "source",
        "maximum_normal_false_positive_rate": 0.1,
        "comparison": "score_greater_than_or_equal",
    }
    if payload["threshold"] != expected_threshold:
        raise ValueError("Unsafe Day 15 threshold definition")
    expected_evaluation = {
        "ranking_roles": list(SCORE_ROLES),
        "maximum_false_positive_rate": 0.1,
        "report_overall_and_section": True,
        "score_direction": "higher_is_more_anomalous",
    }
    if payload["evaluation"] != expected_evaluation:
        raise ValueError("Unreviewed Day 15 evaluation definition")
    expected_scope = {
        "fit_reference_statistics": True,
        "calculate_development_scores": True,
        "compare_frozen_ocsvm": True,
        "select_between_sanity_methods": False,
        "tune_feature_set": False,
        "perform_augmentation": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_test": False,
    }
    if payload["scope"] != expected_scope:
        raise ValueError("Day 15 model scope violation")
    return StatisticalSanitySpec(
        repository_root=repository_root,
        model_config_id=str(payload["model_config_id"]),
        energy_feature=str(energy["feature_name"]),
        energy_floor=float(energy["rms_floor"]),
        diagonal_features=expected_features,
        maximum_false_positive_rate=float(
            payload["evaluation"]["maximum_false_positive_rate"]
        ),
        maximum_normal_false_positive_rate=float(
            payload["threshold"]["maximum_normal_false_positive_rate"]
        ),
    )


def load_experiment_spec(
    config_path: Path, repository_root: Path
) -> StatisticalSanityExperiment:
    """Load and fail closed on Day 15 roles, sources, and scope."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 15 experiment schema")
    if payload.get("experiment_id") != "day15-statistical-sanity-v1":
        raise ValueError("Unreviewed Day 15 experiment identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 15 experiment must remain strict source-only DG")
    expected_roles = {
        "reference_fit": [FIT_ROLE],
        "ranking_diagnostics": ["model_selection_source"],
        "threshold_fit_and_diagnostics": ["threshold_calibration_source"],
        "prohibited": [
            "normal_validation_source",
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ],
    }
    if payload["roles"] != expected_roles:
        raise ValueError("Day 15 experiment role assignment changed")
    expected_scope = {
        "reuse_frozen_development_features": True,
        "fit_training_normal_statistics": True,
        "fit_normal_calibration_threshold": True,
        "calculate_development_metrics": True,
        "select_method": False,
        "access_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_test": False,
    }
    if payload["scope"] != expected_scope:
        raise ValueError("Day 15 experiment scope violation")
    expected = payload["expected_cache"]
    if expected.get("sections") != list(SECTIONS):
        raise ValueError("Day 15 expected sections changed")
    source = payload["source"]
    output = payload["output"]
    return StatisticalSanityExperiment(
        repository_root=repository_root,
        experiment_id=str(payload["experiment_id"]),
        model_config_path=_repository_path(
            repository_root, source["model_config_path"], "source.model_config_path"
        ),
        feature_cache_path=_repository_path(
            repository_root, source["feature_cache_path"], "source.feature_cache_path"
        ),
        feature_cache_sha256=str(source["feature_cache_sha256"]),
        feature_cache_metadata_path=_repository_path(
            repository_root,
            source["feature_cache_metadata_path"],
            "source.feature_cache_metadata_path",
        ),
        feature_cache_metadata_sha256=str(source["feature_cache_metadata_sha256"]),
        frozen_ocsvm_metrics_path=_repository_path(
            repository_root,
            source["frozen_ocsvm_metrics_path"],
            "source.frozen_ocsvm_metrics_path",
        ),
        frozen_ocsvm_metrics_sha256=str(source["frozen_ocsvm_metrics_sha256"]),
        expected_rows=int(expected["matrix_rows"]),
        expected_columns=int(expected["matrix_columns"]),
        expected_recordings=int(expected["recording_count"]),
        windows_per_recording=int(expected["windows_per_recording"]),
        feature_names_sha256=str(expected["feature_names_sha256"]),
        score_csv_path=_repository_path(
            repository_root, output["score_csv_path"], "output.score_csv_path"
        ),
        metric_csv_path=_repository_path(
            repository_root, output["metric_csv_path"], "output.metric_csv_path"
        ),
        comparison_csv_path=_repository_path(
            repository_root,
            output["comparison_csv_path"],
            "output.comparison_csv_path",
        ),
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def load_and_validate_cache(
    experiment: StatisticalSanityExperiment,
) -> DevelopmentFeatureCache:
    """Hash-check the frozen cache and reject any protected or malformed row."""

    if _sha256_file(experiment.feature_cache_path) != experiment.feature_cache_sha256:
        raise ValueError("Day 12 feature cache hash differs from Day 15 configuration")
    if (
        _sha256_file(experiment.feature_cache_metadata_path)
        != experiment.feature_cache_metadata_sha256
    ):
        raise ValueError("Day 12 feature-cache metadata hash differs")
    metadata = json.loads(
        experiment.feature_cache_metadata_path.read_text(encoding="utf-8")
    )
    if metadata.get("evidence_type") != "development_handcrafted_feature_cache_metadata":
        raise ValueError("Feature-cache metadata has the wrong evidence type")
    if metadata.get("cache", {}).get("sha256") != experiment.feature_cache_sha256:
        raise ValueError("Feature-cache metadata and configured cache disagree")
    if any(
        metadata.get("scope_guard", {}).get(field) is not False
        for field in (
            "final_test_audio_accessed",
            "final_test_features_calculated",
            "final_test_scores_calculated",
            "normal_validation_accessed",
            "target_adaptation_accessed",
        )
    ):
        raise ValueError("Feature cache metadata records prohibited access")
    expected_members = {
        "features",
        "feature_names",
        "artifact_ids",
        "file_ids",
        "file_sha256s",
        "lineages",
        "roles",
        "access_classes",
        "sections",
        "domains",
        "conditions",
        "labels",
        "window_indices",
    }
    with np.load(experiment.feature_cache_path, allow_pickle=False) as payload:
        if set(payload.files) != expected_members:
            raise ValueError("Feature cache members differ from the frozen schema")
        cache = DevelopmentFeatureCache(
            features=np.asarray(payload["features"], dtype=np.float64),
            feature_names=tuple(str(value) for value in payload["feature_names"]),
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
    if cache.features.shape != (experiment.expected_rows, experiment.expected_columns):
        raise ValueError("Feature cache matrix shape differs from the Day 15 contract")
    row_count = cache.features.shape[0]
    columns = (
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
    if any(column.shape != (row_count,) for column in columns):
        raise ValueError("Feature cache columns have unequal lengths")
    if not np.all(np.isfinite(cache.features)):
        raise ValueError("Feature cache contains a non-finite value")
    names_hash = hashlib.sha256("\n".join(cache.feature_names).encode("utf-8")).hexdigest()
    if names_hash != experiment.feature_names_sha256:
        raise ValueError("Feature names differ from the frozen Day 9 representation")
    roles = set(str(value) for value in cache.roles)
    if roles != PERMITTED_ROLES or roles & PROHIBITED_ROLES:
        raise ValueError("Feature cache contains missing or protected roles")
    if set(str(value) for value in cache.sections) != set(SECTIONS):
        raise ValueError("Feature cache section set changed")
    if set(str(value) for value in cache.domains) != {"source"}:
        raise ValueError("Strict Day 15 cache must remain source-only")
    if np.any((cache.conditions == "normal") != (cache.labels == 0)):
        raise ValueError("Feature cache label and condition disagree")
    train = cache.roles == FIT_ROLE
    if not np.all(cache.conditions[train] == "normal") or not np.all(cache.labels[train] == 0):
        raise ValueError("Anomalous row entered the Day 15 reference fit")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, file_id in enumerate(cache.file_ids):
        groups[str(file_id)].append(index)
    if len(groups) != experiment.expected_recordings:
        raise ValueError("Feature cache recording count changed")
    for file_id, indices in groups.items():
        if len(indices) != experiment.windows_per_recording:
            raise ValueError(f"Recording {file_id} has an unexpected window count")
        identity_columns = (
            cache.file_sha256s,
            cache.lineages,
            cache.roles,
            cache.access_classes,
            cache.sections,
            cache.domains,
            cache.conditions,
            cache.labels,
        )
        if any(len({str(column[index]) for index in indices}) != 1 for column in identity_columns):
            raise ValueError(f"Recording {file_id} windows cross an identity boundary")
        if sorted(int(cache.window_indices[index]) for index in indices) != list(
            range(experiment.windows_per_recording)
        ):
            raise ValueError(f"Recording {file_id} window indices changed")
    return cache


def fit_energy_reference(values: np.ndarray, section: str) -> EnergyReference:
    """Fit median/MAD energy reference from already transformed training dB."""

    energy_db = np.asarray(values, dtype=np.float64)
    if energy_db.ndim != 1 or energy_db.size < 2 or not np.all(np.isfinite(energy_db)):
        raise ValueError("Energy reference requires finite one-dimensional training data")
    median = float(np.median(energy_db))
    mad = float(np.median(np.abs(energy_db - median)))
    scale = 1.4826 * mad
    fallback = "none"
    if scale == 0.0:
        scale = float(np.std(energy_db, ddof=0))
        fallback = "training_population_std"
    if scale == 0.0:
        scale = 1.0
        fallback = "one"
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Energy reference scale must be finite and positive")
    return EnergyReference(section, median, scale, mad, fallback)


def fit_diagonal_reference(values: np.ndarray, section: str) -> DiagonalReference:
    """Fit independent training mean/std references for six transparent features."""

    features = np.asarray(values, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] == 0:
        raise ValueError("Diagonal reference requires a non-empty feature matrix")
    if not np.all(np.isfinite(features)):
        raise ValueError("Diagonal reference contains non-finite data")
    mean = np.mean(features, axis=0)
    raw_scale = np.std(features, axis=0, ddof=0)
    zero_count = int(np.sum(raw_scale == 0.0))
    scale = np.where(raw_scale == 0.0, 1.0, raw_scale)
    return DiagonalReference(section, mean, scale, zero_count)


def energy_window_scores(values: np.ndarray, reference: EnergyReference) -> np.ndarray:
    energy_db = np.asarray(values, dtype=np.float64)
    scores = np.abs(energy_db - reference.median_db) / reference.scale_db
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Energy score calculation produced invalid values")
    return scores


def diagonal_window_scores(
    values: np.ndarray, reference: DiagonalReference
) -> np.ndarray:
    features = np.asarray(values, dtype=np.float64)
    if features.ndim != 2 or features.shape[1:] != reference.mean.shape:
        raise ValueError("Diagonal score dimensions differ from the reference")
    standardized = (features - reference.mean) / reference.scale
    scores = np.sqrt(np.mean(standardized**2, axis=1))
    if not np.all(np.isfinite(scores)):
        raise ValueError("Diagonal score calculation produced invalid values")
    return scores


def _aggregate_scores(
    cache: DevelopmentFeatureCache,
    mask: np.ndarray,
    window_scores: np.ndarray,
    method_id: str,
) -> tuple[Mapping[str, object], ...]:
    indices = np.flatnonzero(mask)
    if indices.size == 0 or window_scores.shape != (indices.size,):
        raise ValueError("Window score rows do not align to their cache selection")
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for index, score in zip(indices, window_scores, strict=True):
        grouped[str(cache.file_ids[index])].append((int(index), float(score)))
    rows: list[Mapping[str, object]] = []
    for file_id, values in sorted(grouped.items()):
        parent_indices = [item[0] for item in values]
        first = parent_indices[0]
        rows.append(
            {
                "method_id": method_id,
                "record_id": file_id,
                "section": str(cache.sections[first]),
                "domain": str(cache.domains[first]),
                "condition_label": str(cache.conditions[first]),
                "label": int(cache.labels[first]),
                "split_role": str(cache.roles[first]),
                "parent_file_sha256": str(cache.file_sha256s[first]),
                "parent_recording_lineage": str(cache.lineages[first]),
                "inherited_access_class": str(cache.access_classes[first]),
                "window_count": len(values),
                "score": float(np.mean([item[1] for item in values], dtype=np.float64)),
            }
        )
    return tuple(rows)


def fit_and_score_methods(
    cache: DevelopmentFeatureCache, model: StatisticalSanitySpec
) -> tuple[
    tuple[Mapping[str, object], ...],
    Mapping[str, Mapping[str, object]],
]:
    """Fit only training-normal references and score the two development roles."""

    name_to_index = {name: index for index, name in enumerate(cache.feature_names)}
    required = {model.energy_feature, *model.diagonal_features}
    if not required.issubset(name_to_index):
        raise ValueError("A pre-declared Day 15 feature is absent from the cache")
    energy_index = name_to_index[model.energy_feature]
    diagonal_indices = [name_to_index[name] for name in model.diagonal_features]
    score_rows: list[Mapping[str, object]] = []
    parameters: dict[str, Mapping[str, object]] = {}
    energy_parameters: dict[str, object] = {}
    diagonal_parameters: dict[str, object] = {}
    for section in SECTIONS:
        train = (cache.roles == FIT_ROLE) & (cache.sections == section)
        if not np.any(train):
            raise ValueError(f"No Day 15 training windows for section {section}")
        rms = cache.features[train, energy_index]
        if np.any(rms < 0.0):
            raise ValueError("RMS feature cannot be negative")
        energy_db = 20.0 * np.log10(np.maximum(rms, model.energy_floor))
        energy_reference = fit_energy_reference(energy_db, section)
        diagonal_reference = fit_diagonal_reference(
            cache.features[train][:, diagonal_indices], section
        )
        energy_parameters[section] = {
            "training_window_count": int(np.sum(train)),
            "median_db": energy_reference.median_db,
            "mad_db": energy_reference.mad_db,
            "scale_db": energy_reference.scale_db,
            "scale_fallback": energy_reference.scale_fallback,
        }
        diagonal_parameters[section] = {
            "training_window_count": int(np.sum(train)),
            "feature_names": list(model.diagonal_features),
            "mean": [float(value) for value in diagonal_reference.mean],
            "scale": [float(value) for value in diagonal_reference.scale],
            "zero_scale_feature_count": diagonal_reference.zero_scale_feature_count,
        }
        for role in SCORE_ROLES:
            selection = (cache.roles == role) & (cache.sections == section)
            score_rows.extend(
                _aggregate_scores(
                    cache,
                    selection,
                    energy_window_scores(
                        20.0
                        * np.log10(
                            np.maximum(
                                cache.features[selection, energy_index],
                                model.energy_floor,
                            )
                        ),
                        energy_reference,
                    ),
                    ENERGY_METHOD,
                )
            )
            score_rows.extend(
                _aggregate_scores(
                    cache,
                    selection,
                    diagonal_window_scores(
                        cache.features[selection][:, diagonal_indices],
                        diagonal_reference,
                    ),
                    DIAGONAL_METHOD,
                )
            )
    parameters[ENERGY_METHOD] = energy_parameters
    parameters[DIAGONAL_METHOD] = diagonal_parameters
    ordered = tuple(
        sorted(
            score_rows,
            key=lambda row: (
                str(row["method_id"]),
                str(row["split_role"]),
                str(row["section"]),
                str(row["record_id"]),
            ),
        )
    )
    return ordered, parameters


def _threshold_fit(
    rows: Sequence[Mapping[str, object]], maximum_normal_fpr: float
) -> Mapping[str, object]:
    calibration = [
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
        for row in rows
        if row["split_role"] == "threshold_calibration_source"
        and row["condition_label"] == "normal"
    ]
    return fit_conservative_normal_threshold(calibration, maximum_normal_fpr)


def evaluate_scores(
    score_rows: Sequence[Mapping[str, object]], model: StatisticalSanitySpec
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, Mapping[str, object]]]:
    """Fit one calibration-normal threshold per method and report fixed metrics."""

    metric_rows: list[Mapping[str, object]] = []
    threshold_fits: dict[str, Mapping[str, object]] = {}
    for method_id in (ENERGY_METHOD, DIAGONAL_METHOD):
        method_rows = [row for row in score_rows if row["method_id"] == method_id]
        threshold_fit = _threshold_fit(
            method_rows, model.maximum_normal_false_positive_rate
        )
        threshold_fits[method_id] = threshold_fit
        threshold = float(threshold_fit["threshold"])
        for role in SCORE_ROLES:
            role_rows = [row for row in method_rows if row["split_role"] == role]
            warning = (
                "ranking diagnostic; not an unbiased estimate"
                if role == "model_selection_source"
                else "threshold-fit diagnostic; not final performance"
            )
            for section in ("overall", *SECTIONS):
                group = (
                    role_rows
                    if section == "overall"
                    else [row for row in role_rows if row["section"] == section]
                )
                labels = [int(row["label"]) for row in group]
                scores = [float(row["score"]) for row in group]
                pauc = partial_roc_auc_binary(
                    labels, scores, model.maximum_false_positive_rate
                )
                fixed = threshold_metrics_binary(labels, scores, threshold)
                confusion = fixed["confusion_matrix"]
                metric_rows.append(
                    {
                        "method_id": method_id,
                        "primary_sanity_baseline": method_id == ENERGY_METHOD,
                        "split_role": role,
                        "section": section,
                        "domain": "source",
                        "normal_count": int(sum(label == 0 for label in labels)),
                        "anomaly_count": int(sum(label == 1 for label in labels)),
                        "roc_auc": roc_auc_binary(labels, scores),
                        "raw_pauc_at_0_1": float(pauc["raw_area"]),
                        "standardized_pauc_at_0_1": float(
                            pauc["standardized_area"]
                        ),
                        "threshold": threshold,
                        "true_negative": confusion["true_negative"],
                        "false_positive": confusion["false_positive"],
                        "false_negative": confusion["false_negative"],
                        "true_positive": confusion["true_positive"],
                        "precision": fixed["precision"],
                        "recall": fixed["recall"],
                        "f1": fixed["f1"],
                        "false_positive_rate": fixed["false_positive_rate"],
                        "accuracy_non_headline": fixed["accuracy_non_headline"],
                        "interpretation_warning": warning,
                    }
                )
    return tuple(metric_rows), threshold_fits


def _load_ocsvm_overall(
    experiment: StatisticalSanityExperiment,
) -> Mapping[str, Mapping[str, object]]:
    if (
        _sha256_file(experiment.frozen_ocsvm_metrics_path)
        != experiment.frozen_ocsvm_metrics_sha256
    ):
        raise ValueError("Frozen OCSVM metric table hash differs")
    with experiment.frozen_ocsvm_metrics_path.open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    selected = {
        str(row["split_role"]): row
        for row in rows
        if row.get("section") == "overall"
    }
    if set(selected) != set(SCORE_ROLES):
        raise ValueError("Frozen OCSVM table lacks required overall development rows")
    return selected


def build_comparison_rows(
    metric_rows: Sequence[Mapping[str, object]],
    experiment: StatisticalSanityExperiment,
) -> tuple[Mapping[str, object], ...]:
    """Place fixed Day 15 methods beside unchanged Day 13 OCSVM evidence."""

    ocsvm = _load_ocsvm_overall(experiment)
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        reference = ocsvm[role]
        reference_auc = float(reference["roc_auc"])
        reference_pauc = float(reference["standardized_pauc_at_0_1"])
        rows.append(
            {
                "split_role": role,
                "method_id": "handcrafted_rbf_ocsvm_frozen_day13",
                "method_status": "frozen_reference",
                "roc_auc": reference_auc,
                "standardized_pauc_at_0_1": reference_pauc,
                "false_positive_rate": float(reference["false_positive_rate"]),
                "recall": float(reference["recall"]),
                "f1": float(reference["f1"]),
                "roc_auc_delta_vs_ocsvm": 0.0,
                "standardized_pauc_delta_vs_ocsvm": 0.0,
                "interpretation": "development evidence only; no significance claim",
            }
        )
        sanity = [
            row
            for row in metric_rows
            if row["split_role"] == role and row["section"] == "overall"
        ]
        for row in sanity:
            rows.append(
                {
                    "split_role": role,
                    "method_id": row["method_id"],
                    "method_status": (
                        "primary_predeclared_sanity"
                        if row["method_id"] == ENERGY_METHOD
                        else "secondary_predeclared_diagnostic"
                    ),
                    "roc_auc": row["roc_auc"],
                    "standardized_pauc_at_0_1": row[
                        "standardized_pauc_at_0_1"
                    ],
                    "false_positive_rate": row["false_positive_rate"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "roc_auc_delta_vs_ocsvm": float(row["roc_auc"])
                    - reference_auc,
                    "standardized_pauc_delta_vs_ocsvm": float(
                        row["standardized_pauc_at_0_1"]
                    )
                    - reference_pauc,
                    "interpretation": "development evidence only; no significance claim",
                }
            )
    return tuple(rows)


def run_statistical_sanity(
    experiment_config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Execute the deterministic Day 15 development-only baseline gate."""

    experiment = load_experiment_spec(experiment_config_path, repository_root)
    model = load_model_spec(experiment.model_config_path, repository_root)
    if np.__version__ != "2.3.5":
        raise ValueError(f"Day 15 requires NumPy 2.3.5, observed {np.__version__}")
    cache = load_and_validate_cache(experiment)
    score_rows, parameters = fit_and_score_methods(cache, model)
    metric_rows, threshold_fits = evaluate_scores(score_rows, model)
    comparison_rows = build_comparison_rows(metric_rows, experiment)
    score_text = _csv_text(score_rows, SCORE_COLUMNS)
    metric_text = _csv_text(metric_rows, METRIC_COLUMNS)
    comparison_columns = (
        "split_role",
        "method_id",
        "method_status",
        "roc_auc",
        "standardized_pauc_at_0_1",
        "false_positive_rate",
        "recall",
        "f1",
        "roc_auc_delta_vs_ocsvm",
        "standardized_pauc_delta_vs_ocsvm",
        "interpretation",
    )
    comparison_text = _csv_text(comparison_rows, comparison_columns)
    _atomic_write_text(experiment.score_csv_path, score_text)
    _atomic_write_text(experiment.metric_csv_path, metric_text)
    _atomic_write_text(experiment.comparison_csv_path, comparison_text)
    role_recording_counts = Counter(
        str(row["split_role"])
        for row in score_rows
        if row["method_id"] == ENERGY_METHOD
    )
    report = {
        "schema_version": 1,
        "evidence_type": "development_statistical_sanity_baseline",
        "experiment_id": experiment.experiment_id,
        "run_status": "complete",
        "builder": _git_builder_state(repository_root),
        "question": (
            "Do transparent training-normal energy/statistical scores provide a "
            "meaningful development reference for the frozen OCSVM?"
        ),
        "inputs": {
            "experiment_config_path": _portable_path(
                experiment_config_path, repository_root
            ),
            "experiment_config_sha256": _sha256_file(experiment_config_path),
            "model_config_path": _portable_path(
                experiment.model_config_path, repository_root
            ),
            "model_config_sha256": _sha256_file(experiment.model_config_path),
            "feature_cache_path": _portable_path(
                experiment.feature_cache_path, repository_root
            ),
            "feature_cache_sha256": experiment.feature_cache_sha256,
            "feature_cache_metadata_sha256": experiment.feature_cache_metadata_sha256,
            "frozen_ocsvm_metrics_path": _portable_path(
                experiment.frozen_ocsvm_metrics_path, repository_root
            ),
            "frozen_ocsvm_metrics_sha256": experiment.frozen_ocsvm_metrics_sha256,
        },
        "cache_validation": {
            "feature_matrix_shape": list(cache.features.shape),
            "recording_count": experiment.expected_recordings,
            "windows_per_recording": experiment.windows_per_recording,
            "role_recording_counts": dict(sorted(role_recording_counts.items())),
            "roles_present": sorted(set(str(value) for value in cache.roles)),
            "domains_present": sorted(set(str(value) for value in cache.domains)),
            "final_or_target_recording_count": 0,
        },
        "method_policy": {
            "primary_sanity_baseline": ENERGY_METHOD,
            "secondary_diagnostic": DIAGONAL_METHOD,
            "methods_predeclared_before_result_inspection": True,
            "selection_between_methods_performed": False,
            "feature_set_tuned_after_results": False,
            "recording_aggregation": "arithmetic_mean_of_five_window_scores",
        },
        "training_only_parameters": parameters,
        "threshold_fits": threshold_fits,
        "development_results": {
            method_id: {
                role: next(
                    row
                    for row in metric_rows
                    if row["method_id"] == method_id
                    and row["split_role"] == role
                    and row["section"] == "overall"
                )
                for role in SCORE_ROLES
            }
            for method_id in (ENERGY_METHOD, DIAGONAL_METHOD)
        },
        "artifacts": {
            "score_csv_path": _portable_path(experiment.score_csv_path, repository_root),
            "score_csv_sha256": hashlib.sha256(score_text.encode("utf-8")).hexdigest(),
            "metric_csv_path": _portable_path(experiment.metric_csv_path, repository_root),
            "metric_csv_sha256": hashlib.sha256(metric_text.encode("utf-8")).hexdigest(),
            "comparison_csv_path": _portable_path(
                experiment.comparison_csv_path, repository_root
            ),
            "comparison_csv_sha256": hashlib.sha256(
                comparison_text.encode("utf-8")
            ).hexdigest(),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "calculation_dtype": "float64",
            "seed": "not_applicable_deterministic_statistics",
        },
        "scope_guard": {
            "raw_audio_accessed": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "final_performance_claimed": False,
            "statistical_significance_claimed": False,
        },
        "interpretation": (
            "All metrics are reused-role development diagnostics. They can rank "
            "transparent references against the frozen OCSVM but cannot establish "
            "final performance, domain generalisation, or statistical superiority."
        ),
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(experiment.report_path, report_text)
    return report
