"""All-feature shrinkage Mahalanobis development baseline for Day 16."""

from __future__ import annotations

from collections import defaultdict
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
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np
import scipy
import sklearn
from sklearn.covariance import LedoitWolf

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.models.statistical_sanity import (
    DevelopmentFeatureCache,
    FIT_ROLE,
    SCORE_ROLES,
    SECTIONS,
    load_and_validate_cache,
)


METHOD_ID = "all_features_ledoit_wolf_mahalanobis_sq"
EXPECTED_VERSIONS = {
    "numpy": "2.3.5",
    "scipy": "1.18.1",
    "scikit_learn": "1.9.0",
}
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
class MahalanobisModelSpec:
    """Prospectively frozen no-search covariance baseline."""

    repository_root: Path
    model_config_id: str
    feature_count: int
    block_size: int
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float


@dataclass(frozen=True)
class MahalanobisExperimentSpec:
    """Day 16 data identities, role boundary, and output paths."""

    repository_root: Path
    experiment_id: str
    model_config_path: Path
    feature_cache_path: Path
    feature_cache_sha256: str
    feature_cache_metadata_path: Path
    feature_cache_metadata_sha256: str
    frozen_ocsvm_metrics_path: Path
    frozen_ocsvm_metrics_sha256: str
    frozen_day15_metrics_path: Path
    frozen_day15_metrics_sha256: str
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
class SectionReference:
    """One section's training-only standardizer and covariance estimator."""

    section: str
    mean: np.ndarray
    scale: np.ndarray
    estimator: LedoitWolf
    zero_variance_feature_count: int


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


def _array_sha256(array: np.ndarray) -> str:
    values = np.asarray(array, dtype="<f8", order="C")
    descriptor = f"{values.shape}|{values.dtype.str}\0".encode("ascii")
    return hashlib.sha256(descriptor + values.tobytes(order="C")).hexdigest()


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/models/mahalanobis.py",
        "scripts/run_mahalanobis_baseline.py",
        "configs/models/shrinkage_mahalanobis_v1.toml",
        "configs/experiments/day16_mahalanobis_development_v1.toml",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
    match = contained and all(
        (repository_root / path).read_bytes() == committed[path]
        for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty_paths = sorted(
        line[3:].split(" -> ")[-1] for line in status if len(line) >= 4
    )
    preserved = [path for path in dirty_paths if path == "LICENSE"]
    unexpected = [path for path in dirty_paths if path != "LICENSE"]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day16_builders": contained,
        "day16_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "module_path": builder_paths[0],
        "module_sha256": _sha256_file(repository_root / builder_paths[0]),
        "script_path": builder_paths[1],
        "script_sha256": _sha256_file(repository_root / builder_paths[1]),
    }


def load_model_spec(config_path: Path, repository_root: Path) -> MahalanobisModelSpec:
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Mahalanobis model schema")
    if payload.get("model_config_id") != "argus-shrinkage-mahalanobis-v1":
        raise ValueError("Unreviewed Mahalanobis model identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 16 must remain strict source-only DG")
    if payload.get("estimator") != "sklearn.covariance.LedoitWolf":
        raise ValueError("Day 16 estimator changed")
    expected_runtime = {
        "numpy_version": "2.3.5",
        "scipy_version": "1.18.1",
        "scikit_learn_version": "1.9.0",
        "calculation_dtype": "float64",
        "deterministic_algorithm": True,
        "random_seed_not_applicable": True,
    }
    if payload["runtime"] != expected_runtime:
        raise ValueError("Unreviewed Day 16 runtime")
    expected_representation = {
        "feature_count": 166,
        "use_all_frozen_features": True,
        "feature_subset_selection": False,
        "window_duration_seconds": 2.0,
        "recording_score_aggregation": "arithmetic_mean_of_window_scores",
        "per_section_reference": True,
    }
    if payload["representation"] != expected_representation:
        raise ValueError("Unreviewed Day 16 representation")
    expected_normalization = {
        "method": "standard_score",
        "fit_role": FIT_ROLE,
        "fit_condition": "normal",
        "fit_domain": "source",
        "per_section": True,
        "population_standard_deviation_ddof": 0,
        "zero_variance_scale": 1.0,
    }
    if payload["normalization"] != expected_normalization:
        raise ValueError("Unsafe Day 16 normalization")
    expected_covariance = {
        "method": "ledoit_wolf_analytic_shrinkage",
        "store_precision": True,
        "assume_centered_after_training_standardization": True,
        "block_size": 1000,
        "manual_shrinkage_hyperparameter": False,
        "per_section": True,
    }
    if payload["covariance"] != expected_covariance:
        raise ValueError("Unreviewed Day 16 covariance definition")
    expected_score = {
        "method_id": METHOD_ID,
        "window_score": "squared_mahalanobis_distance",
        "score_direction": "higher_is_more_anomalous",
        "recording_aggregation": "arithmetic_mean",
    }
    if payload["score"] != expected_score:
        raise ValueError("Unreviewed Day 16 score definition")
    expected_threshold = {
        "method": "conservative_empirical_normal_fpr",
        "fit_role": "threshold_calibration_source",
        "fit_condition": "normal",
        "fit_domain": "source",
        "maximum_normal_false_positive_rate": 0.1,
        "comparison": "score_greater_than_or_equal",
    }
    if payload["threshold"] != expected_threshold:
        raise ValueError("Unsafe Day 16 threshold definition")
    expected_evaluation = {
        "ranking_roles": list(SCORE_ROLES),
        "maximum_false_positive_rate": 0.1,
        "report_overall_and_section": True,
    }
    if payload["evaluation"] != expected_evaluation:
        raise ValueError("Unreviewed Day 16 evaluation definition")
    expected_scope = {
        "fit_training_standardizer": True,
        "fit_training_covariance": True,
        "calculate_development_scores": True,
        "compare_frozen_baselines": True,
        "perform_hyperparameter_selection": False,
        "perform_feature_selection": False,
        "perform_augmentation": False,
        "access_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_test": False,
    }
    if payload["scope"] != expected_scope:
        raise ValueError("Day 16 model scope violation")
    return MahalanobisModelSpec(
        repository_root=repository_root,
        model_config_id=str(payload["model_config_id"]),
        feature_count=int(payload["representation"]["feature_count"]),
        block_size=int(payload["covariance"]["block_size"]),
        maximum_false_positive_rate=float(
            payload["evaluation"]["maximum_false_positive_rate"]
        ),
        maximum_normal_false_positive_rate=float(
            payload["threshold"]["maximum_normal_false_positive_rate"]
        ),
    )


def load_experiment_spec(
    config_path: Path, repository_root: Path
) -> MahalanobisExperimentSpec:
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 16 experiment schema")
    if payload.get("experiment_id") != "day16-mahalanobis-development-v1":
        raise ValueError("Unreviewed Day 16 experiment identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 16 experiment must remain strict source-only DG")
    expected_roles = {
        "model_fit": [FIT_ROLE],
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
        raise ValueError("Day 16 role assignment changed")
    expected_scope = {
        "reuse_frozen_development_features": True,
        "fit_training_normal_standardizer_and_covariance": True,
        "fit_normal_calibration_threshold": True,
        "calculate_development_metrics": True,
        "select_hyperparameters": False,
        "select_features": False,
        "access_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_test": False,
    }
    if payload["scope"] != expected_scope:
        raise ValueError("Day 16 experiment scope violation")
    expected = payload["expected_cache"]
    if expected.get("sections") != list(SECTIONS):
        raise ValueError("Day 16 expected sections changed")
    source = payload["source"]
    output = payload["output"]
    return MahalanobisExperimentSpec(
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
        frozen_day15_metrics_path=_repository_path(
            repository_root,
            source["frozen_day15_metrics_path"],
            "source.frozen_day15_metrics_path",
        ),
        frozen_day15_metrics_sha256=str(source["frozen_day15_metrics_sha256"]),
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


def _require_runtime() -> None:
    observed = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if observed != EXPECTED_VERSIONS:
        raise ValueError(f"Day 16 runtime differs from lock: {observed!r}")


def fit_standardizer(training: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    values = np.asarray(training, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        raise ValueError("Mahalanobis training matrix has an invalid shape")
    if not np.all(np.isfinite(values)):
        raise ValueError("Mahalanobis training matrix contains non-finite values")
    mean = np.mean(values, axis=0)
    raw_scale = np.std(values, axis=0, ddof=0)
    zero_count = int(np.sum(raw_scale == 0.0))
    scale = np.where(raw_scale == 0.0, 1.0, raw_scale)
    return mean, scale, zero_count


def apply_standardizer(
    features: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or mean.shape != scale.shape or values.shape[1:] != mean.shape:
        raise ValueError("Mahalanobis standardizer dimensions differ")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(mean)):
        raise ValueError("Mahalanobis standardizer inputs must be finite")
    if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
        raise ValueError("Mahalanobis standardizer scale must be positive")
    standardized = (values - mean) / scale
    if not np.all(np.isfinite(standardized)):
        raise ValueError("Mahalanobis standardized features are non-finite")
    return standardized


def fit_section_references(
    cache: DevelopmentFeatureCache, model: MahalanobisModelSpec
) -> Mapping[str, SectionReference]:
    references: dict[str, SectionReference] = {}
    for section in SECTIONS:
        mask = (cache.roles == FIT_ROLE) & (cache.sections == section)
        if not np.any(mask):
            raise ValueError(f"No Mahalanobis training windows for section {section}")
        if set(str(value) for value in cache.conditions[mask]) != {"normal"}:
            raise ValueError("Anomaly entered Mahalanobis fitting")
        if set(str(value) for value in cache.domains[mask]) != {"source"}:
            raise ValueError("Target row entered Mahalanobis fitting")
        mean, scale, zero_count = fit_standardizer(cache.features[mask])
        training = apply_standardizer(cache.features[mask], mean, scale)
        estimator = LedoitWolf(
            store_precision=True,
            assume_centered=True,
            block_size=model.block_size,
        ).fit(training)
        if estimator.precision_.shape != (model.feature_count, model.feature_count):
            raise ValueError("Mahalanobis precision matrix has the wrong shape")
        if not np.all(np.isfinite(estimator.precision_)):
            raise ValueError("Mahalanobis precision matrix is non-finite")
        if not 0.0 <= float(estimator.shrinkage_) <= 1.0:
            raise ValueError("Ledoit-Wolf shrinkage lies outside [0, 1]")
        references[section] = SectionReference(
            section, mean, scale, estimator, zero_count
        )
    return references


def squared_mahalanobis_scores(
    features: np.ndarray, reference: SectionReference
) -> np.ndarray:
    standardized = apply_standardizer(features, reference.mean, reference.scale)
    scores = np.asarray(reference.estimator.mahalanobis(standardized), dtype=np.float64)
    if scores.shape != (standardized.shape[0],):
        raise ValueError("Mahalanobis score vector has the wrong shape")
    if not np.all(np.isfinite(scores)) or np.any(scores < -1e-10):
        raise ValueError("Mahalanobis scores are invalid")
    return np.maximum(scores, 0.0)


def _aggregate_recordings(
    cache: DevelopmentFeatureCache,
    mask: np.ndarray,
    window_scores: np.ndarray,
) -> tuple[Mapping[str, object], ...]:
    indices = np.flatnonzero(mask)
    if window_scores.shape != (indices.size,):
        raise ValueError("Mahalanobis scores do not align with cache rows")
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for index, score in zip(indices, window_scores, strict=True):
        grouped[str(cache.file_ids[index])].append((int(index), float(score)))
    rows: list[Mapping[str, object]] = []
    for file_id, values in sorted(grouped.items()):
        first = values[0][0]
        rows.append(
            {
                "method_id": METHOD_ID,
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
                "score": float(np.mean([value[1] for value in values])),
            }
        )
    return tuple(rows)


def score_development_roles(
    cache: DevelopmentFeatureCache,
    references: Mapping[str, SectionReference],
) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        for section in SECTIONS:
            mask = (cache.roles == role) & (cache.sections == section)
            if not np.any(mask):
                raise ValueError(f"No {role} rows for section {section}")
            rows.extend(
                _aggregate_recordings(
                    cache,
                    mask,
                    squared_mahalanobis_scores(
                        cache.features[mask], references[section]
                    ),
                )
            )
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                str(row["split_role"]),
                str(row["section"]),
                str(row["record_id"]),
            ),
        )
    )


def _fit_threshold(
    score_rows: Sequence[Mapping[str, object]], maximum_normal_fpr: float
) -> Mapping[str, object]:
    records = [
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
        for row in score_rows
        if row["split_role"] == "threshold_calibration_source"
        and row["condition_label"] == "normal"
    ]
    return fit_conservative_normal_threshold(records, maximum_normal_fpr)


def evaluate_scores(
    score_rows: Sequence[Mapping[str, object]], model: MahalanobisModelSpec
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, object]]:
    threshold_fit = _fit_threshold(
        score_rows, model.maximum_normal_false_positive_rate
    )
    threshold = float(threshold_fit["threshold"])
    metric_rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        role_rows = [row for row in score_rows if row["split_role"] == role]
        warning = (
            "reused ranking diagnostic; not an unbiased estimate"
            if role == "model_selection_source"
            else "threshold-fit diagnostic; not final performance"
        )
        for section in ("overall", *SECTIONS):
            group = role_rows if section == "overall" else [
                row for row in role_rows if row["section"] == section
            ]
            labels = [int(row["label"]) for row in group]
            scores = [float(row["score"]) for row in group]
            pauc = partial_roc_auc_binary(
                labels, scores, model.maximum_false_positive_rate
            )
            fixed = threshold_metrics_binary(labels, scores, threshold)
            confusion = fixed["confusion_matrix"]
            metric_rows.append(
                {
                    "method_id": METHOD_ID,
                    "split_role": role,
                    "section": section,
                    "domain": "source",
                    "normal_count": sum(label == 0 for label in labels),
                    "anomaly_count": sum(label == 1 for label in labels),
                    "roc_auc": roc_auc_binary(labels, scores),
                    "raw_pauc_at_0_1": float(pauc["raw_area"]),
                    "standardized_pauc_at_0_1": float(pauc["standardized_area"]),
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
    return tuple(metric_rows), threshold_fit


def _read_overall_rows(path: Path, expected_hash: str) -> tuple[Mapping[str, str], ...]:
    if _sha256_file(path) != expected_hash:
        raise ValueError(f"Frozen comparison table hash differs: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    return tuple(row for row in rows if row.get("section") == "overall")


def build_comparison_rows(
    metric_rows: Sequence[Mapping[str, object]],
    experiment: MahalanobisExperimentSpec,
) -> tuple[Mapping[str, object], ...]:
    ocsvm = _read_overall_rows(
        experiment.frozen_ocsvm_metrics_path,
        experiment.frozen_ocsvm_metrics_sha256,
    )
    day15 = _read_overall_rows(
        experiment.frozen_day15_metrics_path,
        experiment.frozen_day15_metrics_sha256,
    )
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        source_rows: list[Mapping[str, object]] = []
        source_rows.extend(
            {
                "method_id": "handcrafted_rbf_ocsvm_frozen_day13",
                **row,
            }
            for row in ocsvm
            if row["split_role"] == role
        )
        source_rows.extend(
            row for row in day15 if row["split_role"] == role
        )
        source_rows.extend(
            row
            for row in metric_rows
            if row["split_role"] == role and row["section"] == "overall"
        )
        if len(source_rows) != 4:
            raise ValueError("Day 16 comparison requires exactly four methods per role")
        for row in source_rows:
            method_id = str(row["method_id"])
            rows.append(
                {
                    "split_role": role,
                    "method_id": method_id,
                    "method_status": (
                        "day16_predeclared_no_search"
                        if method_id == METHOD_ID
                        else "frozen_reference"
                    ),
                    "roc_auc": float(row["roc_auc"]),
                    "standardized_pauc_at_0_1": float(
                        row["standardized_pauc_at_0_1"]
                    ),
                    "false_positive_rate": float(row["false_positive_rate"]),
                    "recall": float(row["recall"]),
                    "f1": "" if row.get("f1") in (None, "") else float(row["f1"]),
                    "interpretation": "development evidence only; no significance claim",
                }
            )
    return tuple(rows)


def _reference_evidence(
    references: Mapping[str, SectionReference], cache: DevelopmentFeatureCache
) -> Mapping[str, object]:
    evidence: dict[str, object] = {}
    for section, reference in references.items():
        covariance_eigenvalues = np.linalg.eigvalsh(reference.estimator.covariance_)
        evidence[section] = {
            "training_window_count": int(
                np.sum((cache.roles == FIT_ROLE) & (cache.sections == section))
            ),
            "feature_count": int(reference.mean.size),
            "zero_variance_feature_count": reference.zero_variance_feature_count,
            "ledoit_wolf_shrinkage": float(reference.estimator.shrinkage_),
            "mean_sha256": _array_sha256(reference.mean),
            "scale_sha256": _array_sha256(reference.scale),
            "covariance_sha256": _array_sha256(reference.estimator.covariance_),
            "precision_sha256": _array_sha256(reference.estimator.precision_),
            "covariance_minimum_eigenvalue": float(np.min(covariance_eigenvalues)),
            "covariance_maximum_eigenvalue": float(np.max(covariance_eigenvalues)),
            "covariance_condition_number": float(
                np.max(covariance_eigenvalues) / np.min(covariance_eigenvalues)
            ),
        }
    return evidence


def run_mahalanobis_baseline(
    experiment_config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    _require_runtime()
    experiment = load_experiment_spec(experiment_config_path, repository_root)
    model = load_model_spec(experiment.model_config_path, repository_root)
    cache = load_and_validate_cache(experiment)
    if cache.features.shape[1] != model.feature_count:
        raise ValueError("Day 16 feature count differs from model contract")
    references = fit_section_references(cache, model)
    score_rows = score_development_roles(cache, references)
    metric_rows, threshold_fit = evaluate_scores(score_rows, model)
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
        "interpretation",
    )
    comparison_text = _csv_text(comparison_rows, comparison_columns)
    _atomic_write_text(experiment.score_csv_path, score_text)
    _atomic_write_text(experiment.metric_csv_path, metric_text)
    _atomic_write_text(experiment.comparison_csv_path, comparison_text)
    overall = {
        role: next(
            row
            for row in metric_rows
            if row["split_role"] == role and row["section"] == "overall"
        )
        for role in SCORE_ROLES
    }
    report = {
        "schema_version": 1,
        "evidence_type": "development_shrinkage_mahalanobis_baseline",
        "experiment_id": experiment.experiment_id,
        "run_status": "complete",
        "question": (
            "Does a training-normal full-covariance distance capture useful "
            "development anomaly structure beyond simpler frozen baselines?"
        ),
        "builder": _git_builder_state(repository_root),
        "inputs": {
            "experiment_config_path": _portable_path(
                experiment_config_path, repository_root
            ),
            "experiment_config_sha256": _sha256_file(experiment_config_path),
            "model_config_path": _portable_path(
                experiment.model_config_path, repository_root
            ),
            "model_config_sha256": _sha256_file(experiment.model_config_path),
            "feature_cache_sha256": experiment.feature_cache_sha256,
            "feature_cache_metadata_sha256": experiment.feature_cache_metadata_sha256,
            "frozen_ocsvm_metrics_sha256": experiment.frozen_ocsvm_metrics_sha256,
            "frozen_day15_metrics_sha256": experiment.frozen_day15_metrics_sha256,
        },
        "cache_validation": {
            "feature_matrix_shape": list(cache.features.shape),
            "recording_count": experiment.expected_recordings,
            "windows_per_recording": experiment.windows_per_recording,
            "roles_present": sorted(set(str(value) for value in cache.roles)),
            "domains_present": sorted(set(str(value) for value in cache.domains)),
            "final_or_target_recording_count": 0,
        },
        "method_policy": {
            "method_id": METHOD_ID,
            "all_166_features_used": True,
            "feature_selection_performed": False,
            "hyperparameter_selection_performed": False,
            "analytic_shrinkage": True,
            "per_section_fit": True,
            "recording_aggregation": "arithmetic_mean_of_five_window_scores",
        },
        "training_only_reference_evidence": _reference_evidence(references, cache),
        "threshold_fit": threshold_fit,
        "development_results": overall,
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
            **EXPECTED_VERSIONS,
            "calculation_dtype": "float64",
            "seed": "not_applicable_deterministic_covariance",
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
            "Metrics are reused-role source development diagnostics. They do not "
            "establish target-domain, final-test, or statistical superiority."
        ),
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(experiment.report_path, report_text)
    return report
