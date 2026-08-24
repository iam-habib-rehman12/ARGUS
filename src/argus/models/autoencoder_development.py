"""Frozen normal-only dense autoencoder development baseline for Day 19."""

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
import sklearn

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.models.autoencoder import (
    AutoencoderSpec,
    TrainedAutoencoder,
    load_autoencoder_spec,
    reconstruction_scores,
    train_autoencoder,
)
from argus.models.statistical_sanity import (
    DevelopmentFeatureCache,
    FIT_ROLE,
    SCORE_ROLES,
    SECTIONS,
    load_and_validate_cache,
)


METHOD_ID = "dense_feature_autoencoder_reconstruction_mse"
EXPECTED_VERSIONS = {"numpy": "2.3.5", "scikit_learn": "1.9.0"}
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
COMPARISON_COLUMNS = (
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


@dataclass(frozen=True)
class AutoencoderDevelopmentSpec:
    """Day 19 input identities, permissions, expectations, and outputs."""

    repository_root: Path
    config_path: Path
    experiment_id: str
    model_config_path: Path
    model_config_sha256: str
    day18_gate_report_path: Path
    day18_gate_report_sha256: str
    feature_cache_path: Path
    feature_cache_sha256: str
    feature_cache_metadata_path: Path
    feature_cache_metadata_sha256: str
    frozen_ocsvm_metrics_path: Path
    frozen_ocsvm_metrics_sha256: str
    frozen_mahalanobis_metrics_path: Path
    frozen_mahalanobis_metrics_sha256: str
    frozen_uncertainty_report_path: Path
    frozen_uncertainty_report_sha256: str
    expected_rows: int
    expected_columns: int
    expected_recordings: int
    windows_per_recording: int
    training_windows_per_section: int
    scoring_windows_per_role_per_section: int
    feature_names_sha256: str
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float
    score_csv_path: Path
    metric_csv_path: Path
    comparison_csv_path: Path
    report_path: Path


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a portable repository-relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must remain inside the repository")
    resolved = (repository_root / candidate).resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} escapes the repository") from error
    return resolved


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _require_hash(path: Path, expected: str, label: str) -> None:
    if _sha256_file(path) != expected:
        raise ValueError(f"Frozen {label} hash mismatch")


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


def _require_runtime() -> None:
    observed = {"numpy": np.__version__, "scikit_learn": sklearn.__version__}
    if observed != EXPECTED_VERSIONS:
        raise RuntimeError(
            f"Day 19 runtime drift: expected {EXPECTED_VERSIONS}, observed {observed}"
        )


def load_development_spec(
    config_path: Path, repository_root: Path
) -> AutoencoderDevelopmentSpec:
    """Load the exact prospectively frozen Day 19 experiment contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 19 experiment schema")
    if payload.get("experiment_id") != "day19-autoencoder-development-v1":
        raise ValueError("Unreviewed Day 19 experiment identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 19 must remain strict source-only DG")
    if payload.get("baseline_id") != "B3":
        raise ValueError("Day 19 baseline identity changed")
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
    if payload.get("roles") != expected_roles:
        raise ValueError("Day 19 role assignment changed")
    expected_evaluation = {
        "maximum_false_positive_rate": 0.1,
        "maximum_normal_false_positive_rate": 0.1,
        "threshold_comparison": "score_greater_than_or_equal",
        "report_overall_and_sections": True,
        "comparison_methods": [
            "handcrafted_rbf_ocsvm_frozen_day13",
            "all_features_ledoit_wolf_mahalanobis_sq",
            METHOD_ID,
        ],
        "comparison_status": (
            "descriptive_reused_development_roles_no_superiority_claim"
        ),
    }
    if payload.get("evaluation") != expected_evaluation:
        raise ValueError("Day 19 evaluation contract drifted")
    expected_scope = {
        "reuse_frozen_development_features": True,
        "fit_section_models_from_training_normal_only": True,
        "fit_normal_calibration_threshold": True,
        "calculate_development_metrics": True,
        "save_pickle_or_model_object": False,
        "select_architecture": False,
        "select_optimizer": False,
        "select_epochs": False,
        "select_features": False,
        "select_seed": False,
        "access_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_test": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 19 scope violation")
    expected = payload.get("expected_cache", {})
    if expected.get("sections") != list(SECTIONS):
        raise ValueError("Day 19 expected sections changed")
    exact_counts = {
        "matrix_rows": 14700,
        "matrix_columns": 166,
        "recording_count": 2940,
        "windows_per_recording": 5,
        "training_windows_per_section": 4500,
        "scoring_windows_per_role_per_section": 200,
    }
    if any(expected.get(key) != value for key, value in exact_counts.items()):
        raise ValueError("Day 19 cache counts drifted")
    source = payload.get("source", {})
    expected_source_keys = {
        "model_config_path",
        "model_config_sha256",
        "day18_gate_report_path",
        "day18_gate_report_sha256",
        "feature_cache_path",
        "feature_cache_sha256",
        "feature_cache_metadata_path",
        "feature_cache_metadata_sha256",
        "frozen_ocsvm_metrics_path",
        "frozen_ocsvm_metrics_sha256",
        "frozen_mahalanobis_metrics_path",
        "frozen_mahalanobis_metrics_sha256",
        "frozen_uncertainty_report_path",
        "frozen_uncertainty_report_sha256",
    }
    if set(source) != expected_source_keys:
        raise ValueError("Day 19 source set changed")
    output = payload.get("output", {})
    if set(output) != {
        "score_csv_path",
        "metric_csv_path",
        "comparison_csv_path",
        "report_path",
    }:
        raise ValueError("Day 19 output set changed")
    feature_names_hash = _require_sha256(
        expected.get("feature_names_sha256"), "expected_cache.feature_names_sha256"
    )
    kwargs: dict[str, object] = {}
    for field in (
        "model_config",
        "day18_gate_report",
        "feature_cache",
        "feature_cache_metadata",
        "frozen_ocsvm_metrics",
        "frozen_mahalanobis_metrics",
        "frozen_uncertainty_report",
    ):
        kwargs[f"{field}_path"] = _repository_path(
            repository_root, source[f"{field}_path"], f"source.{field}_path"
        )
        kwargs[f"{field}_sha256"] = _require_sha256(
            source[f"{field}_sha256"], f"source.{field}_sha256"
        )
    return AutoencoderDevelopmentSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        experiment_id=str(payload["experiment_id"]),
        expected_rows=int(expected["matrix_rows"]),
        expected_columns=int(expected["matrix_columns"]),
        expected_recordings=int(expected["recording_count"]),
        windows_per_recording=int(expected["windows_per_recording"]),
        training_windows_per_section=int(expected["training_windows_per_section"]),
        scoring_windows_per_role_per_section=int(
            expected["scoring_windows_per_role_per_section"]
        ),
        feature_names_sha256=feature_names_hash,
        maximum_false_positive_rate=float(
            payload["evaluation"]["maximum_false_positive_rate"]
        ),
        maximum_normal_false_positive_rate=float(
            payload["evaluation"]["maximum_normal_false_positive_rate"]
        ),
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
        **kwargs,
    )


def validate_frozen_inputs(experiment: AutoencoderDevelopmentSpec) -> None:
    """Hash-check frozen inputs and enforce prerequisite evidence gates."""

    inputs = (
        (experiment.model_config_path, experiment.model_config_sha256, "model config"),
        (
            experiment.day18_gate_report_path,
            experiment.day18_gate_report_sha256,
            "Day 18 gate report",
        ),
        (experiment.feature_cache_path, experiment.feature_cache_sha256, "feature cache"),
        (
            experiment.feature_cache_metadata_path,
            experiment.feature_cache_metadata_sha256,
            "feature-cache metadata",
        ),
        (
            experiment.frozen_ocsvm_metrics_path,
            experiment.frozen_ocsvm_metrics_sha256,
            "Day 13 OCSVM metrics",
        ),
        (
            experiment.frozen_mahalanobis_metrics_path,
            experiment.frozen_mahalanobis_metrics_sha256,
            "Day 16 Mahalanobis metrics",
        ),
        (
            experiment.frozen_uncertainty_report_path,
            experiment.frozen_uncertainty_report_sha256,
            "Day 17 uncertainty report",
        ),
    )
    for path, expected, label in inputs:
        _require_hash(path, expected, label)
    gate = json.loads(experiment.day18_gate_report_path.read_text(encoding="utf-8"))
    if (
        gate.get("evidence_type") != "synthetic_software_verification_only"
        or gate.get("acceptance", {}).get("all_checks_passed") is not True
        or gate.get("builder", {}).get("accepted_committed_builder_rerun") is not True
        or gate.get("configuration", {}).get("model_sha256")
        != experiment.model_config_sha256
    ):
        raise ValueError("Day 18 prerequisite gate is not accepted")
    uncertainty = json.loads(
        experiment.frozen_uncertainty_report_path.read_text(encoding="utf-8")
    )
    if (
        uncertainty.get("comparison_summary", {}).get(
            "stable_primary_advantage_methods"
        )
        != []
        or uncertainty.get("scope_guard", {}).get("final_source_test_accessed")
        is not False
    ):
        raise ValueError("Day 17 uncertainty interpretation changed")


def training_matrix_for_section(
    cache: DevelopmentFeatureCache, section: str, expected_count: int
) -> np.ndarray:
    """Return one section's source-normal fit rows or reject contamination."""

    if section not in SECTIONS:
        raise ValueError(f"Unknown section: {section}")
    mask = (cache.roles == FIT_ROLE) & (cache.sections == section)
    if int(np.sum(mask)) != expected_count:
        raise ValueError(f"Section {section} training-window count changed")
    if set(str(value) for value in cache.conditions[mask]) != {"normal"}:
        raise ValueError("Anomaly entered autoencoder fitting")
    if set(str(value) for value in cache.domains[mask]) != {"source"}:
        raise ValueError("Target row entered autoencoder fitting")
    if set(int(value) for value in cache.labels[mask]) != {0}:
        raise ValueError("Positive label entered autoencoder fitting")
    return np.asarray(cache.features[mask], dtype=np.float64)


def fit_section_models(
    cache: DevelopmentFeatureCache,
    model_spec: AutoencoderSpec,
    experiment: AutoencoderDevelopmentSpec,
) -> Mapping[str, TrainedAutoencoder]:
    """Fit exactly one frozen model per section with its declared seed."""

    models: dict[str, TrainedAutoencoder] = {}
    for section in SECTIONS:
        training = training_matrix_for_section(
            cache, section, experiment.training_windows_per_section
        )
        seed = model_spec.random_seed_base + model_spec.section_seed_offsets[section]
        models[section] = train_autoencoder(training, model_spec, seed)
    return models


def _aggregate_recordings(
    cache: DevelopmentFeatureCache,
    mask: np.ndarray,
    window_scores: np.ndarray,
    expected_windows: int,
) -> tuple[Mapping[str, object], ...]:
    indices = np.flatnonzero(mask)
    scores = np.asarray(window_scores, dtype=np.float64)
    if scores.shape != (indices.size,) or not np.all(np.isfinite(scores)):
        raise ValueError("Autoencoder scores do not align with cache rows")
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for index, score in zip(indices, scores, strict=True):
        grouped[str(cache.file_ids[index])].append((int(index), float(score)))
    rows: list[Mapping[str, object]] = []
    for file_id, values in sorted(grouped.items()):
        if len(values) != expected_windows:
            raise ValueError(f"Recording {file_id} has an unexpected scored window count")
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
    models: Mapping[str, TrainedAutoencoder],
    model_spec: AutoencoderSpec,
    experiment: AutoencoderDevelopmentSpec,
) -> tuple[Mapping[str, object], ...]:
    """Score only the two approved source-development roles."""

    if set(models) != set(SECTIONS):
        raise ValueError("Day 19 requires exactly one model per section")
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        for section in SECTIONS:
            mask = (cache.roles == role) & (cache.sections == section)
            if int(np.sum(mask)) != experiment.scoring_windows_per_role_per_section:
                raise ValueError(f"{role}/{section} scoring-window count changed")
            rows.extend(
                _aggregate_recordings(
                    cache,
                    mask,
                    reconstruction_scores(
                        models[section], cache.features[mask], model_spec.feature_count
                    ),
                    experiment.windows_per_recording,
                )
            )
    result = tuple(
        sorted(
            rows,
            key=lambda row: (
                str(row["split_role"]),
                str(row["section"]),
                str(row["record_id"]),
            ),
        )
    )
    if len(result) != 240:
        raise ValueError("Day 19 must produce exactly 240 recording scores")
    return result


def fit_threshold(
    score_rows: Sequence[Mapping[str, object]], maximum_normal_fpr: float
) -> Mapping[str, object]:
    """Fit one threshold from calibration normal recordings only."""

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
        and int(row["label"]) == 0
    ]
    if len(records) != 60 or any(record.domain != "source" for record in records):
        raise ValueError("Threshold fit must contain 60 source calibration normals")
    return fit_conservative_normal_threshold(records, maximum_normal_fpr)


def evaluate_scores(
    score_rows: Sequence[Mapping[str, object]],
    experiment: AutoencoderDevelopmentSpec,
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, object]]:
    """Calculate ranking and fixed-threshold development diagnostics."""

    threshold_fit = fit_threshold(
        score_rows, experiment.maximum_normal_false_positive_rate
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
            group = (
                role_rows
                if section == "overall"
                else [row for row in role_rows if row["section"] == section]
            )
            labels = [int(row["label"]) for row in group]
            scores = [float(row["score"]) for row in group]
            pauc = partial_roc_auc_binary(
                labels, scores, experiment.maximum_false_positive_rate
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
    if len(metric_rows) != 8:
        raise AssertionError("Day 19 must retain eight metric rows")
    return tuple(metric_rows), threshold_fit


def _read_overall_rows(path: Path, expected_hash: str) -> tuple[Mapping[str, str], ...]:
    _require_hash(path, expected_hash, "comparison metric table")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    overall = tuple(row for row in rows if row.get("section") == "overall")
    if len(overall) != 2:
        raise ValueError("Frozen metric table must have two overall role rows")
    return overall


def build_comparison_rows(
    metric_rows: Sequence[Mapping[str, object]],
    experiment: AutoencoderDevelopmentSpec,
) -> tuple[Mapping[str, object], ...]:
    """Build a descriptive B1/B2/B3 table without selecting a winner."""

    ocsvm = _read_overall_rows(
        experiment.frozen_ocsvm_metrics_path,
        experiment.frozen_ocsvm_metrics_sha256,
    )
    mahalanobis = _read_overall_rows(
        experiment.frozen_mahalanobis_metrics_path,
        experiment.frozen_mahalanobis_metrics_sha256,
    )
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        candidates: list[Mapping[str, object]] = []
        candidates.extend(
            {"method_id": "handcrafted_rbf_ocsvm_frozen_day13", **row}
            for row in ocsvm
            if row["split_role"] == role
        )
        candidates.extend(row for row in mahalanobis if row["split_role"] == role)
        candidates.extend(
            row
            for row in metric_rows
            if row["split_role"] == role and row["section"] == "overall"
        )
        if len(candidates) != 3:
            raise ValueError("Day 19 comparison requires exactly three methods per role")
        for row in candidates:
            method_id = str(row["method_id"])
            rows.append(
                {
                    "split_role": role,
                    "method_id": method_id,
                    "method_status": (
                        "day19_predeclared_single_seed"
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
                    "interpretation": (
                        "development evidence only; no selection or superiority claim"
                    ),
                }
            )
    return tuple(rows)


def _training_evidence(
    models: Mapping[str, TrainedAutoencoder],
    cache: DevelopmentFeatureCache,
) -> Mapping[str, object]:
    evidence: dict[str, object] = {}
    for section in SECTIONS:
        trained = models[section]
        losses = np.asarray(trained.estimator.loss_curve_, dtype=np.float64)
        evidence[section] = {
            "training_role": FIT_ROLE,
            "training_domain": "source",
            "training_condition": "normal",
            "training_window_count": int(
                np.sum((cache.roles == FIT_ROLE) & (cache.sections == section))
            ),
            "random_seed": trained.random_seed,
            "parameter_count": trained.parameter_count,
            "epochs_completed": int(trained.estimator.n_iter_),
            "initial_half_squared_error_loss": float(losses[0]),
            "final_half_squared_error_loss": float(losses[-1]),
            "minimum_half_squared_error_loss": float(np.min(losses)),
            "zero_scale_feature_count": (
                trained.standardizer.zero_scale_feature_count
            ),
            "model_fingerprint_sha256": trained.model_fingerprint_sha256,
            "loss_curve_sha256": trained.loss_curve_sha256,
            "learned_array_sha256": dict(trained.learned_array_sha256),
        }
    return evidence


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/models/autoencoder_development.py",
        "scripts/run_autoencoder_baseline.py",
        "configs/models/dense_autoencoder_v1.toml",
        "configs/experiments/day19_autoencoder_development_v1.toml",
        "docs/autoencoder_development_protocol.md",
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
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path) for path in builder_paths
        },
        "git_commit_contains_all_day19_builders": contained,
        "day19_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
    }


def run_autoencoder_development(
    experiment_config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Execute the frozen Day 19 B3 source-development experiment."""

    _require_runtime()
    experiment = load_development_spec(experiment_config_path, repository_root)
    validate_frozen_inputs(experiment)
    model_spec = load_autoencoder_spec(
        experiment.model_config_path, repository_root
    )
    cache = load_and_validate_cache(experiment)
    if cache.features.shape[1] != model_spec.feature_count:
        raise ValueError("Day 19 feature count differs from the model contract")
    models = fit_section_models(cache, model_spec, experiment)
    score_rows = score_development_roles(cache, models, model_spec, experiment)
    metric_rows, threshold_fit = evaluate_scores(score_rows, experiment)
    comparison_rows = build_comparison_rows(metric_rows, experiment)
    score_text = _csv_text(score_rows, SCORE_COLUMNS)
    metric_text = _csv_text(metric_rows, METRIC_COLUMNS)
    comparison_text = _csv_text(comparison_rows, COMPARISON_COLUMNS)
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
    builder = _git_builder_state(repository_root)
    report = {
        "schema_version": 1,
        "date": "2026-08-24",
        "evidence_type": "source_development_dense_autoencoder_baseline",
        "experiment_id": experiment.experiment_id,
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_pending_committed_builder_rerun"
        ),
        "question": (
            "Does the frozen normal-only dense feature autoencoder provide useful "
            "source-development anomaly evidence relative to frozen B1 and B2?"
        ),
        "builder": builder,
        "inputs": {
            "experiment_config_path": _portable_path(
                experiment_config_path, repository_root
            ),
            "experiment_config_sha256": _sha256_file(experiment_config_path),
            "model_config_path": _portable_path(
                experiment.model_config_path, repository_root
            ),
            "model_config_sha256": experiment.model_config_sha256,
            "day18_gate_report_sha256": experiment.day18_gate_report_sha256,
            "feature_cache_sha256": experiment.feature_cache_sha256,
            "feature_cache_metadata_sha256": (
                experiment.feature_cache_metadata_sha256
            ),
            "frozen_ocsvm_metrics_sha256": (
                experiment.frozen_ocsvm_metrics_sha256
            ),
            "frozen_mahalanobis_metrics_sha256": (
                experiment.frozen_mahalanobis_metrics_sha256
            ),
            "frozen_uncertainty_report_sha256": (
                experiment.frozen_uncertainty_report_sha256
            ),
        },
        "cache_validation": {
            "feature_matrix_shape": list(cache.features.shape),
            "recording_count": experiment.expected_recordings,
            "windows_per_recording": experiment.windows_per_recording,
            "roles_present": sorted(set(str(value) for value in cache.roles)),
            "domains_present": sorted(set(str(value) for value in cache.domains)),
            "protected_recording_count": 0,
        },
        "method_policy": {
            "method_id": METHOD_ID,
            "architecture": [166, 64, 16, 64, 166],
            "per_section_model": True,
            "training_only_standardization": True,
            "fixed_epochs": model_spec.max_iter,
            "model_objects_saved": False,
            "architecture_selected": False,
            "optimizer_selected": False,
            "epoch_budget_selected": False,
            "features_selected": False,
            "seed_selected": False,
            "recording_aggregation": "arithmetic_mean_of_exactly_five_windows",
        },
        "training_evidence": _training_evidence(models, cache),
        "threshold_fit": threshold_fit,
        "development_results": overall,
        "artifacts": {
            "score_csv_path": _portable_path(
                experiment.score_csv_path, repository_root
            ),
            "score_csv_sha256": hashlib.sha256(score_text.encode("utf-8")).hexdigest(),
            "metric_csv_path": _portable_path(
                experiment.metric_csv_path, repository_root
            ),
            "metric_csv_sha256": hashlib.sha256(
                metric_text.encode("utf-8")
            ).hexdigest(),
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
            "section_seeds": {
                section: model_spec.random_seed_base
                + model_spec.section_seed_offsets[section]
                for section in SECTIONS
            },
        },
        "scope_guard": {
            "raw_audio_accessed": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "model_or_threshold_selected": False,
            "final_performance_claimed": False,
            "statistical_significance_claimed": False,
            "edge_readiness_claimed": False,
        },
        "limitations": [
            "Both scored roles are reused source-domain development data.",
            "Only one prospectively fixed training seed was run per section.",
            "No target-domain, final-test, noise-robustness or edge result was calculated.",
            "Point estimates do not establish statistical superiority over B1 or B2.",
        ],
        "interpretation": (
            "This is B3 source-development baseline evidence. All outcomes are "
            "retained, and the method cannot be changed after viewing these scores."
        ),
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(experiment.report_path, report_text)
    return report
