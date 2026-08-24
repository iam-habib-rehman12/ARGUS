"""Retrospective source-development failure analysis for frozen B3."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from html import escape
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

from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary
from argus.models.autoencoder import (
    AutoencoderSpec,
    TrainedAutoencoder,
    load_autoencoder_spec,
)
from argus.models.autoencoder_development import (
    AutoencoderDevelopmentSpec,
    fit_section_models,
    load_development_spec,
    validate_frozen_inputs,
)
from argus.models.statistical_sanity import (
    DevelopmentFeatureCache,
    FIT_ROLE,
    SCORE_ROLES,
    SECTIONS,
    load_and_validate_cache,
)


METHODS = (
    "handcrafted_ocsvm",
    "all_features_ledoit_wolf_mahalanobis_sq",
    "dense_feature_autoencoder_reconstruction_mse",
)
B3_METHOD = METHODS[-1]
ESTIMANDS = (
    "roc_auc",
    "standardized_pauc_at_0_1",
    "macro_section_roc_auc",
)
PAIRED_COMPARISONS = {
    "autoencoder_minus_ocsvm": (B3_METHOD, METHODS[0]),
    "autoencoder_minus_mahalanobis": (B3_METHOD, METHODS[1]),
}
EXPECTED_VERSIONS = {"numpy": "2.3.5", "scikit_learn": "1.9.0"}
FAILURE_COLUMNS = (
    "record_id",
    "split_role",
    "section",
    "domain",
    "condition_label",
    "label",
    "window_count",
    "ocsvm_score",
    "mahalanobis_score",
    "autoencoder_score",
    "frozen_autoencoder_threshold",
    "autoencoder_predicted_label",
    "autoencoder_outcome",
)
DISTRIBUTION_COLUMNS = (
    "method_id",
    "split_role",
    "section",
    "condition_label",
    "recording_count",
    "minimum",
    "q25",
    "median",
    "mean",
    "standard_deviation",
    "q75",
    "maximum",
)
RESIDUAL_COLUMNS = (
    "split_role",
    "section",
    "feature_index",
    "feature_name",
    "feature_family",
    "training_window_count",
    "normal_window_count",
    "anomaly_window_count",
    "training_mean_squared_residual",
    "normal_mean_squared_residual",
    "anomaly_mean_squared_residual",
    "anomaly_minus_normal",
    "anomaly_to_normal_ratio",
)
INTERVAL_COLUMNS = (
    "method_id",
    "split_role",
    "estimand",
    "point_estimate",
    "confidence_level",
    "lower",
    "upper",
    "bootstrap_resamples",
    "interval_method",
)
DIFFERENCE_COLUMNS = (
    "comparison_id",
    "candidate_method_id",
    "reference_method_id",
    "split_role",
    "estimand",
    "candidate_minus_reference",
    "confidence_level",
    "lower",
    "upper",
    "evidence_classification",
    "bootstrap_resamples",
)


@dataclass(frozen=True)
class FrozenScore:
    """One recording score from a frozen development baseline."""

    method_id: str
    record_id: str
    section: str
    domain: str
    condition_label: str
    label: int
    split_role: str
    window_count: int
    score: float

    @property
    def alignment_key(self) -> tuple[str, str, int, str]:
        return self.split_role, self.section, self.label, self.record_id


@dataclass(frozen=True)
class FailureAnalysisSpec:
    """Frozen Day 20 inputs, resampling design, and outputs."""

    repository_root: Path
    config_path: Path
    analysis_id: str
    source_paths: Mapping[str, Path]
    source_hashes: Mapping[str, str]
    bootstrap_resamples: int
    bootstrap_seed: int
    confidence_level: float
    maximum_false_positive_rate: float
    expected_recordings_per_method: int
    expected_recordings_per_role: int
    expected_recordings_per_stratum: int
    expected_windows_per_recording: int
    expected_feature_count: int
    expected_training_windows_per_section: int
    output_paths: Mapping[str, Path]


SOURCE_PATH_KEYS = (
    "day19_experiment_config",
    "model_config",
    "feature_cache",
    "feature_cache_metadata",
    "day19_report",
    "ocsvm_score",
    "ocsvm_metric",
    "mahalanobis_score",
    "mahalanobis_metric",
    "autoencoder_score",
    "autoencoder_metric",
)
OUTPUT_KEYS = (
    "failure_records_csv",
    "score_distributions_csv",
    "feature_residuals_csv",
    "method_intervals_csv",
    "paired_differences_csv",
    "distribution_svg",
    "report",
)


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


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or _sha256_file(path) != expected:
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


def load_failure_analysis_spec(
    config_path: Path, repository_root: Path
) -> FailureAnalysisSpec:
    """Load the exact reviewed Day 20 diagnostic contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 20 analysis schema")
    if payload.get("analysis_id") != "day20-b3-failure-analysis-v1":
        raise ValueError("Unreviewed Day 20 analysis identity")
    if payload.get("protocol_family") != (
        "source_only_retrospective_development_diagnostic"
    ):
        raise ValueError("Day 20 protocol family changed")
    expected_analysis = {
        "method_order": list(METHODS),
        "allowed_roles": list(SCORE_ROLES),
        "sections": list(SECTIONS),
        "labels": [0, 1],
        "expected_recordings_per_method": 240,
        "expected_recordings_per_role": 120,
        "expected_recordings_per_role_section_label": 20,
        "expected_windows_per_recording": 5,
        "expected_feature_count": 166,
        "expected_training_windows_per_section": 4500,
        "estimands": list(ESTIMANDS),
        "paired_comparisons": list(PAIRED_COMPARISONS),
        "maximum_false_positive_rate": 0.1,
        "bootstrap_resamples": 5000,
        "bootstrap_seed": 20082026,
        "confidence_level": 0.95,
        "interval_method": "percentile_linear",
        "resampling_unit": "recording",
        "stratification": ["split_role", "section", "label"],
        "threshold_source": "frozen_day19_calibration_normal_threshold",
        "threshold_comparison": "score_greater_than_or_equal",
        "selection_status": "retrospective_diagnostic_no_model_change",
    }
    if payload.get("analysis") != expected_analysis:
        raise ValueError("Day 20 analysis contract drifted")
    expected_scope = {
        "reuse_frozen_recording_scores": True,
        "regenerate_exact_frozen_b3_for_residuals": True,
        "load_frozen_feature_cache": True,
        "alter_b3_model": False,
        "fit_hyperparameters": False,
        "fit_threshold": False,
        "select_features": False,
        "select_model": False,
        "load_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
        "claim_fault_type_analysis": False,
        "claim_independent_test": False,
        "claim_statistical_superiority": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 20 scope violation")
    sources = payload.get("sources", {})
    expected_source_fields = {
        field for key in SOURCE_PATH_KEYS for field in (f"{key}_path", f"{key}_sha256")
    }
    if set(sources) != expected_source_fields:
        raise ValueError("Day 20 source set changed")
    source_paths = {
        key: _repository_path(
            repository_root, sources[f"{key}_path"], f"sources.{key}_path"
        )
        for key in SOURCE_PATH_KEYS
    }
    source_hashes = {
        key: _require_sha256(
            sources[f"{key}_sha256"], f"sources.{key}_sha256"
        )
        for key in SOURCE_PATH_KEYS
    }
    output = payload.get("output", {})
    expected_output_fields = {f"{key}_path" for key in OUTPUT_KEYS}
    if set(output) != expected_output_fields:
        raise ValueError("Day 20 output set changed")
    output_paths = {
        key: _repository_path(
            repository_root, output[f"{key}_path"], f"output.{key}_path"
        )
        for key in OUTPUT_KEYS
    }
    analysis = payload["analysis"]
    return FailureAnalysisSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        analysis_id=str(payload["analysis_id"]),
        source_paths=source_paths,
        source_hashes=source_hashes,
        bootstrap_resamples=int(analysis["bootstrap_resamples"]),
        bootstrap_seed=int(analysis["bootstrap_seed"]),
        confidence_level=float(analysis["confidence_level"]),
        maximum_false_positive_rate=float(
            analysis["maximum_false_positive_rate"]
        ),
        expected_recordings_per_method=int(
            analysis["expected_recordings_per_method"]
        ),
        expected_recordings_per_role=int(
            analysis["expected_recordings_per_role"]
        ),
        expected_recordings_per_stratum=int(
            analysis["expected_recordings_per_role_section_label"]
        ),
        expected_windows_per_recording=int(
            analysis["expected_windows_per_recording"]
        ),
        expected_feature_count=int(analysis["expected_feature_count"]),
        expected_training_windows_per_section=int(
            analysis["expected_training_windows_per_section"]
        ),
        output_paths=output_paths,
    )


def validate_sources(spec: FailureAnalysisSpec) -> Mapping[str, object]:
    """Verify every frozen input and accepted Day 19 prerequisite."""

    for key in SOURCE_PATH_KEYS:
        _verify_hash(spec.source_paths[key], spec.source_hashes[key], key)
    day19 = json.loads(spec.source_paths["day19_report"].read_text(encoding="utf-8"))
    if (
        day19.get("run_status") != "accepted_committed_builder_rerun"
        or day19.get("builder", {}).get("accepted_committed_builder_rerun") is not True
        or day19.get("scope_guard", {}).get("final_target_test_accessed") is not False
    ):
        raise ValueError("Accepted Day 19 prerequisite changed")
    return day19


def load_frozen_scores(
    path: Path,
    expected_hash: str,
    method_id: str,
    spec: FailureAnalysisSpec,
) -> tuple[FrozenScore, ...]:
    """Load one frozen score table and reject protected or malformed rows."""

    _verify_hash(path, expected_hash, f"{method_id} score table")
    required = {
        "record_id",
        "section",
        "domain",
        "condition_label",
        "label",
        "split_role",
        "window_count",
        "score",
    }
    records: list[FrozenScore] = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Frozen score table lacks required columns")
        for row in reader:
            if row.get("method_id") not in (None, "", method_id):
                continue
            record = FrozenScore(
                method_id=method_id,
                record_id=str(row["record_id"]),
                section=str(row["section"]),
                domain=str(row["domain"]),
                condition_label=str(row["condition_label"]),
                label=int(row["label"]),
                split_role=str(row["split_role"]),
                window_count=int(row["window_count"]),
                score=float(row["score"]),
            )
            records.append(record)
    if len(records) != spec.expected_recordings_per_method:
        raise ValueError("Frozen method recording count changed")
    identities: set[str] = set()
    strata: Counter[tuple[str, str, int]] = Counter()
    for record in records:
        if not record.record_id or record.record_id in identities:
            raise ValueError("Frozen recording identities must be unique")
        identities.add(record.record_id)
        if record.split_role not in SCORE_ROLES:
            raise ValueError("Protected role entered Day 20 scores")
        if record.section not in SECTIONS or record.domain != "source":
            raise ValueError("Target or unknown section entered Day 20 scores")
        if record.label not in (0, 1):
            raise ValueError("Day 20 labels must be binary")
        if record.condition_label != ("normal" if record.label == 0 else "anomaly"):
            raise ValueError("Day 20 condition and label disagree")
        if record.window_count != spec.expected_windows_per_recording:
            raise ValueError("Day 20 recording does not represent five windows")
        if not np.isfinite(record.score):
            raise ValueError("Day 20 score is non-finite")
        strata[(record.split_role, record.section, record.label)] += 1
    expected_strata = {
        (role, section, label): spec.expected_recordings_per_stratum
        for role in SCORE_ROLES
        for section in SECTIONS
        for label in (0, 1)
    }
    if dict(strata) != expected_strata:
        raise ValueError("Day 20 score strata changed")
    return tuple(sorted(records, key=lambda record: record.alignment_key))


def align_scores(
    records_by_method: Mapping[str, Sequence[FrozenScore]],
) -> tuple[tuple[FrozenScore, ...], Mapping[str, np.ndarray]]:
    """Require identical recording metadata across B1, B2 and B3."""

    if tuple(records_by_method) != METHODS:
        raise ValueError("Day 20 methods are missing or out of order")
    reference = tuple(records_by_method[METHODS[0]])
    keys = tuple(record.alignment_key for record in reference)
    arrays: dict[str, np.ndarray] = {}
    for method in METHODS:
        records = tuple(records_by_method[method])
        if tuple(record.alignment_key for record in records) != keys:
            raise ValueError("Day 20 methods do not align to identical recordings")
        for expected, observed in zip(reference, records, strict=True):
            if (
                expected.domain,
                expected.condition_label,
                expected.window_count,
            ) != (
                observed.domain,
                observed.condition_label,
                observed.window_count,
            ):
                raise ValueError("Day 20 aligned metadata drifted")
        values = np.asarray([record.score for record in records], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Day 20 aligned scores are non-finite")
        arrays[method] = values
    return reference, arrays


def _estimands(
    labels: np.ndarray, sections: np.ndarray, scores: np.ndarray, maximum_fpr: float
) -> Mapping[str, float]:
    return {
        "roc_auc": roc_auc_binary(labels, scores),
        "standardized_pauc_at_0_1": float(
            partial_roc_auc_binary(labels, scores, maximum_fpr)["standardized_area"]
        ),
        "macro_section_roc_auc": float(
            np.mean(
                [
                    roc_auc_binary(
                        labels[sections == section], scores[sections == section]
                    )
                    for section in SECTIONS
                ]
            )
        ),
    }


def calculate_point_estimates(
    records: Sequence[FrozenScore],
    arrays: Mapping[str, np.ndarray],
    maximum_fpr: float,
) -> tuple[Mapping[str, object], ...]:
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    sections = np.asarray([record.section for record in records])
    roles = np.asarray([record.split_role for record in records])
    rows: list[Mapping[str, object]] = []
    for method in METHODS:
        for role in SCORE_ROLES:
            mask = roles == role
            rows.append(
                {
                    "method_id": method,
                    "split_role": role,
                    **_estimands(labels[mask], sections[mask], arrays[method][mask], maximum_fpr),
                }
            )
    return tuple(rows)


def reconcile_frozen_metrics(
    points: Sequence[Mapping[str, object]], spec: FailureAnalysisSpec
) -> None:
    sources = {
        METHODS[0]: "ocsvm_metric",
        METHODS[1]: "mahalanobis_metric",
        METHODS[2]: "autoencoder_metric",
    }
    points_by_key = {
        (str(row["method_id"]), str(row["split_role"])): row for row in points
    }
    for method, key in sources.items():
        _verify_hash(spec.source_paths[key], spec.source_hashes[key], key)
        published: dict[tuple[str, str], Mapping[str, str]] = {}
        with spec.source_paths[key].open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("method_id") not in (None, "", method):
                    continue
                if row.get("split_role") in SCORE_ROLES and row.get("section") in (
                    "overall",
                    *SECTIONS,
                ):
                    published[(row["split_role"], row["section"])] = row
        for role in SCORE_ROLES:
            calculated = points_by_key[(method, role)]
            overall = published[(role, "overall")]
            macro = float(
                np.mean(
                    [float(published[(role, section)]["roc_auc"]) for section in SECTIONS]
                )
            )
            expected = (
                float(overall["roc_auc"]),
                float(overall["standardized_pauc_at_0_1"]),
                macro,
            )
            observed = tuple(float(calculated[name]) for name in ESTIMANDS)
            if not all(
                np.isclose(left, right, rtol=0.0, atol=1e-12)
                for left, right in zip(observed, expected, strict=True)
            ):
                raise ValueError("Day 20 point estimate differs from frozen metrics")


def _draw_indices(
    labels: np.ndarray, sections: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    sampled: list[np.ndarray] = []
    for section in SECTIONS:
        for label in (0, 1):
            candidates = np.flatnonzero((sections == section) & (labels == label))
            if candidates.size == 0:
                raise ValueError("Day 20 bootstrap stratum is empty")
            sampled.append(candidates[rng.integers(0, candidates.size, candidates.size)])
    return np.concatenate(sampled)


def _interval(values: np.ndarray, confidence_level: float) -> tuple[float, float]:
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Day 20 interval values are invalid")
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(
        values, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear"
    )
    return float(lower), float(upper)


def _classification(lower: float, upper: float) -> str:
    if lower > 0.0:
        return "higher"
    if upper < 0.0:
        return "lower"
    return "inconclusive"


def paired_bootstrap(
    records: Sequence[FrozenScore],
    arrays: Mapping[str, np.ndarray],
    points: Sequence[Mapping[str, object]],
    spec: FailureAnalysisSpec,
) -> tuple[tuple[Mapping[str, object], ...], tuple[Mapping[str, object], ...]]:
    """Run the fixed paired role/section/class recording bootstrap."""

    labels_all = np.asarray([record.label for record in records], dtype=np.int64)
    sections_all = np.asarray([record.section for record in records])
    roles_all = np.asarray([record.split_role for record in records])
    rng = np.random.default_rng(spec.bootstrap_seed)
    distributions = {
        (method, role, estimand): np.empty(spec.bootstrap_resamples, dtype=np.float64)
        for method in METHODS
        for role in SCORE_ROLES
        for estimand in ESTIMANDS
    }
    for role in SCORE_ROLES:
        role_mask = roles_all == role
        labels = labels_all[role_mask]
        sections = sections_all[role_mask]
        role_scores = {method: values[role_mask] for method, values in arrays.items()}
        for replicate in range(spec.bootstrap_resamples):
            indices = _draw_indices(labels, sections, rng)
            for method in METHODS:
                estimates = _estimands(
                    labels[indices],
                    sections[indices],
                    role_scores[method][indices],
                    spec.maximum_false_positive_rate,
                )
                for estimand in ESTIMANDS:
                    distributions[(method, role, estimand)][replicate] = estimates[
                        estimand
                    ]
    point_map = {
        (str(row["method_id"]), str(row["split_role"])): row for row in points
    }
    intervals: list[Mapping[str, object]] = []
    for method in METHODS:
        for role in SCORE_ROLES:
            point = point_map[(method, role)]
            for estimand in ESTIMANDS:
                lower, upper = _interval(
                    distributions[(method, role, estimand)], spec.confidence_level
                )
                intervals.append(
                    {
                        "method_id": method,
                        "split_role": role,
                        "estimand": estimand,
                        "point_estimate": point[estimand],
                        "confidence_level": spec.confidence_level,
                        "lower": lower,
                        "upper": upper,
                        "bootstrap_resamples": spec.bootstrap_resamples,
                        "interval_method": "percentile_linear",
                    }
                )
    differences: list[Mapping[str, object]] = []
    for comparison_id, (candidate, reference) in PAIRED_COMPARISONS.items():
        for role in SCORE_ROLES:
            candidate_point = point_map[(candidate, role)]
            reference_point = point_map[(reference, role)]
            for estimand in ESTIMANDS:
                values = (
                    distributions[(candidate, role, estimand)]
                    - distributions[(reference, role, estimand)]
                )
                lower, upper = _interval(values, spec.confidence_level)
                differences.append(
                    {
                        "comparison_id": comparison_id,
                        "candidate_method_id": candidate,
                        "reference_method_id": reference,
                        "split_role": role,
                        "estimand": estimand,
                        "candidate_minus_reference": float(
                            candidate_point[estimand] - reference_point[estimand]
                        ),
                        "confidence_level": spec.confidence_level,
                        "lower": lower,
                        "upper": upper,
                        "evidence_classification": _classification(lower, upper),
                        "bootstrap_resamples": spec.bootstrap_resamples,
                    }
                )
    return tuple(intervals), tuple(differences)


def build_failure_rows(
    records: Sequence[FrozenScore],
    arrays: Mapping[str, np.ndarray],
    threshold: float,
) -> tuple[Mapping[str, object], ...]:
    if not np.isfinite(threshold):
        raise ValueError("Frozen B3 threshold is non-finite")
    rows: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        prediction = int(arrays[B3_METHOD][index] >= threshold)
        outcome = {
            (0, 0): "true_negative",
            (0, 1): "false_positive",
            (1, 0): "false_negative",
            (1, 1): "true_positive",
        }[(record.label, prediction)]
        rows.append(
            {
                "record_id": record.record_id,
                "split_role": record.split_role,
                "section": record.section,
                "domain": record.domain,
                "condition_label": record.condition_label,
                "label": record.label,
                "window_count": record.window_count,
                "ocsvm_score": float(arrays[METHODS[0]][index]),
                "mahalanobis_score": float(arrays[METHODS[1]][index]),
                "autoencoder_score": float(arrays[METHODS[2]][index]),
                "frozen_autoencoder_threshold": threshold,
                "autoencoder_predicted_label": prediction,
                "autoencoder_outcome": outcome,
            }
        )
    return tuple(rows)


def summarize_score_distributions(
    records: Sequence[FrozenScore], arrays: Mapping[str, np.ndarray]
) -> tuple[Mapping[str, object], ...]:
    roles = np.asarray([record.split_role for record in records])
    sections = np.asarray([record.section for record in records])
    conditions = np.asarray([record.condition_label for record in records])
    rows: list[Mapping[str, object]] = []
    for method in METHODS:
        for role in SCORE_ROLES:
            for section in ("overall", *SECTIONS):
                for condition in ("normal", "anomaly"):
                    mask = (roles == role) & (conditions == condition)
                    if section != "overall":
                        mask &= sections == section
                    values = arrays[method][mask]
                    q25, median, q75 = np.quantile(
                        values, [0.25, 0.5, 0.75], method="linear"
                    )
                    rows.append(
                        {
                            "method_id": method,
                            "split_role": role,
                            "section": section,
                            "condition_label": condition,
                            "recording_count": int(values.size),
                            "minimum": float(np.min(values)),
                            "q25": float(q25),
                            "median": float(median),
                            "mean": float(np.mean(values)),
                            "standard_deviation": float(np.std(values, ddof=0)),
                            "q75": float(q75),
                            "maximum": float(np.max(values)),
                        }
                    )
    return tuple(rows)


def _squared_residuals(
    model: TrainedAutoencoder, features: np.ndarray, feature_count: int
) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != feature_count:
        raise ValueError("Day 20 residual matrix shape changed")
    standardized = model.standardizer.transform(matrix)
    reconstructed = np.asarray(model.estimator.predict(standardized), dtype=np.float64)
    residuals = np.square(standardized - reconstructed)
    if residuals.shape != standardized.shape or not np.all(np.isfinite(residuals)):
        raise ValueError("Day 20 residual matrix is invalid")
    return residuals


def feature_family(feature_name: str) -> str:
    """Map one frozen feature name to its reviewed family."""

    for prefix, family in (
        ("logmel_mean_", "logmel_mean"),
        ("logmel_std_", "logmel_std"),
        ("mfcc_mean_", "mfcc_mean"),
        ("mfcc_std_", "mfcc_std"),
    ):
        if feature_name.startswith(prefix):
            return family
    if feature_name.endswith("_mean"):
        return "transparent_mean"
    if feature_name.endswith("_std"):
        return "transparent_std"
    raise ValueError(f"Unreviewed feature name: {feature_name}")


def regenerate_and_summarize_residuals(
    spec: FailureAnalysisSpec,
    day19_report: Mapping[str, object],
) -> tuple[
    tuple[Mapping[str, object], ...],
    Mapping[str, object],
]:
    """Replay exact B3 models, verify identity, and summarize residuals."""

    day19_spec: AutoencoderDevelopmentSpec = load_development_spec(
        spec.source_paths["day19_experiment_config"], spec.repository_root
    )
    validate_frozen_inputs(day19_spec)
    model_spec: AutoencoderSpec = load_autoencoder_spec(
        spec.source_paths["model_config"], spec.repository_root
    )
    cache: DevelopmentFeatureCache = load_and_validate_cache(day19_spec)
    models = fit_section_models(cache, model_spec, day19_spec)
    accepted_training = day19_report["training_evidence"]
    replay: dict[str, object] = {}
    rows: list[Mapping[str, object]] = []
    for section in SECTIONS:
        model = models[section]
        accepted = accepted_training[section]
        exact = (
            model.model_fingerprint_sha256 == accepted["model_fingerprint_sha256"]
            and model.loss_curve_sha256 == accepted["loss_curve_sha256"]
            and dict(model.learned_array_sha256) == accepted["learned_array_sha256"]
            and model.random_seed == accepted["random_seed"]
            and int(model.estimator.n_iter_) == accepted["epochs_completed"]
        )
        if not exact:
            raise ValueError(f"Day 20 B3 replay differs for section {section}")
        replay[section] = {
            "exact_identity_match": True,
            "model_fingerprint_sha256": model.model_fingerprint_sha256,
            "loss_curve_sha256": model.loss_curve_sha256,
            "random_seed": model.random_seed,
            "epochs_completed": int(model.estimator.n_iter_),
        }
        training_mask = (cache.roles == FIT_ROLE) & (cache.sections == section)
        training_residuals = _squared_residuals(
            model, cache.features[training_mask], model_spec.feature_count
        )
        for role in SCORE_ROLES:
            role_section = (cache.roles == role) & (cache.sections == section)
            normal_mask = role_section & (cache.conditions == "normal")
            anomaly_mask = role_section & (cache.conditions == "anomaly")
            normal_residuals = _squared_residuals(
                model, cache.features[normal_mask], model_spec.feature_count
            )
            anomaly_residuals = _squared_residuals(
                model, cache.features[anomaly_mask], model_spec.feature_count
            )
            training_mean = np.mean(training_residuals, axis=0)
            normal_mean = np.mean(normal_residuals, axis=0)
            anomaly_mean = np.mean(anomaly_residuals, axis=0)
            for index, name in enumerate(cache.feature_names):
                denominator = float(normal_mean[index])
                ratio = (
                    float(anomaly_mean[index] / denominator)
                    if denominator > 0.0
                    else ""
                )
                rows.append(
                    {
                        "split_role": role,
                        "section": section,
                        "feature_index": index,
                        "feature_name": name,
                        "feature_family": feature_family(name),
                        "training_window_count": int(training_residuals.shape[0]),
                        "normal_window_count": int(normal_residuals.shape[0]),
                        "anomaly_window_count": int(anomaly_residuals.shape[0]),
                        "training_mean_squared_residual": float(training_mean[index]),
                        "normal_mean_squared_residual": denominator,
                        "anomaly_mean_squared_residual": float(anomaly_mean[index]),
                        "anomaly_minus_normal": float(
                            anomaly_mean[index] - normal_mean[index]
                        ),
                        "anomaly_to_normal_ratio": ratio,
                    }
                )
    if len(rows) != len(SCORE_ROLES) * len(SECTIONS) * spec.expected_feature_count:
        raise AssertionError("Day 20 feature residual row count changed")
    return tuple(rows), replay


def build_distribution_svg(
    records: Sequence[FrozenScore], arrays: Mapping[str, np.ndarray]
) -> str:
    """Render deterministic six-panel score histograms without a plot dependency."""

    width, height = 1200, 620
    panel_width, panel_height = 360, 230
    start_x, start_y = 50, 70
    gap_x, gap_y = 30, 70
    roles = np.asarray([record.split_role for record in records])
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    titles = {
        METHODS[0]: "B1 OCSVM",
        METHODS[1]: "B2 Mahalanobis",
        METHODS[2]: "B3 autoencoder",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:20px;font-weight:700}.label{font-size:13px}.small{font-size:11px}</style>',
        '<text x="50" y="32" class="title">Day 20 frozen source-development score distributions</text>',
    ]
    for row_index, role in enumerate(SCORE_ROLES):
        for column_index, method in enumerate(METHODS):
            x = start_x + column_index * (panel_width + gap_x)
            y = start_y + row_index * (panel_height + gap_y)
            mask = roles == role
            values = arrays[method][mask]
            role_labels = labels[mask]
            low, high = float(np.min(values)), float(np.max(values))
            if high <= low:
                high = low + 1.0
            bins = np.linspace(low, high, 13)
            normal, _ = np.histogram(values[role_labels == 0], bins=bins)
            anomaly, _ = np.histogram(values[role_labels == 1], bins=bins)
            maximum = max(int(np.max(normal)), int(np.max(anomaly)), 1)
            parts.extend(
                [
                    f'<rect x="{x}" y="{y}" width="{panel_width}" height="{panel_height}" fill="#f7f9fc" stroke="#b8c1d1"/>',
                    f'<text x="{x + 8}" y="{y + 20}" class="label">{escape(titles[method])}</text>',
                    f'<text x="{x + 8}" y="{y + 38}" class="small">{escape(role)}</text>',
                ]
            )
            chart_x, chart_y = x + 35, y + 52
            chart_width, chart_height = panel_width - 50, panel_height - 78
            bar_width = chart_width / 12.0
            for index in range(12):
                normal_height = chart_height * float(normal[index]) / maximum
                anomaly_height = chart_height * float(anomaly[index]) / maximum
                bx = chart_x + index * bar_width
                parts.append(
                    f'<rect x="{bx:.3f}" y="{chart_y + chart_height - normal_height:.3f}" width="{bar_width * 0.46:.3f}" height="{normal_height:.3f}" fill="#3978c5" opacity="0.85"/>'
                )
                parts.append(
                    f'<rect x="{bx + bar_width * 0.49:.3f}" y="{chart_y + chart_height - anomaly_height:.3f}" width="{bar_width * 0.46:.3f}" height="{anomaly_height:.3f}" fill="#d55b4d" opacity="0.85"/>'
                )
            parts.extend(
                [
                    f'<line x1="{chart_x}" y1="{chart_y + chart_height}" x2="{chart_x + chart_width}" y2="{chart_y + chart_height}" stroke="#172033"/>',
                    f'<text x="{chart_x}" y="{y + panel_height - 8}" class="small">{low:.4g}</text>',
                    f'<text x="{chart_x + chart_width - 35}" y="{y + panel_height - 8}" class="small">{high:.4g}</text>',
                ]
            )
    parts.extend(
        [
            '<rect x="935" y="34" width="12" height="12" fill="#3978c5"/><text x="952" y="44" class="small">normal</text>',
            '<rect x="1020" y="34" width="12" height="12" fill="#d55b4d"/><text x="1037" y="44" class="small">anomaly</text>',
            '<text x="50" y="607" class="small">Each panel uses its own frozen score scale; bar heights are recording counts.</text>',
            "</svg>\n",
        ]
    )
    return "".join(parts)


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builders = (
        "src/argus/evaluation/autoencoder_failure.py",
        "scripts/analyze_autoencoder_failures.py",
        "configs/evaluation/day20_b3_failure_analysis_v1.toml",
        "docs/autoencoder_failure_analysis_protocol.md",
    )
    committed: dict[str, bytes] = {}
    for path in builders:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builders)
    matched = contained and all(
        (repository_root / path).read_bytes() == committed[path] for path in builders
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
        "builder_paths": list(builders),
        "builder_sha256": {
            path: _sha256_file(repository_root / path) for path in builders
        },
        "git_commit_contains_all_day20_builders": contained,
        "day20_builders_match_git_commit": matched,
        "accepted_committed_builder_rerun": contained and matched and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
    }


def _failure_summary(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for role in SCORE_ROLES:
        role_rows = [row for row in rows if row["split_role"] == role]
        result[role] = {
            section: dict(
                Counter(
                    str(row["autoencoder_outcome"])
                    for row in role_rows
                    if section == "overall" or row["section"] == section
                )
            )
            for section in ("overall", *SECTIONS)
        }
    return result


def _top_residual_features(
    rows: Sequence[Mapping[str, object]], count: int = 5
) -> Mapping[str, object]:
    result: dict[str, object] = {}
    for role in SCORE_ROLES:
        result[role] = {}
        for section in SECTIONS:
            group = [
                row
                for row in rows
                if row["split_role"] == role and row["section"] == section
            ]
            ordered = sorted(
                group,
                key=lambda row: (
                    float(row["anomaly_minus_normal"]),
                    str(row["feature_name"]),
                ),
            )
            result[role][section] = {
                "anomaly_lower_residual_features": [
                    {
                        "feature_name": row["feature_name"],
                        "feature_family": row["feature_family"],
                        "anomaly_minus_normal": row["anomaly_minus_normal"],
                    }
                    for row in ordered[:count]
                ],
                "anomaly_higher_residual_features": [
                    {
                        "feature_name": row["feature_name"],
                        "feature_family": row["feature_family"],
                        "anomaly_minus_normal": row["anomaly_minus_normal"],
                    }
                    for row in reversed(ordered[-count:])
                ],
            }
    return result


def run_failure_analysis(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Execute and retain the frozen Day 20 B3 diagnostic."""

    observed_versions = {"numpy": np.__version__, "scikit_learn": sklearn.__version__}
    if observed_versions != EXPECTED_VERSIONS:
        raise RuntimeError(f"Day 20 runtime drift: {observed_versions}")
    spec = load_failure_analysis_spec(config_path, repository_root)
    day19_report = validate_sources(spec)
    sources = {
        METHODS[0]: "ocsvm_score",
        METHODS[1]: "mahalanobis_score",
        METHODS[2]: "autoencoder_score",
    }
    records_by_method = {
        method: load_frozen_scores(
            spec.source_paths[key], spec.source_hashes[key], method, spec
        )
        for method, key in sources.items()
    }
    records, arrays = align_scores(records_by_method)
    points = calculate_point_estimates(
        records, arrays, spec.maximum_false_positive_rate
    )
    reconcile_frozen_metrics(points, spec)
    intervals, differences = paired_bootstrap(records, arrays, points, spec)
    threshold = float(day19_report["threshold_fit"]["threshold"])
    failures = build_failure_rows(records, arrays, threshold)
    distributions = summarize_score_distributions(records, arrays)
    residuals, replay = regenerate_and_summarize_residuals(spec, day19_report)
    svg_text = build_distribution_svg(records, arrays)

    texts = {
        "failure_records_csv": _csv_text(failures, FAILURE_COLUMNS),
        "score_distributions_csv": _csv_text(distributions, DISTRIBUTION_COLUMNS),
        "feature_residuals_csv": _csv_text(residuals, RESIDUAL_COLUMNS),
        "method_intervals_csv": _csv_text(intervals, INTERVAL_COLUMNS),
        "paired_differences_csv": _csv_text(differences, DIFFERENCE_COLUMNS),
        "distribution_svg": svg_text,
    }
    for key, payload in texts.items():
        _atomic_write_text(spec.output_paths[key], payload)
    primary_differences = [
        row for row in differences if row["estimand"] == "roc_auc"
    ]
    classifications = Counter(
        str(row["evidence_classification"]) for row in differences
    )
    builder = _git_builder_state(repository_root)
    report = {
        "schema_version": 1,
        "date": "2026-08-24",
        "analysis_id": spec.analysis_id,
        "evidence_type": "retrospective_frozen_b3_source_development_diagnostic",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_pending_committed_builder_rerun"
        ),
        "question": (
            "Where does frozen B3 fail, and do paired recording intervals support "
            "a difference from frozen B1 or B2 on reused source-development roles?"
        ),
        "configuration": {
            "path": _portable_path(config_path, repository_root),
            "sha256": _sha256_file(config_path),
        },
        "builder": builder,
        "input_validation": {
            "all_frozen_hashes_passed": True,
            "methods": list(METHODS),
            "recordings_per_method": len(records),
            "recordings_per_role": spec.expected_recordings_per_role,
            "recordings_per_role_section_label": spec.expected_recordings_per_stratum,
            "identical_recording_alignment": True,
            "published_metrics_reconciled": True,
            "source_sha256": dict(spec.source_hashes),
        },
        "frozen_b3_replay": replay,
        "frozen_threshold": {
            "value": threshold,
            "comparison": "score_greater_than_or_equal",
            "refitted": False,
        },
        "failure_summary": _failure_summary(failures),
        "point_estimates": list(points),
        "primary_paired_differences": primary_differences,
        "paired_interval_classification_counts": dict(classifications),
        "top_residual_features": _top_residual_features(residuals),
        "resampling_design": {
            "unit": "recording",
            "strata": ["split_role", "section", "label"],
            "paired_across_methods": True,
            "bootstrap_resamples": spec.bootstrap_resamples,
            "random_seed": spec.bootstrap_seed,
            "confidence_level": spec.confidence_level,
            "interval_method": "percentile_linear",
            "estimands": list(ESTIMANDS),
        },
        "artifacts": {
            key: {
                "path": _portable_path(spec.output_paths[key], repository_root),
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            }
            for key, payload in texts.items()
        },
        "runtime": {
            "python": platform.python_version(),
            **EXPECTED_VERSIONS,
            "calculation_dtype": "float64",
        },
        "scope_guard": {
            "frozen_scores_reused": True,
            "exact_b3_regenerated_for_residuals": True,
            "b3_altered": False,
            "hyperparameters_fitted": False,
            "threshold_fitted": False,
            "features_selected": False,
            "model_selected": False,
            "raw_audio_accessed": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "fault_type_inferred": False,
            "independent_test_claimed": False,
            "statistical_superiority_claimed": False,
        },
        "limitations": [
            "Both scored roles are reused source-development samples.",
            "Bootstrap intervals quantify recording resampling uncertainty only.",
            "Training-seed, target-domain, new-machine and dataset variability remain unmeasured.",
            "Physical fault type, severity and session lineage are unknown.",
            "Residual associations do not establish a causal failure mechanism.",
        ],
        "interpretation": (
            "This diagnostic may motivate a prospectively designed representation, "
            "but cannot modify B3 or establish final, target-domain or fault evidence."
        ),
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(spec.output_paths["report"], report_text)
    return report
