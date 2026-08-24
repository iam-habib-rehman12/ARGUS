"""Binary anomaly-score evaluation with explicit threshold provenance."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tomllib
from typing import Iterable, Mapping, Sequence
from uuid import uuid4

import numpy as np

from argus.data.manifest import sha256_text_lf


SCORE_FIXTURE_COLUMNS = (
    "record_id",
    "fixture_partition",
    "domain",
    "section",
    "condition_label",
    "label",
    "score",
    "data_role",
)


@dataclass(frozen=True)
class ScoreRecord:
    """One labelled anomaly score with reporting and provenance identity."""

    record_id: str
    fixture_partition: str
    domain: str
    section: str
    condition_label: str
    label: int
    score: float
    data_role: str


@dataclass(frozen=True)
class RocCurve:
    """ROC coordinates at the end of each equal-score group."""

    false_positive_rates: tuple[float, ...]
    true_positive_rates: tuple[float, ...]
    thresholds: tuple[float, ...]


@dataclass(frozen=True)
class EvaluationSpec:
    """Frozen Day 11 conventions and synthetic evidence paths."""

    repository_root: Path
    evaluation_config_id: str
    builder_id: str
    fixture_csv_path: Path
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float
    required_domains: tuple[str, ...]
    required_sections: tuple[str, ...]
    distribution_quantiles: tuple[float, ...]
    distribution_histogram_edges: tuple[float, ...]
    output_report_path: Path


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


def load_evaluation_spec(config_path: Path, repository_root: Path) -> EvaluationSpec:
    """Load and strictly validate the Day 11 evaluation conventions."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported evaluation configuration schema")
    if payload.get("evaluation_config_id") != "argus-synthetic-evaluation-v1":
        raise ValueError("Unreviewed evaluation configuration identity")
    if payload.get("builder_id") != "argus-binary-evaluation-builder-v1":
        raise ValueError("Unreviewed evaluation builder identity")

    expected_labels = {
        "normal_value": 0,
        "anomaly_value": 1,
        "normal_name": "normal",
        "anomaly_name": "anomaly",
    }
    for field, expected in expected_labels.items():
        if payload["labels"].get(field) != expected:
            raise ValueError(f"Unreviewed label convention: {field}")

    expected_scores = {
        "direction": "higher_is_more_anomalous",
        "require_finite": True,
        "threshold_comparison": "score_greater_than_or_equal",
    }
    for field, expected in expected_scores.items():
        if payload["scores"].get(field) != expected:
            raise ValueError(f"Unreviewed score convention: {field}")

    expected_roc = {
        "tie_policy": "group_equal_scores",
        "integration": "trapezoidal",
    }
    for field, expected in expected_roc.items():
        if payload["roc"].get(field) != expected:
            raise ValueError(f"Unreviewed ROC convention: {field}")

    partial_auc = payload["partial_auc"]
    expected_partial_auc = {
        "maximum_false_positive_rate": 0.1,
        "endpoint_policy": "linear_interpolation",
        "report_raw_area": True,
        "standardization": "mcclish_sklearn_compatible",
    }
    for field, expected in expected_partial_auc.items():
        if partial_auc.get(field) != expected:
            raise ValueError(f"Unreviewed partial-AUC convention: {field}")

    threshold = payload["threshold"]
    expected_threshold = {
        "method": "conservative_empirical_normal_fpr",
        "maximum_normal_false_positive_rate": 0.1,
        "required_fixture_partition": "threshold_calibration",
        "required_data_role": "threshold_calibration_source",
        "required_condition": "normal",
        "required_domain": "source",
        "tie_policy": "raise_threshold_above_tied_boundary_if_required",
    }
    for field, expected in expected_threshold.items():
        if threshold.get(field) != expected:
            raise ValueError(f"Unreviewed threshold convention: {field}")

    reporting = payload["reporting"]
    expected_reporting = {
        "required_domains": ["source", "target"],
        "required_sections": ["00", "01", "02"],
        "report_overall_descriptive": True,
        "report_domain_metrics": True,
        "report_section_domain_cells": True,
        "undefined_metric_policy": "null_with_reason",
        "distribution_quantiles": [0.0, 0.25, 0.5, 0.75, 1.0],
        "distribution_histogram_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    }
    for field, expected in expected_reporting.items():
        if reporting.get(field) != expected:
            raise ValueError(f"Unreviewed reporting convention: {field}")

    scope = payload["scope"]
    required_true = {
        "synthetic_known_answer_fixture_only",
        "fit_threshold_on_synthetic_calibration",
        "calculate_synthetic_metrics",
    }
    if any(scope.get(field) is not True for field in required_true):
        raise ValueError("Day 11 synthetic evaluation scope is not enabled")
    prohibited = {
        field
        for field, value in scope.items()
        if field not in required_true and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 11 scope violation: {sorted(prohibited)}")

    source = payload["source"]
    output = payload["output"]
    return EvaluationSpec(
        repository_root=repository_root,
        evaluation_config_id=str(payload["evaluation_config_id"]),
        builder_id=str(payload["builder_id"]),
        fixture_csv_path=_repository_path(
            repository_root, source["fixture_csv_path"], "source.fixture_csv_path"
        ),
        maximum_false_positive_rate=float(
            partial_auc["maximum_false_positive_rate"]
        ),
        maximum_normal_false_positive_rate=float(
            threshold["maximum_normal_false_positive_rate"]
        ),
        required_domains=tuple(str(value) for value in reporting["required_domains"]),
        required_sections=tuple(str(value) for value in reporting["required_sections"]),
        distribution_quantiles=tuple(
            float(value) for value in reporting["distribution_quantiles"]
        ),
        distribution_histogram_edges=tuple(
            float(value) for value in reporting["distribution_histogram_edges"]
        ),
        output_report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def _validate_arrays(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    require_both_classes: bool,
) -> tuple[np.ndarray, np.ndarray]:
    label_values = np.asarray(labels)
    score_values = np.asarray(scores, dtype=np.float64)
    if label_values.ndim != 1 or score_values.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional")
    if label_values.size == 0 or label_values.size != score_values.size:
        raise ValueError("Labels and scores must be non-empty and equally sized")
    if label_values.dtype.kind not in "biu" or not np.all(
        np.isin(label_values, [0, 1])
    ):
        raise ValueError("Labels must contain only integer 0 and 1")
    if not np.all(np.isfinite(score_values)):
        raise ValueError("Scores must all be finite")
    label_values = label_values.astype(np.int64, copy=False)
    if require_both_classes and set(label_values.tolist()) != {0, 1}:
        raise ValueError("ROC metrics require both normal and anomaly labels")
    return label_values, score_values


def roc_curve_binary(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> RocCurve:
    """Calculate a deterministic ROC curve with equal scores grouped."""

    label_values, score_values = _validate_arrays(
        labels, scores, require_both_classes=True
    )
    order = np.argsort(-score_values, kind="stable")
    ordered_scores = score_values[order]
    ordered_labels = label_values[order]
    group_ends = np.r_[
        np.flatnonzero(np.diff(ordered_scores) != 0.0),
        ordered_scores.size - 1,
    ]
    cumulative_true = np.cumsum(ordered_labels, dtype=np.int64)
    true_positives = cumulative_true[group_ends]
    false_positives = group_ends + 1 - true_positives
    positives = int(np.sum(label_values == 1))
    negatives = int(np.sum(label_values == 0))
    true_positive_rates = np.r_[0.0, true_positives / positives]
    false_positive_rates = np.r_[0.0, false_positives / negatives]
    thresholds = np.r_[np.inf, ordered_scores[group_ends]]
    if false_positive_rates[-1] != 1.0 or true_positive_rates[-1] != 1.0:
        raise AssertionError("ROC curve does not terminate at (1, 1)")
    return RocCurve(
        false_positive_rates=tuple(float(value) for value in false_positive_rates),
        true_positive_rates=tuple(float(value) for value in true_positive_rates),
        thresholds=tuple(float(value) for value in thresholds),
    )


def _trapezoidal_area(x: Sequence[float], y: Sequence[float]) -> float:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    if x_values.ndim != 1 or y_values.shape != x_values.shape or x_values.size < 2:
        raise ValueError("Area inputs must be equal one-dimensional arrays")
    if np.any(np.diff(x_values) < 0.0):
        raise ValueError("Area x coordinates must be non-decreasing")
    widths = np.diff(x_values)
    heights = (y_values[:-1] + y_values[1:]) * 0.5
    return float(np.sum(widths * heights))


def roc_auc_binary(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Calculate threshold-free ROC-AUC; higher scores mean more anomalous."""

    curve = roc_curve_binary(labels, scores)
    return _trapezoidal_area(
        curve.false_positive_rates, curve.true_positive_rates
    )


def partial_roc_auc_binary(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    maximum_false_positive_rate: float,
) -> Mapping[str, float]:
    """Return raw and McClish-standardized ROC area up to max FPR."""

    if not 0.0 < maximum_false_positive_rate < 1.0:
        raise ValueError("Partial AUC maximum FPR must be strictly between 0 and 1")
    curve = roc_curve_binary(labels, scores)
    fpr = np.asarray(curve.false_positive_rates, dtype=np.float64)
    tpr = np.asarray(curve.true_positive_rates, dtype=np.float64)
    last_inside = int(np.flatnonzero(fpr <= maximum_false_positive_rate)[-1])
    clipped_fpr = list(fpr[: last_inside + 1])
    clipped_tpr = list(tpr[: last_inside + 1])
    if clipped_fpr[-1] < maximum_false_positive_rate:
        next_index = last_inside + 1
        if next_index >= fpr.size or fpr[next_index] <= fpr[last_inside]:
            raise ValueError("ROC curve cannot interpolate the partial-AUC endpoint")
        fraction = (
            (maximum_false_positive_rate - fpr[last_inside])
            / (fpr[next_index] - fpr[last_inside])
        )
        endpoint_tpr = tpr[last_inside] + fraction * (
            tpr[next_index] - tpr[last_inside]
        )
        clipped_fpr.append(maximum_false_positive_rate)
        clipped_tpr.append(float(endpoint_tpr))
    raw_area = _trapezoidal_area(clipped_fpr, clipped_tpr)
    minimum_area = 0.5 * maximum_false_positive_rate**2
    maximum_area = maximum_false_positive_rate
    standardized = 0.5 * (
        1.0 + (raw_area - minimum_area) / (maximum_area - minimum_area)
    )
    return {
        "maximum_false_positive_rate": maximum_false_positive_rate,
        "raw_area": raw_area,
        "standardized_area": standardized,
    }


def threshold_metrics_binary(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> Mapping[str, object]:
    """Calculate confusion counts and metrics using score >= threshold."""

    label_values, score_values = _validate_arrays(
        labels, scores, require_both_classes=False
    )
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    predicted = (score_values >= threshold).astype(np.int64)
    true_positive = int(np.sum((label_values == 1) & (predicted == 1)))
    true_negative = int(np.sum((label_values == 0) & (predicted == 0)))
    false_positive = int(np.sum((label_values == 0) & (predicted == 1)))
    false_negative = int(np.sum((label_values == 1) & (predicted == 0)))

    undefined: list[str] = []

    def ratio(numerator: int, denominator: int, name: str) -> float | None:
        if denominator == 0:
            undefined.append(name)
            return None
        return numerator / denominator

    precision = ratio(
        true_positive, true_positive + false_positive, "precision"
    )
    recall = ratio(true_positive, true_positive + false_negative, "recall")
    false_positive_rate = ratio(
        false_positive, false_positive + true_negative, "false_positive_rate"
    )
    if precision is None or recall is None or precision + recall == 0.0:
        f1: float | None = None
        undefined.append("f1")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    accuracy = (
        true_positive + true_negative
    ) / label_values.size
    return {
        "threshold": threshold,
        "comparison": "score_greater_than_or_equal",
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
        "accuracy_non_headline": accuracy,
        "undefined_metrics": sorted(set(undefined)),
    }


def fit_conservative_normal_threshold(
    records: Iterable[ScoreRecord], maximum_normal_false_positive_rate: float
) -> Mapping[str, object]:
    """Fit a calibration-only threshold with conservative tied-score handling."""

    rows = tuple(records)
    if not rows:
        raise ValueError("Threshold calibration records cannot be empty")
    if not 0.0 <= maximum_normal_false_positive_rate < 1.0:
        raise ValueError("Maximum normal FPR must be in [0, 1)")
    record_ids = [row.record_id for row in rows]
    if any(not value for value in record_ids) or len(record_ids) != len(set(record_ids)):
        raise ValueError("Threshold calibration record IDs must be unique")
    for row in rows:
        if row.fixture_partition != "threshold_calibration":
            raise ValueError("Threshold fit contains a non-calibration partition")
        if row.data_role != "threshold_calibration_source":
            raise ValueError("Threshold fit contains a forbidden data role")
        if row.domain != "source":
            raise ValueError("Strict threshold calibration must remain source-domain")
        if row.condition_label != "normal" or row.label != 0:
            raise ValueError("Normal-only threshold fit contains an anomaly")
        if not math.isfinite(row.score):
            raise ValueError("Threshold calibration score is non-finite")

    scores = np.asarray([row.score for row in rows], dtype=np.float64)
    allowed_false_positives = math.floor(
        maximum_normal_false_positive_rate * scores.size + 1e-12
    )
    candidates = sorted(set(float(value) for value in scores))
    above_maximum = float(np.nextafter(np.max(scores), np.inf))
    if not math.isfinite(above_maximum):
        raise ValueError("Cannot construct a finite conservative threshold")
    candidates.append(above_maximum)
    selected_threshold: float | None = None
    observed_false_positives: int | None = None
    for candidate in candidates:
        count = int(np.sum(scores >= candidate))
        if count <= allowed_false_positives:
            selected_threshold = candidate
            observed_false_positives = count
            break
    if selected_threshold is None or observed_false_positives is None:
        raise AssertionError("Conservative threshold search did not terminate")
    membership = "\n".join(sorted(record_ids)).encode("utf-8")
    return {
        "method": "conservative_empirical_normal_fpr",
        "threshold": selected_threshold,
        "comparison": "score_greater_than_or_equal",
        "maximum_normal_false_positive_rate": maximum_normal_false_positive_rate,
        "calibration_record_count": len(rows),
        "allowed_false_positive_count": allowed_false_positives,
        "observed_false_positive_count": observed_false_positives,
        "observed_false_positive_rate": observed_false_positives / len(rows),
        "input_record_ids_sha256": hashlib.sha256(membership).hexdigest(),
        "input_role_counts": dict(sorted(Counter(row.data_role for row in rows).items())),
        "input_condition_counts": dict(
            sorted(Counter(row.condition_label for row in rows).items())
        ),
        "input_domain_counts": dict(sorted(Counter(row.domain for row in rows).items())),
        "final_test_accessed": False,
    }


def _distribution(
    rows: Sequence[ScoreRecord],
    quantiles: Sequence[float],
    histogram_edges: Sequence[float],
) -> Mapping[str, object]:
    scores = np.asarray([row.score for row in rows], dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Score-distribution group cannot be empty")
    edges = np.asarray(histogram_edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("Histogram edges must be strictly increasing")
    if np.any(scores < edges[0]) or np.any(scores > edges[-1]):
        raise ValueError("A score falls outside the declared histogram edges")
    counts, _ = np.histogram(scores, bins=edges)
    quantile_values = np.quantile(
        scores, np.asarray(quantiles, dtype=np.float64), method="linear"
    )
    return {
        "count": int(scores.size),
        "minimum": float(np.min(scores)),
        "maximum": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "standard_deviation_ddof_0": float(np.std(scores, ddof=0)),
        "quantiles": {
            f"{quantile:.2f}": float(value)
            for quantile, value in zip(quantiles, quantile_values, strict=True)
        },
        "histogram": {
            "edges": [float(value) for value in edges],
            "counts": [int(value) for value in counts],
            "left_closed_right_open_except_last": True,
        },
    }


def _evaluate_group(
    rows: Sequence[ScoreRecord],
    threshold: float,
    maximum_false_positive_rate: float,
    quantiles: Sequence[float],
    histogram_edges: Sequence[float],
) -> Mapping[str, object]:
    labels = [row.label for row in rows]
    scores = [row.score for row in rows]
    auc = roc_auc_binary(labels, scores)
    partial_auc = partial_roc_auc_binary(
        labels, scores, maximum_false_positive_rate
    )
    thresholded = threshold_metrics_binary(labels, scores, threshold)
    distributions = {
        condition: _distribution(
            [row for row in rows if row.condition_label == condition],
            quantiles,
            histogram_edges,
        )
        for condition in ("normal", "anomaly")
    }
    return {
        "record_count": len(rows),
        "normal_count": sum(row.label == 0 for row in rows),
        "anomaly_count": sum(row.label == 1 for row in rows),
        "roc_auc": auc,
        "partial_auc": partial_auc,
        "thresholded": thresholded,
        "score_distributions": distributions,
    }


def evaluate_records(
    records: Iterable[ScoreRecord],
    *,
    threshold: float,
    maximum_false_positive_rate: float,
    required_domains: Sequence[str],
    required_sections: Sequence[str],
    quantiles: Sequence[float],
    histogram_edges: Sequence[float],
) -> Mapping[str, object]:
    """Report overall, domain, and section-domain results without pooling only."""

    rows = tuple(records)
    if not rows:
        raise ValueError("Evaluation records cannot be empty")
    ids = [row.record_id for row in rows]
    if len(ids) != len(set(ids)) or any(not value for value in ids):
        raise ValueError("Evaluation record IDs must be non-empty and unique")
    for row in rows:
        if row.fixture_partition != "evaluation":
            raise ValueError("Evaluation contains a non-evaluation fixture partition")
        if row.data_role != "synthetic_evaluation_fixture":
            raise ValueError("Day 11 evaluation contains a non-synthetic role")
        if row.domain not in required_domains or row.section not in required_sections:
            raise ValueError("Evaluation row has an undeclared domain or section")
        expected_condition = "anomaly" if row.label == 1 else "normal"
        if row.condition_label != expected_condition:
            raise ValueError("Evaluation condition and binary label disagree")
        if not math.isfinite(row.score):
            raise ValueError("Evaluation score is non-finite")

    domain_results: dict[str, object] = {}
    section_domain_results: dict[str, object] = {}
    for domain in required_domains:
        domain_rows = [row for row in rows if row.domain == domain]
        if not domain_rows:
            raise ValueError(f"Required domain is absent: {domain}")
        domain_results[domain] = _evaluate_group(
            domain_rows,
            threshold,
            maximum_false_positive_rate,
            quantiles,
            histogram_edges,
        )
        for section in required_sections:
            cell_rows = [row for row in domain_rows if row.section == section]
            if not cell_rows:
                raise ValueError(f"Required section-domain cell is absent: {section}/{domain}")
            section_domain_results[f"section_{section}__domain_{domain}"] = _evaluate_group(
                cell_rows,
                threshold,
                maximum_false_positive_rate,
                quantiles,
                histogram_edges,
            )

    overall = _evaluate_group(
        list(rows),
        threshold,
        maximum_false_positive_rate,
        quantiles,
        histogram_edges,
    )
    macro_domain_auc = float(
        np.mean([domain_results[domain]["roc_auc"] for domain in required_domains])
    )
    return {
        "overall_descriptive_not_a_replacement_for_domains": overall,
        "domains": domain_results,
        "section_domain_cells": section_domain_results,
        "macro_domain_roc_auc": macro_domain_auc,
    }


def load_score_fixture(path: Path) -> tuple[ScoreRecord, ...]:
    """Load a portable synthetic CSV and validate its row schema."""

    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCORE_FIXTURE_COLUMNS:
            raise ValueError("Synthetic score fixture columns differ from schema")
        raw_rows = tuple(reader)
    records: list[ScoreRecord] = []
    for row_number, row in enumerate(raw_rows, start=2):
        try:
            label = int(row["label"])
            score = float(row["score"])
        except ValueError as exc:
            raise ValueError(f"Invalid numeric fixture row {row_number}") from exc
        if str(label) != row["label"] or label not in (0, 1):
            raise ValueError(f"Invalid binary label in fixture row {row_number}")
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score in fixture row {row_number}")
        records.append(
            ScoreRecord(
                record_id=row["record_id"],
                fixture_partition=row["fixture_partition"],
                domain=row["domain"],
                section=row["section"],
                condition_label=row["condition_label"],
                label=label,
                score=score,
                data_role=row["data_role"],
            )
        )
    if len({row.record_id for row in records}) != len(records):
        raise ValueError("Synthetic score fixture contains duplicate record IDs")
    return tuple(records)


def build_synthetic_evaluation(
    spec: EvaluationSpec, config_path: Path
) -> Mapping[str, object]:
    """Build deterministic known-answer evidence without benchmark/model scores."""

    records = load_score_fixture(spec.fixture_csv_path)
    calibration = tuple(
        row for row in records if row.fixture_partition == "threshold_calibration"
    )
    evaluation = tuple(row for row in records if row.fixture_partition == "evaluation")
    if len(calibration) + len(evaluation) != len(records):
        raise ValueError("Fixture contains an undeclared partition")
    threshold_record = fit_conservative_normal_threshold(
        calibration, spec.maximum_normal_false_positive_rate
    )
    results = evaluate_records(
        evaluation,
        threshold=float(threshold_record["threshold"]),
        maximum_false_positive_rate=spec.maximum_false_positive_rate,
        required_domains=spec.required_domains,
        required_sections=spec.required_sections,
        quantiles=spec.distribution_quantiles,
        histogram_edges=spec.distribution_histogram_edges,
    )
    module_path = Path(__file__).resolve()
    return {
        "schema_version": 1,
        "evidence_type": "synthetic_binary_evaluation_known_answer",
        "evaluation_config_id": spec.evaluation_config_id,
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": _portable_path(config_path, spec.repository_root),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/evaluate_synthetic.py",
            "python_constraint": ">=3.12,<3.13",
            "runtime_dependencies": [f"numpy=={np.__version__}"],
            "deterministic_runtime_timestamp_omitted": True,
        },
        "source": {
            "fixture_csv_path": _portable_path(spec.fixture_csv_path, spec.repository_root),
            "fixture_csv_sha256": sha256_text_lf(spec.fixture_csv_path),
            "fixture_row_count": len(records),
            "fixture_partition_counts": dict(
                sorted(Counter(row.fixture_partition for row in records).items())
            ),
            "real_dataset_files_loaded": 0,
            "real_model_score_files_loaded": 0,
        },
        "conventions": {
            "normal_label": 0,
            "anomaly_label": 1,
            "higher_score_is_more_anomalous": True,
            "threshold_comparison": "score_greater_than_or_equal",
            "roc_tie_policy": "group_equal_scores",
            "roc_integration": "trapezoidal",
            "partial_auc_maximum_false_positive_rate": spec.maximum_false_positive_rate,
            "partial_auc_endpoint": "linear_interpolation",
            "partial_auc_standardization": "mcclish_sklearn_compatible",
            "undefined_metric_policy": "null_with_reason",
            "accuracy_is_non_headline": True,
        },
        "threshold_fit": threshold_record,
        "evaluation": results,
        "known_answer_status": {
            "source_domain_expected_perfect_ranking": True,
            "source_domain_roc_auc": results["domains"]["source"]["roc_auc"],
            "target_domain_expected_imperfect_ranking": True,
            "target_domain_roc_auc": results["domains"]["target"]["roc_auc"],
            "source_and_target_reported_separately": True,
        },
        "known_limitations": [
            "all scores and labels are synthetic known-answer fixtures",
            "metrics do not measure any Argus model or benchmark performance",
            "the Day 11 threshold method is a versioned initial operating policy, not an optimized deployment threshold",
            "confidence intervals and multi-seed aggregation require future real experiments",
        ],
        "scope_guard": {
            "synthetic_fixture_only": True,
            "benchmark_audio_loaded": False,
            "benchmark_features_loaded": False,
            "model_scores_calculated": False,
            "model_trained": False,
            "threshold_fitted_on_final_scores": False,
            "target_adaptation_accessed": False,
            "final_test_accessed": False,
        },
    }


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_synthetic_evaluation(
    spec: EvaluationSpec, config_path: Path
) -> Mapping[str, object]:
    """Publish portable deterministic Day 11 evaluation evidence."""

    report = build_synthetic_evaluation(spec, config_path)
    _atomic_write_text(
        spec.output_report_path,
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return report
