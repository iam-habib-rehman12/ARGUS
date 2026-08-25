"""Day 24 paired B5 uncertainty and frozen-threshold failure analysis."""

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
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np

from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary


ROLES = ("model_selection_source", "threshold_calibration_source")
SECTIONS = ("00", "01", "02")
LABELS = (0, 1)
SOURCE_KEYS = ("ocsvm", "mahalanobis", "autoencoder", "compact_cnn")
METHOD_ORDER = (
    "handcrafted_ocsvm",
    "all_features_ledoit_wolf_mahalanobis_sq",
    "dense_feature_autoencoder_reconstruction_mse",
    "compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq",
)
BASELINE_IDS = ("B1", "B2", "B3", "B5")
DISPLAY_NAMES = (
    "Handcrafted OCSVM",
    "All-feature shrinkage Mahalanobis",
    "Dense feature autoencoder",
    "Compact CNN embedding",
)
CANDIDATE_METHOD = METHOD_ORDER[-1]
REFERENCE_METHODS = METHOD_ORDER[:-1]
ESTIMANDS = (
    "roc_auc",
    "standardized_pauc_at_0_1",
    "macro_section_roc_auc",
)
POINT_COLUMNS = (
    "baseline_id",
    "method_id",
    "display_name",
    "split_role",
    "recording_count",
    "normal_count",
    "anomaly_count",
    *ESTIMANDS,
)
INTERVAL_COLUMNS = (
    "baseline_id",
    "method_id",
    "display_name",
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
    "candidate_baseline_id",
    "candidate_method_id",
    "candidate_display_name",
    "reference_baseline_id",
    "reference_method_id",
    "reference_display_name",
    "split_role",
    "estimand",
    "candidate_minus_reference",
    "confidence_level",
    "lower",
    "upper",
    "evidence_classification",
    "stable_primary_advantage_against_reference",
    "bootstrap_resamples",
)
SECTION_DIFFERENCE_COLUMNS = (
    "candidate_method_id",
    "reference_method_id",
    "split_role",
    "section",
    "estimand",
    "candidate_minus_reference",
    "confidence_level",
    "lower",
    "upper",
    "evidence_classification",
    "bootstrap_resamples",
)
FAILURE_COLUMNS = (
    "method_id",
    "record_id",
    "split_role",
    "section",
    "domain",
    "condition_label",
    "label",
    "window_count",
    "score",
    "threshold",
    "score_minus_threshold",
    "predicted_anomaly",
    "outcome",
)
DISTRIBUTION_COLUMNS = (
    "method_id",
    "split_role",
    "section",
    "condition_label",
    "count",
    "minimum",
    "q25",
    "median",
    "q75",
    "maximum",
    "mean",
    "standard_deviation_ddof_0",
)


@dataclass(frozen=True)
class MethodSource:
    baseline_id: str
    display_name: str
    method_id: str
    source_method_id: str
    score_csv_path: Path
    score_csv_sha256: str
    metric_csv_path: Path
    metric_csv_sha256: str
    accepted_report_path: Path
    accepted_report_sha256: str


@dataclass(frozen=True)
class AnalysisSpec:
    repository_root: Path
    config_path: Path
    analysis_id: str
    sources: tuple[MethodSource, ...]
    bootstrap_resamples: int
    random_seed: int
    confidence_level: float
    maximum_false_positive_rate: float
    expected_recordings_per_method: int
    expected_recordings_per_role: int
    expected_recordings_per_stratum: int
    expected_windows_per_recording: int
    threshold: float
    expected_false_positive_count: int
    expected_false_negative_count: int
    output_paths: Mapping[str, Path]


@dataclass(frozen=True)
class RecordingScore:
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
        return (self.split_role, self.section, self.label, self.record_id)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _repository_path(root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a portable repository-relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must remain inside the repository")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} escapes the repository") from error
    return resolved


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


def load_analysis_spec(config_path: Path, repository_root: Path) -> AnalysisSpec:
    """Load the exact prospectively frozen Day 24 analysis contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 24 schema")
    if payload.get("analysis_id") != "day24-b5-uncertainty-failure-v1":
        raise ValueError("Unreviewed Day 24 analysis identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 24 must remain source-only")
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, dict) or tuple(raw_sources) != SOURCE_KEYS:
        raise ValueError("Day 24 source set or order changed")
    sources: list[MethodSource] = []
    for index, key in enumerate(SOURCE_KEYS):
        raw = raw_sources[key]
        expected_keys = {
            "baseline_id",
            "display_name",
            "method_id",
            "source_method_id",
            "score_csv_path",
            "score_csv_sha256",
            "metric_csv_path",
            "metric_csv_sha256",
            "accepted_report_path",
            "accepted_report_sha256",
        }
        if not isinstance(raw, dict) or set(raw) != expected_keys:
            raise ValueError(f"sources.{key} contract changed")
        if (
            raw["baseline_id"] != BASELINE_IDS[index]
            or raw["display_name"] != DISPLAY_NAMES[index]
            or raw["method_id"] != METHOD_ORDER[index]
        ):
            raise ValueError(f"sources.{key} scientific identity changed")
        expected_source_method = "" if key == "ocsvm" else METHOD_ORDER[index]
        if raw["source_method_id"] != expected_source_method:
            raise ValueError(f"sources.{key} row filter changed")
        sources.append(
            MethodSource(
                baseline_id=raw["baseline_id"],
                display_name=raw["display_name"],
                method_id=raw["method_id"],
                source_method_id=raw["source_method_id"],
                score_csv_path=_repository_path(
                    repository_root, raw["score_csv_path"], f"sources.{key}.score_csv_path"
                ),
                score_csv_sha256=_require_sha256(
                    raw["score_csv_sha256"], f"sources.{key}.score_csv_sha256"
                ),
                metric_csv_path=_repository_path(
                    repository_root, raw["metric_csv_path"], f"sources.{key}.metric_csv_path"
                ),
                metric_csv_sha256=_require_sha256(
                    raw["metric_csv_sha256"], f"sources.{key}.metric_csv_sha256"
                ),
                accepted_report_path=_repository_path(
                    repository_root,
                    raw["accepted_report_path"],
                    f"sources.{key}.accepted_report_path",
                ),
                accepted_report_sha256=_require_sha256(
                    raw["accepted_report_sha256"],
                    f"sources.{key}.accepted_report_sha256",
                ),
            )
        )
    expected_analysis = {
        "candidate_method_id": CANDIDATE_METHOD,
        "reference_method_ids": list(REFERENCE_METHODS),
        "allowed_roles": list(ROLES),
        "sections": list(SECTIONS),
        "labels": list(LABELS),
        "expected_recordings_per_method": 240,
        "expected_recordings_per_role": 120,
        "expected_recordings_per_section_label_role": 20,
        "expected_windows_per_recording": 5,
        "estimands": list(ESTIMANDS),
        "section_estimand": "roc_auc",
        "maximum_false_positive_rate": 0.1,
        "bootstrap_resamples": 5000,
        "random_seed": 24082026,
        "confidence_level": 0.95,
        "interval_method": "percentile_linear",
        "resampling_unit": "recording",
        "stratification": ["split_role", "section", "label"],
        "paired_across_methods": True,
        "difference_direction": "candidate_minus_reference",
        "classification_rule": (
            "higher_if_lower_above_zero_lower_if_upper_below_zero_else_inconclusive"
        ),
        "stable_advantage_rule": (
            "candidate_roc_auc_interval_higher_in_both_roles"
        ),
        "multiple_comparison_status": "exploratory_no_adjustment",
    }
    if payload.get("analysis") != expected_analysis:
        raise ValueError("Day 24 paired-analysis contract drifted")
    expected_failure = {
        "method_id": CANDIDATE_METHOD,
        "threshold_source": "accepted_day23_calibration_normal_threshold",
        "threshold": 120.02521644045348,
        "prediction_rule": "score_greater_than_or_equal",
        "retained_outcomes": ["false_positive", "false_negative"],
        "expected_false_positive_count": 10,
        "expected_false_negative_count": 97,
        "distribution_quantiles": [0.0, 0.25, 0.5, 0.75, 1.0],
        "distribution_standard_deviation_ddof": 0,
    }
    if payload.get("failure_audit") != expected_failure:
        raise ValueError("Day 24 failure-audit contract drifted")
    expected_scope = {
        "reuse_frozen_scores": True,
        "calculate_paired_uncertainty": True,
        "audit_frozen_threshold_failures": True,
        "train_model": False,
        "retrain_model": False,
        "fit_hyperparameters": False,
        "fit_threshold": False,
        "select_features": False,
        "select_model": False,
        "select_score": False,
        "load_audio": False,
        "load_feature_cache": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
        "claim_independent_test": False,
        "claim_publication_quality_superiority": False,
        "infer_fault_type": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 24 scope permissions drifted")
    raw_output = payload.get("output")
    output_names = (
        "point_estimates_csv",
        "method_intervals_csv",
        "paired_differences_csv",
        "section_differences_csv",
        "failure_records_csv",
        "score_distributions_csv",
        "report",
    )
    if not isinstance(raw_output, dict) or set(raw_output) != {
        f"{name}_path" for name in output_names
    }:
        raise ValueError("Day 24 output contract drifted")
    output_paths = {
        name: _repository_path(
            repository_root, raw_output[f"{name}_path"], f"output.{name}_path"
        )
        for name in output_names
    }
    analysis = payload["analysis"]
    failure = payload["failure_audit"]
    return AnalysisSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        analysis_id=payload["analysis_id"],
        sources=tuple(sources),
        bootstrap_resamples=analysis["bootstrap_resamples"],
        random_seed=analysis["random_seed"],
        confidence_level=analysis["confidence_level"],
        maximum_false_positive_rate=analysis["maximum_false_positive_rate"],
        expected_recordings_per_method=analysis["expected_recordings_per_method"],
        expected_recordings_per_role=analysis["expected_recordings_per_role"],
        expected_recordings_per_stratum=analysis[
            "expected_recordings_per_section_label_role"
        ],
        expected_windows_per_recording=analysis["expected_windows_per_recording"],
        threshold=failure["threshold"],
        expected_false_positive_count=failure["expected_false_positive_count"],
        expected_false_negative_count=failure["expected_false_negative_count"],
        output_paths=output_paths,
    )


def validate_frozen_inputs(spec: AnalysisSpec) -> None:
    """Hash-check all accepted inputs and verify the Day 23 threshold identity."""

    for source in spec.sources:
        _verify_hash(source.score_csv_path, source.score_csv_sha256, "score CSV")
        _verify_hash(source.metric_csv_path, source.metric_csv_sha256, "metric CSV")
        _verify_hash(
            source.accepted_report_path,
            source.accepted_report_sha256,
            "accepted report",
        )
    report = json.loads(spec.sources[-1].accepted_report_path.read_text(encoding="utf-8"))
    if (
        report.get("run_status") != "accepted_committed_builder_rerun"
        or not report.get("builder", {}).get("accepted_committed_builder_rerun")
        or float(report.get("threshold_fit", {}).get("threshold", np.nan))
        != spec.threshold
    ):
        raise ValueError("Accepted Day 23 threshold/report identity changed")


def load_method_scores(source: MethodSource, spec: AnalysisSpec) -> tuple[RecordingScore, ...]:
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
    loaded: list[RecordingScore] = []
    with source.score_csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Frozen score CSV lacks required columns")
        if source.source_method_id and "method_id" not in reader.fieldnames:
            raise ValueError("Frozen score CSV lacks method identity")
        for row in reader:
            if source.source_method_id and row["method_id"] != source.source_method_id:
                continue
            try:
                record = RecordingScore(
                    method_id=source.method_id,
                    record_id=row["record_id"],
                    section=row["section"],
                    domain=row["domain"],
                    condition_label=row["condition_label"],
                    label=int(row["label"]),
                    split_role=row["split_role"],
                    window_count=int(row["window_count"]),
                    score=float(row["score"]),
                )
            except (TypeError, ValueError) as error:
                raise ValueError("Frozen score CSV contains invalid numeric text") from error
            loaded.append(record)
    validate_method_scores(loaded, spec)
    return tuple(sorted(loaded, key=lambda record: record.alignment_key))


def validate_method_scores(records: Sequence[RecordingScore], spec: AnalysisSpec) -> None:
    if len(records) != spec.expected_recordings_per_method:
        raise ValueError("Day 24 requires exactly 240 scores per method")
    if len({record.record_id for record in records}) != len(records):
        raise ValueError("Recording identities must be unique")
    if len({record.method_id for record in records}) != 1:
        raise ValueError("Each source must contain one method")
    strata: Counter[tuple[str, str, int]] = Counter()
    for record in records:
        if not record.record_id:
            raise ValueError("Recording identity cannot be empty")
        if record.split_role not in ROLES or record.split_role.startswith("final_"):
            raise ValueError("Only frozen source-development roles are allowed")
        if record.section not in SECTIONS or record.domain != "source":
            raise ValueError("Protected domain or unknown section entered Day 24")
        if record.label not in LABELS:
            raise ValueError("Day 24 labels must be binary")
        expected_condition = "normal" if record.label == 0 else "anomaly"
        if record.condition_label != expected_condition:
            raise ValueError("Condition and label disagree")
        if record.window_count != spec.expected_windows_per_recording:
            raise ValueError("Every recording score must aggregate exactly five windows")
        if not np.isfinite(record.score):
            raise ValueError("Anomaly score must be finite")
        strata[(record.split_role, record.section, record.label)] += 1
    expected = {
        (role, section, label): spec.expected_recordings_per_stratum
        for role in ROLES
        for section in SECTIONS
        for label in LABELS
    }
    if dict(strata) != expected:
        raise ValueError("Day 24 role/section/class balance changed")


def align_method_scores(
    records_by_method: Mapping[str, Sequence[RecordingScore]],
) -> tuple[tuple[RecordingScore, ...], Mapping[str, np.ndarray]]:
    if tuple(records_by_method) != METHOD_ORDER:
        raise ValueError("Day 24 methods must be supplied in frozen order")
    reference = tuple(records_by_method[METHOD_ORDER[0]])
    keys = tuple(record.alignment_key for record in reference)
    arrays: dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        records = tuple(records_by_method[method])
        if tuple(record.alignment_key for record in records) != keys:
            raise ValueError("Methods do not contain identical aligned recordings")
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
                raise ValueError("Aligned recording metadata changed across methods")
        values = np.asarray([record.score for record in records], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Aligned score array is non-finite")
        arrays[method] = values
    return reference, arrays


def _estimands(
    labels: np.ndarray,
    sections: np.ndarray,
    scores: np.ndarray,
    maximum_fpr: float,
) -> Mapping[str, float]:
    section_aucs = [
        roc_auc_binary(labels[sections == section], scores[sections == section])
        for section in SECTIONS
    ]
    return {
        "roc_auc": roc_auc_binary(labels, scores),
        "standardized_pauc_at_0_1": partial_roc_auc_binary(
            labels, scores, maximum_fpr
        )["standardized_area"],
        "macro_section_roc_auc": float(np.mean(section_aucs)),
    }


def point_estimates(
    reference: Sequence[RecordingScore],
    score_arrays: Mapping[str, np.ndarray],
    spec: AnalysisSpec,
) -> list[dict[str, object]]:
    labels = np.asarray([record.label for record in reference], dtype=np.int64)
    sections = np.asarray([record.section for record in reference])
    roles = np.asarray([record.split_role for record in reference])
    source_by_method = {source.method_id: source for source in spec.sources}
    rows: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        for role in ROLES:
            mask = roles == role
            rows.append(
                {
                    "baseline_id": source_by_method[method].baseline_id,
                    "method_id": method,
                    "display_name": source_by_method[method].display_name,
                    "split_role": role,
                    "recording_count": int(np.sum(mask)),
                    "normal_count": int(np.sum(labels[mask] == 0)),
                    "anomaly_count": int(np.sum(labels[mask] == 1)),
                    **_estimands(
                        labels[mask],
                        sections[mask],
                        score_arrays[method][mask],
                        spec.maximum_false_positive_rate,
                    ),
                }
            )
    return rows


def _published_metrics(source: MethodSource) -> Mapping[tuple[str, str], Mapping[str, float]]:
    values: dict[tuple[str, str], Mapping[str, float]] = {}
    with source.metric_csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Frozen metric CSV lacks a header")
        for row in reader:
            if source.source_method_id and row.get("method_id") != source.source_method_id:
                continue
            role = row.get("split_role", "")
            section = row.get("section", "")
            if role not in ROLES or section not in {"overall", *SECTIONS}:
                continue
            values[(role, section)] = {
                "roc_auc": float(row["roc_auc"]),
                "standardized_pauc_at_0_1": float(row["standardized_pauc_at_0_1"]),
                "threshold": float(row["threshold"]),
                "true_negative": float(row["true_negative"]),
                "false_positive": float(row["false_positive"]),
                "false_negative": float(row["false_negative"]),
                "true_positive": float(row["true_positive"]),
            }
    expected = {(role, section) for role in ROLES for section in ("overall", *SECTIONS)}
    if set(values) != expected:
        raise ValueError("Frozen metric table lacks required role/section rows")
    return values


def reconcile_point_estimates(
    rows: Sequence[Mapping[str, object]], spec: AnalysisSpec
) -> Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]]:
    row_by_key = {(str(row["method_id"]), str(row["split_role"])): row for row in rows}
    published_by_method: dict[str, Mapping[tuple[str, str], Mapping[str, float]]] = {}
    for source in spec.sources:
        published = _published_metrics(source)
        published_by_method[source.method_id] = published
        for role in ROLES:
            calculated = row_by_key[(source.method_id, role)]
            macro = float(np.mean([published[(role, section)]["roc_auc"] for section in SECTIONS]))
            comparisons = (
                (calculated["roc_auc"], published[(role, "overall")]["roc_auc"]),
                (
                    calculated["standardized_pauc_at_0_1"],
                    published[(role, "overall")]["standardized_pauc_at_0_1"],
                ),
                (calculated["macro_section_roc_auc"], macro),
            )
            if any(not np.isclose(a, b, rtol=0.0, atol=1e-12) for a, b in comparisons):
                raise ValueError("Recalculated point estimate disagrees with frozen metrics")
    return published_by_method


def draw_stratified_indices(
    labels: np.ndarray, sections: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    if labels.ndim != 1 or sections.ndim != 1 or labels.shape != sections.shape:
        raise ValueError("Bootstrap metadata must be aligned vectors")
    sampled: list[np.ndarray] = []
    for section in SECTIONS:
        for label in LABELS:
            candidates = np.flatnonzero((sections == section) & (labels == label))
            if candidates.size == 0:
                raise ValueError("Every bootstrap stratum must be non-empty")
            sampled.append(candidates[rng.integers(0, candidates.size, candidates.size)])
    return np.concatenate(sampled)


def _interval(values: np.ndarray, confidence_level: float) -> tuple[float, float]:
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Bootstrap distribution must be finite and one-dimensional")
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(
        values, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear"
    )
    return float(lower), float(upper)


def classify_difference(lower: float, upper: float) -> str:
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("Difference interval must be finite and ordered")
    if lower > 0.0:
        return "higher"
    if upper < 0.0:
        return "lower"
    return "inconclusive"


def bootstrap_analysis(
    reference: Sequence[RecordingScore],
    score_arrays: Mapping[str, np.ndarray],
    points: Sequence[Mapping[str, object]],
    spec: AnalysisSpec,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    Mapping[str, object],
]:
    labels_all = np.asarray([record.label for record in reference], dtype=np.int64)
    sections_all = np.asarray([record.section for record in reference])
    roles_all = np.asarray([record.split_role for record in reference])
    rng = np.random.default_rng(spec.random_seed)
    distributions = {
        (method, role, estimand): np.empty(spec.bootstrap_resamples, dtype=np.float64)
        for method in METHOD_ORDER
        for role in ROLES
        for estimand in ESTIMANDS
    }
    section_distributions = {
        (method, role, section): np.empty(spec.bootstrap_resamples, dtype=np.float64)
        for method in METHOD_ORDER
        for role in ROLES
        for section in SECTIONS
    }
    for role in ROLES:
        role_mask = roles_all == role
        labels = labels_all[role_mask]
        sections = sections_all[role_mask]
        role_scores = {method: scores[role_mask] for method, scores in score_arrays.items()}
        for replicate in range(spec.bootstrap_resamples):
            indices = draw_stratified_indices(labels, sections, rng)
            sampled_labels = labels[indices]
            sampled_sections = sections[indices]
            for method in METHOD_ORDER:
                sampled_scores = role_scores[method][indices]
                estimates = _estimands(
                    sampled_labels,
                    sampled_sections,
                    sampled_scores,
                    spec.maximum_false_positive_rate,
                )
                for estimand in ESTIMANDS:
                    distributions[(method, role, estimand)][replicate] = estimates[estimand]
                for section in SECTIONS:
                    mask = sampled_sections == section
                    section_distributions[(method, role, section)][replicate] = roc_auc_binary(
                        sampled_labels[mask], sampled_scores[mask]
                    )
    source_by_method = {source.method_id: source for source in spec.sources}
    point_by_key = {(str(row["method_id"]), str(row["split_role"])): row for row in points}
    method_intervals: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        source = source_by_method[method]
        for role in ROLES:
            point = point_by_key[(method, role)]
            for estimand in ESTIMANDS:
                lower, upper = _interval(
                    distributions[(method, role, estimand)], spec.confidence_level
                )
                method_intervals.append(
                    {
                        "baseline_id": source.baseline_id,
                        "method_id": method,
                        "display_name": source.display_name,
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
    preliminary: list[dict[str, object]] = []
    for reference_method in REFERENCE_METHODS:
        reference_source = source_by_method[reference_method]
        for role in ROLES:
            candidate_point = point_by_key[(CANDIDATE_METHOD, role)]
            reference_point = point_by_key[(reference_method, role)]
            for estimand in ESTIMANDS:
                difference = (
                    distributions[(CANDIDATE_METHOD, role, estimand)]
                    - distributions[(reference_method, role, estimand)]
                )
                lower, upper = _interval(difference, spec.confidence_level)
                preliminary.append(
                    {
                        "candidate_baseline_id": "B5",
                        "candidate_method_id": CANDIDATE_METHOD,
                        "candidate_display_name": DISPLAY_NAMES[-1],
                        "reference_baseline_id": reference_source.baseline_id,
                        "reference_method_id": reference_method,
                        "reference_display_name": reference_source.display_name,
                        "split_role": role,
                        "estimand": estimand,
                        "candidate_minus_reference": float(
                            candidate_point[estimand] - reference_point[estimand]
                        ),
                        "confidence_level": spec.confidence_level,
                        "lower": lower,
                        "upper": upper,
                        "evidence_classification": classify_difference(lower, upper),
                        "bootstrap_resamples": spec.bootstrap_resamples,
                    }
                )
    stable = {}
    for reference_method in REFERENCE_METHODS:
        primary = [
            row
            for row in preliminary
            if row["reference_method_id"] == reference_method
            and row["estimand"] == "roc_auc"
        ]
        stable[reference_method] = len(primary) == 2 and all(
            row["evidence_classification"] == "higher" for row in primary
        )
    paired_differences = [
        {
            **row,
            "stable_primary_advantage_against_reference": stable[
                str(row["reference_method_id"])
            ],
        }
        for row in preliminary
    ]
    section_differences: list[dict[str, object]] = []
    labels = labels_all
    for reference_method in REFERENCE_METHODS:
        for role in ROLES:
            role_mask = roles_all == role
            for section in SECTIONS:
                point_mask = role_mask & (sections_all == section)
                point_difference = roc_auc_binary(
                    labels[point_mask], score_arrays[CANDIDATE_METHOD][point_mask]
                ) - roc_auc_binary(
                    labels[point_mask], score_arrays[reference_method][point_mask]
                )
                distribution = (
                    section_distributions[(CANDIDATE_METHOD, role, section)]
                    - section_distributions[(reference_method, role, section)]
                )
                lower, upper = _interval(distribution, spec.confidence_level)
                section_differences.append(
                    {
                        "candidate_method_id": CANDIDATE_METHOD,
                        "reference_method_id": reference_method,
                        "split_role": role,
                        "section": section,
                        "estimand": "roc_auc",
                        "candidate_minus_reference": point_difference,
                        "confidence_level": spec.confidence_level,
                        "lower": lower,
                        "upper": upper,
                        "evidence_classification": classify_difference(lower, upper),
                        "bootstrap_resamples": spec.bootstrap_resamples,
                    }
                )
    summary = {
        "candidate_method_id": CANDIDATE_METHOD,
        "stable_primary_advantage_against": sorted(
            reference for reference, value in stable.items() if value
        ),
        "stable_primary_advantage_by_reference": dict(sorted(stable.items())),
        "classification_counts": dict(
            sorted(Counter(row["evidence_classification"] for row in paired_differences).items())
        ),
        "section_classification_counts": dict(
            sorted(Counter(row["evidence_classification"] for row in section_differences).items())
        ),
        "classification_rule": "higher if lower > 0; lower if upper < 0; otherwise inconclusive",
        "stable_advantage_rule": "B5 ROC-AUC difference interval higher in both roles",
    }
    return method_intervals, paired_differences, section_differences, summary


def audit_failures(
    records: Sequence[RecordingScore],
    threshold: float,
    expected_false_positives: int,
    expected_false_negatives: int,
) -> tuple[list[dict[str, object]], Mapping[str, object]]:
    rows: list[dict[str, object]] = []
    outcome_counts: Counter[str] = Counter()
    section_role_counts: Counter[tuple[str, str, str]] = Counter()
    for record in records:
        predicted = int(record.score >= threshold)
        outcome = {
            (0, 0): "true_negative",
            (0, 1): "false_positive",
            (1, 0): "false_negative",
            (1, 1): "true_positive",
        }[(record.label, predicted)]
        outcome_counts[outcome] += 1
        section_role_counts[(record.split_role, record.section, outcome)] += 1
        if outcome in {"false_positive", "false_negative"}:
            rows.append(
                {
                    "method_id": CANDIDATE_METHOD,
                    "record_id": record.record_id,
                    "split_role": record.split_role,
                    "section": record.section,
                    "domain": record.domain,
                    "condition_label": record.condition_label,
                    "label": record.label,
                    "window_count": record.window_count,
                    "score": record.score,
                    "threshold": threshold,
                    "score_minus_threshold": record.score - threshold,
                    "predicted_anomaly": predicted,
                    "outcome": outcome,
                }
            )
    if (
        outcome_counts["false_positive"] != expected_false_positives
        or outcome_counts["false_negative"] != expected_false_negatives
    ):
        raise ValueError("B5 frozen-threshold failure counts changed")
    return rows, {
        "threshold": threshold,
        "comparison": "score_greater_than_or_equal",
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "failure_count": len(rows),
        "section_role_outcome_counts": {
            f"{role}__{section}__{outcome}": count
            for (role, section, outcome), count in sorted(section_role_counts.items())
        },
    }


def reconcile_threshold_metrics(
    failure_summary: Mapping[str, object],
    records: Sequence[RecordingScore],
    threshold: float,
    published: Mapping[tuple[str, str], Mapping[str, float]],
) -> None:
    del failure_summary
    for role in ROLES:
        role_records = [record for record in records if record.split_role == role]
        for section in ("overall", *SECTIONS):
            group = role_records if section == "overall" else [record for record in role_records if record.section == section]
            counts = Counter(
                {
                    (0, 0): "true_negative",
                    (0, 1): "false_positive",
                    (1, 0): "false_negative",
                    (1, 1): "true_positive",
                }[(record.label, int(record.score >= threshold))]
                for record in group
            )
            frozen = published[(role, section)]
            if frozen["threshold"] != threshold or any(
                counts[name] != int(frozen[name])
                for name in ("true_negative", "false_positive", "false_negative", "true_positive")
            ):
                raise ValueError("B5 threshold outcomes disagree with frozen metrics")


def score_distributions(records: Sequence[RecordingScore]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for role in ROLES:
        role_records = [record for record in records if record.split_role == role]
        for section in ("overall", *SECTIONS):
            section_records = role_records if section == "overall" else [record for record in role_records if record.section == section]
            for condition in ("normal", "anomaly"):
                values = np.asarray(
                    [record.score for record in section_records if record.condition_label == condition],
                    dtype=np.float64,
                )
                if values.size == 0 or not np.all(np.isfinite(values)):
                    raise ValueError("B5 distribution cell is empty or non-finite")
                quantiles = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0], method="linear")
                rows.append(
                    {
                        "method_id": CANDIDATE_METHOD,
                        "split_role": role,
                        "section": section,
                        "condition_label": condition,
                        "count": values.size,
                        "minimum": quantiles[0],
                        "q25": quantiles[1],
                        "median": quantiles[2],
                        "q75": quantiles[3],
                        "maximum": quantiles[4],
                        "mean": float(np.mean(values)),
                        "standard_deviation_ddof_0": float(np.std(values, ddof=0)),
                    }
                )
    if len(rows) != 16:
        raise AssertionError("Day 24 requires 16 B5 distribution rows")
    return rows


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    builder_paths = (
        "src/argus/evaluation/compact_cnn_uncertainty.py",
        "scripts/analyze_compact_cnn_uncertainty.py",
        "configs/evaluation/day24_b5_uncertainty_failure_v1.toml",
        "docs/compact_cnn_uncertainty_failure_protocol.md",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=repository_root, check=False, capture_output=True
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
    match = contained and all(
        (repository_root / path).read_bytes() == committed[path] for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty = sorted(line[3:].split(" -> ")[-1] for line in status if len(line) >= 4)
    expected = set(builder_paths) | {
        "README.md",
        "configs/README.md",
        "scripts/README.md",
        "docs/data_card.md",
        "docs/day24_review.md",
        "docs/decision_log.md",
        "docs/definition_of_done.md",
        "docs/issue_tracker.md",
        "project/issues.json",
        "tests/evaluation/test_compact_cnn_uncertainty.py",
        "tests/test_repository_smoke.py",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/point_estimates.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/method_intervals.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/paired_differences.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/section_differences.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/failure_records.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/score_distributions.csv",
        "results/diagnostics/day24_b5_uncertainty_failure_v1/report.json",
    }
    unexpected = [path for path in dirty if path != "LICENSE" and path not in expected]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day24_builders": contained,
        "day24_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": [path for path in dirty if path == "LICENSE"],
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path)
            for path in builder_paths
            if (repository_root / path).is_file()
        },
    }


def run_analysis(config_path: Path, repository_root: Path) -> Mapping[str, object]:
    """Run the frozen score-only Day 24 audit and retain every outcome."""

    spec = load_analysis_spec(config_path, repository_root)
    validate_frozen_inputs(spec)
    records_by_method = {
        source.method_id: load_method_scores(source, spec) for source in spec.sources
    }
    reference, score_arrays = align_method_scores(records_by_method)
    points = point_estimates(reference, score_arrays, spec)
    published = reconcile_point_estimates(points, spec)
    intervals, differences, section_differences, summary = bootstrap_analysis(
        reference, score_arrays, points, spec
    )
    b5_records = tuple(records_by_method[CANDIDATE_METHOD])
    failures, failure_summary = audit_failures(
        b5_records,
        spec.threshold,
        spec.expected_false_positive_count,
        spec.expected_false_negative_count,
    )
    reconcile_threshold_metrics(
        failure_summary,
        b5_records,
        spec.threshold,
        published[CANDIDATE_METHOD],
    )
    distributions = score_distributions(b5_records)
    artifacts = {
        "point_estimates_csv": _csv_text(points, POINT_COLUMNS),
        "method_intervals_csv": _csv_text(intervals, INTERVAL_COLUMNS),
        "paired_differences_csv": _csv_text(differences, DIFFERENCE_COLUMNS),
        "section_differences_csv": _csv_text(
            section_differences, SECTION_DIFFERENCE_COLUMNS
        ),
        "failure_records_csv": _csv_text(failures, FAILURE_COLUMNS),
        "score_distributions_csv": _csv_text(distributions, DISTRIBUTION_COLUMNS),
    }
    for name, text in artifacts.items():
        _atomic_write_text(spec.output_paths[name], text)
    builder = _git_builder_state(repository_root)
    report = {
        "schema_version": 1,
        "date": "2026-08-25",
        "analysis_id": spec.analysis_id,
        "evidence_type": "development_b5_paired_uncertainty_and_failure_audit",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_pending_committed_builder_rerun"
        ),
        "question": "Are frozen B5-minus-B1/B2/B3 differences stable, and which fixed-threshold errors limit B5?",
        "configuration": {
            "path": _portable_path(config_path, repository_root),
            "sha256": _sha256_file(config_path),
        },
        "builder": builder,
        "input_validation": {
            "method_order": list(METHOD_ORDER),
            "recordings_per_method": len(reference),
            "recordings_per_role": spec.expected_recordings_per_role,
            "recordings_per_role_section_label": spec.expected_recordings_per_stratum,
            "windows_per_recording": spec.expected_windows_per_recording,
            "identical_recording_alignment": True,
            "published_metrics_reconciled": True,
            "accepted_day23_threshold_reconciled": True,
            "sources": [
                {
                    "method_id": source.method_id,
                    "score_csv_sha256": source.score_csv_sha256,
                    "metric_csv_sha256": source.metric_csv_sha256,
                    "accepted_report_sha256": source.accepted_report_sha256,
                }
                for source in spec.sources
            ],
        },
        "resampling_design": {
            "unit": "recording",
            "strata": ["split_role", "section", "label"],
            "paired_across_methods": True,
            "bootstrap_resamples": spec.bootstrap_resamples,
            "random_seed": spec.random_seed,
            "confidence_level": spec.confidence_level,
            "interval_method": "percentile_linear",
            "estimands": list(ESTIMANDS),
            "section_estimand": "roc_auc",
            "maximum_false_positive_rate": spec.maximum_false_positive_rate,
            "multiple_comparison_status": "exploratory_no_adjustment",
        },
        "comparison_summary": summary,
        "point_estimates": points,
        "primary_paired_differences": [
            row for row in differences if row["estimand"] == "roc_auc"
        ],
        "failure_audit": failure_summary,
        "artifacts": {
            f"{name}_path": _portable_path(spec.output_paths[name], repository_root)
            for name in artifacts
        }
        | {
            f"{name}_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in artifacts.items()
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "scope_guard": {
            "frozen_source_scores_reused": True,
            "paired_uncertainty_calculated": True,
            "frozen_threshold_failures_audited": True,
            "model_trained": False,
            "model_retrained": False,
            "hyperparameters_fitted": False,
            "threshold_fitted": False,
            "model_selected": False,
            "score_selected": False,
            "raw_audio_accessed": False,
            "feature_cache_accessed": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "independent_test_claimed": False,
            "publication_quality_superiority_claimed": False,
            "fault_type_inferred": False,
        },
        "limitations": [
            "Both roles are reused source-domain development data.",
            "Intervals condition on these recordings and do not include training-seed variability.",
            "Physical machine/session parent lineage is unknown, so independence cannot be proven.",
            "Comparisons are exploratory and have no multiplicity adjustment.",
            "No target-domain, new-machine, noise or final-test variability is measured.",
            "Anomaly labels do not identify physical fault type.",
        ],
        "interpretation": "Day 24 diagnoses frozen B5 evidence only; it neither selects nor changes a model.",
    }
    _atomic_write_text(
        spec.output_paths["report"],
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return report
