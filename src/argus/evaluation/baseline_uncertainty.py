"""Deterministic paired uncertainty audit for frozen development baselines."""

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


METHOD_ORDER = (
    "handcrafted_ocsvm",
    "energy_abs_robust_z",
    "transparent_stats_diagonal_rms_z",
    "all_features_ledoit_wolf_mahalanobis_sq",
)
ROLES = ("model_selection_source", "threshold_calibration_source")
SECTIONS = ("00", "01", "02")
LABELS = (0, 1)
ESTIMANDS = (
    "roc_auc",
    "standardized_pauc_at_0_1",
    "macro_section_roc_auc",
)
REFERENCE_METHOD = "handcrafted_ocsvm"
EXPECTED_SOURCE_KEYS = ("ocsvm", "energy", "six_feature", "mahalanobis")
EXPECTED_SOURCE_METHODS = {
    "ocsvm": "handcrafted_ocsvm",
    "energy": "energy_abs_robust_z",
    "six_feature": "transparent_stats_diagonal_rms_z",
    "mahalanobis": "all_features_ledoit_wolf_mahalanobis_sq",
}
POINT_COLUMNS = (
    "baseline_id",
    "method_id",
    "display_name",
    "split_role",
    "recording_count",
    "normal_count",
    "anomaly_count",
    "roc_auc",
    "standardized_pauc_at_0_1",
    "macro_section_roc_auc",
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
    "reference_method_id",
    "split_role",
    "estimand",
    "candidate_minus_reference",
    "confidence_level",
    "lower",
    "upper",
    "evidence_classification",
    "stable_primary_advantage",
    "bootstrap_resamples",
)


@dataclass(frozen=True)
class MethodSource:
    """One frozen baseline score source and its published metric identity."""

    baseline_id: str
    display_name: str
    method_id: str
    score_csv_path: Path
    score_csv_sha256: str
    metric_csv_path: Path
    metric_csv_sha256: str
    source_method_id: str


@dataclass(frozen=True)
class UncertaintySpec:
    """Prospectively fixed Day 17 comparison contract."""

    repository_root: Path
    config_path: Path
    comparison_id: str
    sources: tuple[MethodSource, ...]
    bootstrap_resamples: int
    random_seed: int
    confidence_level: float
    maximum_false_positive_rate: float
    expected_recordings_per_role: int
    expected_recordings_per_stratum: int
    expected_windows_per_recording: int
    point_estimates_csv_path: Path
    method_intervals_csv_path: Path
    paired_differences_csv_path: Path
    report_path: Path


@dataclass(frozen=True)
class BaselineScore:
    """One recording-level anomaly score with comparison identity."""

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


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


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


def _require_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def load_uncertainty_spec(config_path: Path, repository_root: Path) -> UncertaintySpec:
    """Load the exact reviewed Day 17 analysis configuration."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported uncertainty schema")
    if payload.get("comparison_id") != "day17-baseline-uncertainty-v1":
        raise ValueError("Unreviewed comparison identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Unreviewed protocol family")

    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, dict) or tuple(raw_sources) != EXPECTED_SOURCE_KEYS:
        raise ValueError("Day 17 requires the four reviewed source entries in order")
    sources: list[MethodSource] = []
    seen_methods: set[str] = set()
    for source_key in EXPECTED_SOURCE_KEYS:
        raw = raw_sources[source_key]
        if not isinstance(raw, dict):
            raise ValueError(f"sources.{source_key} must be a table")
        method_id = raw.get("method_id")
        if method_id != EXPECTED_SOURCE_METHODS[source_key]:
            raise ValueError(f"Unreviewed method for sources.{source_key}")
        if method_id in seen_methods:
            raise ValueError("Method identities must be unique")
        seen_methods.add(method_id)
        baseline_id = raw.get("baseline_id")
        display_name = raw.get("display_name")
        source_method_id = raw.get("source_method_id")
        if baseline_id not in {"B0", "B1", "B2"}:
            raise ValueError("Unreviewed baseline identifier")
        if not isinstance(display_name, str) or not display_name:
            raise ValueError("Every source requires a display name")
        if not isinstance(source_method_id, str):
            raise ValueError("source_method_id must be text")
        sources.append(
            MethodSource(
                baseline_id=baseline_id,
                display_name=display_name,
                method_id=method_id,
                score_csv_path=_repository_path(
                    repository_root,
                    raw.get("score_csv_path"),
                    f"sources.{source_key}.score_csv_path",
                ),
                score_csv_sha256=_require_sha256(
                    raw.get("score_csv_sha256"),
                    f"sources.{source_key}.score_csv_sha256",
                ),
                metric_csv_path=_repository_path(
                    repository_root,
                    raw.get("metric_csv_path"),
                    f"sources.{source_key}.metric_csv_path",
                ),
                metric_csv_sha256=_require_sha256(
                    raw.get("metric_csv_sha256"),
                    f"sources.{source_key}.metric_csv_sha256",
                ),
                source_method_id=source_method_id,
            )
        )
    if tuple(source.method_id for source in sources) != METHOD_ORDER:
        raise ValueError("Method order drifted")

    analysis = payload.get("analysis")
    expected_analysis = {
        "allowed_roles": list(ROLES),
        "sections": list(SECTIONS),
        "labels": list(LABELS),
        "expected_recordings_per_role": 120,
        "expected_recordings_per_section_label_role": 20,
        "expected_windows_per_recording": 5,
        "reference_method_id": REFERENCE_METHOD,
        "estimands": list(ESTIMANDS),
        "primary_estimand": "roc_auc",
        "maximum_false_positive_rate": 0.1,
        "bootstrap_resamples": 5000,
        "random_seed": 17082026,
        "confidence_level": 0.95,
        "interval_method": "percentile_linear",
        "resampling_unit": "recording",
        "stratification": ["split_role", "section", "label"],
        "paired_across_methods": True,
        "stable_advantage_rule": "positive_primary_difference_interval_in_both_roles",
        "multiple_comparison_status": "exploratory_no_adjustment",
    }
    if analysis != expected_analysis:
        raise ValueError("Day 17 analysis contract drifted")

    expected_scope = {
        "train_model": False,
        "fit_hyperparameters": False,
        "fit_threshold": False,
        "select_features": False,
        "select_model": False,
        "load_audio": False,
        "load_feature_cache": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 17 scope permissions drifted")
    output = payload.get("output")
    if not isinstance(output, dict) or set(output) != {
        "point_estimates_csv_path",
        "method_intervals_csv_path",
        "paired_differences_csv_path",
        "report_path",
    }:
        raise ValueError("Day 17 output contract drifted")
    return UncertaintySpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        comparison_id=payload["comparison_id"],
        sources=tuple(sources),
        bootstrap_resamples=analysis["bootstrap_resamples"],
        random_seed=analysis["random_seed"],
        confidence_level=analysis["confidence_level"],
        maximum_false_positive_rate=analysis["maximum_false_positive_rate"],
        expected_recordings_per_role=analysis["expected_recordings_per_role"],
        expected_recordings_per_stratum=analysis[
            "expected_recordings_per_section_label_role"
        ],
        expected_windows_per_recording=analysis["expected_windows_per_recording"],
        point_estimates_csv_path=_repository_path(
            repository_root,
            output["point_estimates_csv_path"],
            "output.point_estimates_csv_path",
        ),
        method_intervals_csv_path=_repository_path(
            repository_root,
            output["method_intervals_csv_path"],
            "output.method_intervals_csv_path",
        ),
        paired_differences_csv_path=_repository_path(
            repository_root,
            output["paired_differences_csv_path"],
            "output.paired_differences_csv_path",
        ),
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen {label}: {path}")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"Frozen {label} hash mismatch: expected {expected}, observed {actual}"
        )


def load_method_scores(source: MethodSource, spec: UncertaintySpec) -> tuple[BaselineScore, ...]:
    """Load and fail closed on one frozen recording-score table."""

    _verify_hash(source.score_csv_path, source.score_csv_sha256, "score CSV")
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
    loaded: list[BaselineScore] = []
    with source.score_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Score CSV is missing required recording fields")
        if source.source_method_id and "method_id" not in reader.fieldnames:
            raise ValueError("Shared score CSV is missing method_id")
        for row in reader:
            if source.source_method_id and row["method_id"] != source.source_method_id:
                continue
            try:
                label = int(row["label"])
                window_count = int(row["window_count"])
                score = float(row["score"])
            except (TypeError, ValueError) as error:
                raise ValueError("Score CSV contains invalid numeric text") from error
            record = BaselineScore(
                method_id=source.method_id,
                record_id=row["record_id"],
                section=row["section"],
                domain=row["domain"],
                condition_label=row["condition_label"],
                label=label,
                split_role=row["split_role"],
                window_count=window_count,
                score=score,
            )
            loaded.append(record)
    validate_method_scores(loaded, spec)
    return tuple(sorted(loaded, key=lambda record: record.alignment_key))


def validate_method_scores(records: Sequence[BaselineScore], spec: UncertaintySpec) -> None:
    """Enforce recording identity, class balance, and development-only scope."""

    expected_total = spec.expected_recordings_per_role * len(ROLES)
    if len(records) != expected_total:
        raise ValueError(f"Expected {expected_total} recording scores per method")
    identities: set[str] = set()
    strata: Counter[tuple[str, str, int]] = Counter()
    methods = {record.method_id for record in records}
    if len(methods) != 1:
        raise ValueError("A method score collection must have one method identity")
    for record in records:
        if not record.record_id or record.record_id in identities:
            raise ValueError("Recording identities must be non-empty and unique")
        identities.add(record.record_id)
        if record.split_role not in ROLES or record.split_role.startswith("final_"):
            raise ValueError("Only the two reviewed source development roles are allowed")
        if record.section not in SECTIONS:
            raise ValueError("Unreviewed section in score table")
        if record.domain != "source":
            raise ValueError("Target-domain scores are prohibited on Day 17")
        if record.label not in LABELS:
            raise ValueError("Labels must be binary")
        expected_condition = "normal" if record.label == 0 else "anomaly"
        if record.condition_label != expected_condition:
            raise ValueError("Condition text and binary label disagree")
        if record.window_count != spec.expected_windows_per_recording:
            raise ValueError("Every score must represent exactly five parent windows")
        if not np.isfinite(record.score):
            raise ValueError("Anomaly scores must be finite")
        strata[(record.split_role, record.section, record.label)] += 1
    expected_strata = {
        (role, section, label): spec.expected_recordings_per_stratum
        for role in ROLES
        for section in SECTIONS
        for label in LABELS
    }
    if dict(strata) != expected_strata:
        raise ValueError("Role/section/class strata do not match the frozen design")


def align_method_scores(
    records_by_method: Mapping[str, Sequence[BaselineScore]],
) -> tuple[tuple[BaselineScore, ...], Mapping[str, np.ndarray]]:
    """Require exact recording alignment and return shared metadata plus scores."""

    if tuple(records_by_method) != METHOD_ORDER:
        raise ValueError("All four methods must be supplied in reviewed order")
    reference = tuple(records_by_method[REFERENCE_METHOD])
    reference_keys = tuple(record.alignment_key for record in reference)
    score_arrays: dict[str, np.ndarray] = {}
    for method_id in METHOD_ORDER:
        records = tuple(records_by_method[method_id])
        if tuple(record.alignment_key for record in records) != reference_keys:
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
                raise ValueError("Aligned recording metadata drifted across methods")
        values = np.asarray([record.score for record in records], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Aligned scores must be finite")
        score_arrays[method_id] = values
    return reference, score_arrays


def _estimands(
    labels: np.ndarray,
    sections: np.ndarray,
    scores: np.ndarray,
    maximum_false_positive_rate: float,
) -> Mapping[str, float]:
    section_aucs = [
        roc_auc_binary(labels[sections == section], scores[sections == section])
        for section in SECTIONS
    ]
    return {
        "roc_auc": roc_auc_binary(labels, scores),
        "standardized_pauc_at_0_1": partial_roc_auc_binary(
            labels, scores, maximum_false_positive_rate
        )["standardized_area"],
        "macro_section_roc_auc": float(np.mean(section_aucs)),
    }


def point_estimates(
    reference_records: Sequence[BaselineScore],
    score_arrays: Mapping[str, np.ndarray],
    sources: Sequence[MethodSource],
    maximum_false_positive_rate: float,
) -> list[dict[str, object]]:
    """Calculate the three fixed estimands for each method and role."""

    labels = np.asarray([record.label for record in reference_records], dtype=np.int64)
    sections = np.asarray([record.section for record in reference_records])
    roles = np.asarray([record.split_role for record in reference_records])
    source_by_method = {source.method_id: source for source in sources}
    rows: list[dict[str, object]] = []
    for method_id in METHOD_ORDER:
        source = source_by_method[method_id]
        for role in ROLES:
            mask = roles == role
            estimates = _estimands(
                labels[mask],
                sections[mask],
                score_arrays[method_id][mask],
                maximum_false_positive_rate,
            )
            rows.append(
                {
                    "baseline_id": source.baseline_id,
                    "method_id": method_id,
                    "display_name": source.display_name,
                    "split_role": role,
                    "recording_count": int(np.sum(mask)),
                    "normal_count": int(np.sum(labels[mask] == 0)),
                    "anomaly_count": int(np.sum(labels[mask] == 1)),
                    **estimates,
                }
            )
    return rows


def _published_metric_values(source: MethodSource) -> Mapping[tuple[str, str], Mapping[str, float]]:
    _verify_hash(source.metric_csv_path, source.metric_csv_sha256, "metric CSV")
    values: dict[tuple[str, str], Mapping[str, float]] = {}
    with source.metric_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Metric CSV has no header")
        for row in reader:
            if source.source_method_id and row.get("method_id") != source.source_method_id:
                continue
            role = row.get("split_role", "")
            section = row.get("section", "")
            if role not in ROLES or section not in {"overall", *SECTIONS}:
                continue
            values[(role, section)] = {
                "roc_auc": float(row["roc_auc"]),
                "standardized_pauc_at_0_1": float(
                    row["standardized_pauc_at_0_1"]
                ),
            }
    if set(values) != {
        (role, section) for role in ROLES for section in ("overall", *SECTIONS)
    }:
        raise ValueError("Frozen metric table lacks reviewed role/section rows")
    return values


def reconcile_point_estimates(
    rows: Sequence[Mapping[str, object]], sources: Sequence[MethodSource]
) -> None:
    """Prove recalculated estimates equal the hash-pinned published metrics."""

    row_by_key = {(row["method_id"], row["split_role"]): row for row in rows}
    for source in sources:
        published = _published_metric_values(source)
        for role in ROLES:
            calculated = row_by_key[(source.method_id, role)]
            overall = published[(role, "overall")]
            macro = float(
                np.mean([published[(role, section)]["roc_auc"] for section in SECTIONS])
            )
            comparisons = (
                (calculated["roc_auc"], overall["roc_auc"]),
                (
                    calculated["standardized_pauc_at_0_1"],
                    overall["standardized_pauc_at_0_1"],
                ),
                (calculated["macro_section_roc_auc"], macro),
            )
            if any(not np.isclose(a, b, rtol=0.0, atol=1e-12) for a, b in comparisons):
                raise ValueError("Recalculated estimate disagrees with frozen metrics")


def draw_stratified_indices(
    labels: np.ndarray, sections: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw one section/class-stratified recording bootstrap sample."""

    if labels.ndim != 1 or sections.ndim != 1 or labels.shape != sections.shape:
        raise ValueError("Bootstrap labels and sections must be aligned vectors")
    sampled: list[np.ndarray] = []
    for section in SECTIONS:
        for label in LABELS:
            candidates = np.flatnonzero((sections == section) & (labels == label))
            if candidates.size == 0:
                raise ValueError("Every bootstrap stratum must be non-empty")
            offsets = rng.integers(0, candidates.size, size=candidates.size)
            sampled.append(candidates[offsets])
    return np.concatenate(sampled)


def _percentile_interval(
    values: np.ndarray, confidence_level: float
) -> tuple[float, float]:
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Bootstrap distribution must be finite and one-dimensional")
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(
        values, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear"
    )
    return float(lower), float(upper)


def classify_difference(lower: float, upper: float) -> str:
    """Classify a two-sided difference interval relative to zero."""

    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("Difference bounds must be finite and ordered")
    if lower > 0.0:
        return "higher"
    if upper < 0.0:
        return "lower"
    return "inconclusive"


def bootstrap_comparison(
    reference_records: Sequence[BaselineScore],
    score_arrays: Mapping[str, np.ndarray],
    point_rows: Sequence[Mapping[str, object]],
    spec: UncertaintySpec,
) -> tuple[list[dict[str, object]], list[dict[str, object]], Mapping[str, object]]:
    """Run the fixed paired stratified bootstrap and summarize intervals."""

    labels_all = np.asarray([record.label for record in reference_records], dtype=np.int64)
    sections_all = np.asarray([record.section for record in reference_records])
    roles_all = np.asarray([record.split_role for record in reference_records])
    rng = np.random.default_rng(spec.random_seed)
    distributions: dict[tuple[str, str, str], np.ndarray] = {
        (method, role, estimand): np.empty(spec.bootstrap_resamples, dtype=np.float64)
        for method in METHOD_ORDER
        for role in ROLES
        for estimand in ESTIMANDS
    }
    for role in ROLES:
        role_mask = roles_all == role
        labels = labels_all[role_mask]
        sections = sections_all[role_mask]
        role_scores = {
            method: values[role_mask] for method, values in score_arrays.items()
        }
        for replicate in range(spec.bootstrap_resamples):
            indices = draw_stratified_indices(labels, sections, rng)
            sampled_labels = labels[indices]
            sampled_sections = sections[indices]
            for method in METHOD_ORDER:
                estimates = _estimands(
                    sampled_labels,
                    sampled_sections,
                    role_scores[method][indices],
                    spec.maximum_false_positive_rate,
                )
                for estimand in ESTIMANDS:
                    distributions[(method, role, estimand)][replicate] = estimates[
                        estimand
                    ]

    source_by_method = {source.method_id: source for source in spec.sources}
    point_by_key = {
        (str(row["method_id"]), str(row["split_role"])): row for row in point_rows
    }
    interval_rows: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        source = source_by_method[method]
        for role in ROLES:
            point = point_by_key[(method, role)]
            for estimand in ESTIMANDS:
                lower, upper = _percentile_interval(
                    distributions[(method, role, estimand)], spec.confidence_level
                )
                interval_rows.append(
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
    for method in METHOD_ORDER:
        if method == REFERENCE_METHOD:
            continue
        source = source_by_method[method]
        for role in ROLES:
            candidate_point = point_by_key[(method, role)]
            reference_point = point_by_key[(REFERENCE_METHOD, role)]
            for estimand in ESTIMANDS:
                differences = (
                    distributions[(method, role, estimand)]
                    - distributions[(REFERENCE_METHOD, role, estimand)]
                )
                lower, upper = _percentile_interval(
                    differences, spec.confidence_level
                )
                preliminary.append(
                    {
                        "candidate_baseline_id": source.baseline_id,
                        "candidate_method_id": method,
                        "candidate_display_name": source.display_name,
                        "reference_method_id": REFERENCE_METHOD,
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

    stable_by_method: dict[str, bool] = {}
    for method in METHOD_ORDER:
        if method == REFERENCE_METHOD:
            continue
        primary = [
            row
            for row in preliminary
            if row["candidate_method_id"] == method and row["estimand"] == "roc_auc"
        ]
        stable_by_method[method] = len(primary) == len(ROLES) and all(
            row["evidence_classification"] == "higher" for row in primary
        )
    difference_rows = [
        {**row, "stable_primary_advantage": stable_by_method[row["candidate_method_id"]]}
        for row in preliminary
    ]
    summary = {
        "reference_method_id": REFERENCE_METHOD,
        "stable_primary_advantage_methods": sorted(
            method for method, stable in stable_by_method.items() if stable
        ),
        "classification_rule": "higher if lower > 0; lower if upper < 0; otherwise inconclusive",
        "stable_advantage_rule": "positive ROC-AUC difference interval in both roles",
    }
    return interval_rows, difference_rows, summary


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/evaluation/baseline_uncertainty.py",
        "scripts/compare_baseline_uncertainty.py",
        "configs/evaluation/day17_baseline_uncertainty_v1.toml",
        "docs/baseline_uncertainty_protocol.md",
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
        "git_commit_contains_all_day17_builders": contained,
        "day17_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path) for path in builder_paths
        },
    }


def run_baseline_uncertainty(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Validate, resample, write deterministic evidence, and return the report."""

    spec = load_uncertainty_spec(config_path, repository_root)
    records_by_method: dict[str, tuple[BaselineScore, ...]] = {}
    for source in spec.sources:
        records_by_method[source.method_id] = load_method_scores(source, spec)
    reference_records, score_arrays = align_method_scores(records_by_method)
    points = point_estimates(
        reference_records,
        score_arrays,
        spec.sources,
        spec.maximum_false_positive_rate,
    )
    reconcile_point_estimates(points, spec.sources)
    intervals, differences, comparison_summary = bootstrap_comparison(
        reference_records, score_arrays, points, spec
    )

    point_text = _csv_text(points, POINT_COLUMNS)
    interval_text = _csv_text(intervals, INTERVAL_COLUMNS)
    difference_text = _csv_text(differences, DIFFERENCE_COLUMNS)
    _atomic_write_text(spec.point_estimates_csv_path, point_text)
    _atomic_write_text(spec.method_intervals_csv_path, interval_text)
    _atomic_write_text(spec.paired_differences_csv_path, difference_text)

    report: dict[str, object] = {
        "schema_version": 1,
        "comparison_id": spec.comparison_id,
        "evidence_type": "development_baseline_paired_bootstrap_uncertainty",
        "date": "2026-08-24",
        "question": "Do frozen B0/B2 scores show a stable paired ROC-AUC advantage over B1 on both development roles?",
        "configuration": {
            "path": _portable_path(spec.config_path, spec.repository_root),
            "sha256": _sha256_file(spec.config_path),
        },
        "builder": _git_builder_state(spec.repository_root),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_validation": {
            "methods": [source.method_id for source in spec.sources],
            "recordings_per_method": len(reference_records),
            "recordings_per_role": spec.expected_recordings_per_role,
            "recordings_per_role_section_label": spec.expected_recordings_per_stratum,
            "windows_per_recording": spec.expected_windows_per_recording,
            "identical_recording_alignment": True,
            "published_metrics_reconciled": True,
            "sources": [
                {
                    "method_id": source.method_id,
                    "score_csv_path": _portable_path(
                        source.score_csv_path, spec.repository_root
                    ),
                    "score_csv_sha256": source.score_csv_sha256,
                    "metric_csv_path": _portable_path(
                        source.metric_csv_path, spec.repository_root
                    ),
                    "metric_csv_sha256": source.metric_csv_sha256,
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
            "primary_estimand": "roc_auc",
            "maximum_false_positive_rate": spec.maximum_false_positive_rate,
        },
        "comparison_summary": comparison_summary,
        "point_estimates": points,
        "primary_paired_differences": [
            row for row in differences if row["estimand"] == "roc_auc"
        ],
        "scope_guard": {
            "source_development_scores_reused": True,
            "model_trained": False,
            "hyperparameters_fitted": False,
            "threshold_fitted": False,
            "model_selected": False,
            "raw_audio_accessed": False,
            "feature_cache_accessed": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "independent_test_claimed": False,
            "publication_quality_superiority_claimed": False,
        },
        "limitations": [
            "Both roles are reused source-domain development data.",
            "Intervals quantify recording resampling uncertainty conditional on this sample only.",
            "Physical machine/session parent lineage is unknown, so recording independence cannot be proven.",
            "Comparisons are exploratory and have no multiplicity adjustment.",
            "Training-seed, target-domain, new-machine and dataset variability are not measured.",
        ],
        "artifacts": {
            "point_estimates_csv_path": _portable_path(
                spec.point_estimates_csv_path, spec.repository_root
            ),
            "point_estimates_csv_sha256": hashlib.sha256(
                point_text.encode("utf-8")
            ).hexdigest(),
            "method_intervals_csv_path": _portable_path(
                spec.method_intervals_csv_path, spec.repository_root
            ),
            "method_intervals_csv_sha256": hashlib.sha256(
                interval_text.encode("utf-8")
            ).hexdigest(),
            "paired_differences_csv_path": _portable_path(
                spec.paired_differences_csv_path, spec.repository_root
            ),
            "paired_differences_csv_sha256": hashlib.sha256(
                difference_text.encode("utf-8")
            ).hexdigest(),
        },
    }
    _atomic_write_text(
        spec.report_path,
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return report
