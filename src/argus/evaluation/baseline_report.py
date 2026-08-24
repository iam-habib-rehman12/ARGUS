"""Independent Day 13 analysis of the frozen development OCSVM scores.

This module never loads audio, feature caches, model objects, target data, or
final-test data.  It treats the clean Day 12 score table as an immutable input,
recomputes every reported development metric, and creates descriptive error
analysis without fitting or tuning anything.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import tomllib
from typing import Mapping, Sequence

import numpy as np

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)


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
EXPECTED_ROLES = ("model_selection_source", "threshold_calibration_source")
PROTECTED_ROLES = (
    "normal_validation_source",
    "reserved_target_adaptation_normal",
    "final_source_test",
    "final_target_test",
)


@dataclass(frozen=True)
class BaselineEvaluationSpec:
    """Validated, repository-relative Day 13 reporting contract."""

    repository_root: Path
    config_path: Path
    report_id: str
    protocol_family: str
    clean_run_commit: str
    baseline_report_path: Path
    baseline_report_sha256: str
    score_csv_path: Path
    score_csv_sha256: str
    feature_cache_sha256: str
    maximum_false_positive_rate: float
    sections: tuple[str, ...]
    allowed_roles: tuple[str, ...]
    quantiles: tuple[float, ...]
    histogram_edges: tuple[float, ...]
    representative_errors_per_type_per_section: int
    numeric_tolerance: float
    report_json_path: Path
    metrics_csv_path: Path
    distributions_csv_path: Path
    representative_errors_csv_path: Path
    distribution_svg_path: Path


@dataclass(frozen=True)
class DevelopmentScore:
    """One recording-level score retained from the frozen clean run."""

    record_id: str
    section: str
    domain: str
    condition_label: str
    label: int
    split_role: str
    window_count: int
    score: float


@dataclass(frozen=True)
class BaselineEvaluationArtifacts:
    """Deterministic in-memory outputs ready to be written to the repository."""

    report: Mapping[str, object]
    metrics_csv: str
    distributions_csv: str
    representative_errors_csv: str
    distribution_svg: str


def _require_keys(mapping: Mapping[str, object], keys: set[str], name: str) -> None:
    missing = keys - set(mapping)
    extra = set(mapping) - keys
    if missing or extra:
        raise ValueError(
            f"{name} keys differ from schema; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )


def _repository_path(root: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{name} must be a non-empty repository-relative path")
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} escapes the repository") from error
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_baseline_evaluation_spec(
    config_path: Path, repository_root: Path
) -> BaselineEvaluationSpec:
    """Load and strictly validate the Day 13 analysis configuration."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _require_keys(
        payload,
        {"schema_version", "report_id", "protocol_family", "source", "analysis", "output", "scope"},
        "configuration",
    )
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported Day 13 report schema version")
    if payload["protocol_family"] != "source_only_domain_generalisation":
        raise ValueError("Day 13 must preserve the strict source-only protocol")

    source = payload["source"]
    analysis = payload["analysis"]
    output = payload["output"]
    scope = payload["scope"]
    if not all(isinstance(value, dict) for value in (source, analysis, output, scope)):
        raise ValueError("Day 13 configuration sections must be TOML tables")
    _require_keys(
        source,
        {
            "clean_run_commit",
            "baseline_report_path",
            "baseline_report_sha256",
            "score_csv_path",
            "score_csv_sha256",
            "feature_cache_sha256",
        },
        "source",
    )
    _require_keys(
        analysis,
        {
            "maximum_false_positive_rate",
            "comparison",
            "sections",
            "allowed_roles",
            "quantiles",
            "histogram_edges",
            "representative_errors_per_type_per_section",
            "numeric_tolerance",
        },
        "analysis",
    )
    _require_keys(
        output,
        {
            "report_json_path",
            "metrics_csv_path",
            "distributions_csv_path",
            "representative_errors_csv_path",
            "distribution_svg_path",
        },
        "output",
    )
    expected_scope = {
        "train_model": False,
        "fit_hyperparameters": False,
        "fit_threshold": False,
        "expand_candidate_grid": False,
        "load_audio": False,
        "load_feature_cache": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
    }
    if scope != expected_scope:
        raise ValueError("Day 13 scope must remain read-only and development-only")
    if analysis["comparison"] != "score_greater_than_or_equal":
        raise ValueError("Day 13 threshold comparison changed")
    maximum_fpr = float(analysis["maximum_false_positive_rate"])
    if maximum_fpr != 0.1:
        raise ValueError("Day 13 pAUC maximum FPR must remain 0.1")
    sections = tuple(str(value) for value in analysis["sections"])
    roles = tuple(str(value) for value in analysis["allowed_roles"])
    if sections != ("00", "01", "02"):
        raise ValueError("Day 13 sections changed from the frozen baseline")
    if roles != EXPECTED_ROLES:
        raise ValueError("Day 13 allowed roles differ from development score roles")
    quantiles = tuple(float(value) for value in analysis["quantiles"])
    if quantiles != (0.0, 0.25, 0.5, 0.75, 1.0):
        raise ValueError("Day 13 descriptive quantiles changed")
    histogram_edges = tuple(float(value) for value in analysis["histogram_edges"])
    if len(histogram_edges) < 3 or any(
        right <= left for left, right in zip(histogram_edges, histogram_edges[1:])
    ):
        raise ValueError("Day 13 histogram edges must be strictly increasing")
    representative_count = int(analysis["representative_errors_per_type_per_section"])
    if representative_count < 1 or representative_count > 10:
        raise ValueError("Representative error count must lie between 1 and 10")
    tolerance = float(analysis["numeric_tolerance"])
    if not (0.0 < tolerance <= 1e-9):
        raise ValueError("Numeric tolerance must be positive and at most 1e-9")
    commit = str(source["clean_run_commit"])
    hashes = (
        str(source["baseline_report_sha256"]),
        str(source["score_csv_sha256"]),
        str(source["feature_cache_sha256"]),
    )
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError("clean_run_commit must be a lowercase full Git hash")
    if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in hashes):
        raise ValueError("Day 13 artifact hashes must be lowercase SHA-256 values")

    return BaselineEvaluationSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        report_id=str(payload["report_id"]),
        protocol_family=str(payload["protocol_family"]),
        clean_run_commit=commit,
        baseline_report_path=_repository_path(repository_root, source["baseline_report_path"], "baseline_report_path"),
        baseline_report_sha256=hashes[0],
        score_csv_path=_repository_path(repository_root, source["score_csv_path"], "score_csv_path"),
        score_csv_sha256=hashes[1],
        feature_cache_sha256=hashes[2],
        maximum_false_positive_rate=maximum_fpr,
        sections=sections,
        allowed_roles=roles,
        quantiles=quantiles,
        histogram_edges=histogram_edges,
        representative_errors_per_type_per_section=representative_count,
        numeric_tolerance=tolerance,
        report_json_path=_repository_path(repository_root, output["report_json_path"], "report_json_path"),
        metrics_csv_path=_repository_path(repository_root, output["metrics_csv_path"], "metrics_csv_path"),
        distributions_csv_path=_repository_path(repository_root, output["distributions_csv_path"], "distributions_csv_path"),
        representative_errors_csv_path=_repository_path(repository_root, output["representative_errors_csv_path"], "representative_errors_csv_path"),
        distribution_svg_path=_repository_path(repository_root, output["distribution_svg_path"], "distribution_svg_path"),
    )


def load_development_scores(spec: BaselineEvaluationSpec) -> tuple[DevelopmentScore, ...]:
    """Load only the two approved source development roles."""

    if _sha256(spec.score_csv_path) != spec.score_csv_sha256:
        raise ValueError("Frozen development score CSV SHA-256 mismatch")
    with spec.score_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCORE_COLUMNS:
            raise ValueError("Development score columns differ from schema")
        raw_rows = list(reader)
    rows: list[DevelopmentScore] = []
    for raw in raw_rows:
        try:
            label = int(raw["label"])
            window_count = int(raw["window_count"])
            score = float(raw["score"])
        except (TypeError, ValueError) as error:
            raise ValueError("Development score row contains invalid numeric data") from error
        row = DevelopmentScore(
            record_id=raw["record_id"],
            section=raw["section"],
            domain=raw["domain"],
            condition_label=raw["condition_label"],
            label=label,
            split_role=raw["split_role"],
            window_count=window_count,
            score=score,
        )
        if row.section not in spec.sections:
            raise ValueError("Development score contains an unexpected section")
        if row.domain != "source":
            raise ValueError("Day 13 score analysis must remain source-only")
        if row.split_role not in spec.allowed_roles or row.split_role in PROTECTED_ROLES:
            raise ValueError("Development score contains a protected or unexpected role")
        expected_label = {"normal": 0, "anomaly": 1}.get(row.condition_label)
        if expected_label is None or row.label != expected_label:
            raise ValueError("Development score condition and label disagree")
        if row.window_count != 5:
            raise ValueError("Development score recording aggregation count changed")
        if not row.record_id or not math.isfinite(row.score):
            raise ValueError("Development score identity and value must be valid")
        rows.append(row)
    if len(rows) != 240 or len({row.record_id for row in rows}) != 240:
        raise ValueError("Day 13 expects 240 unique development recording scores")
    for role in spec.allowed_roles:
        role_rows = [row for row in rows if row.split_role == role]
        if len(role_rows) != 120:
            raise ValueError(f"Role {role} must contain 120 scores")
        for section in spec.sections:
            for condition in ("normal", "anomaly"):
                count = sum(
                    row.section == section and row.condition_label == condition
                    for row in role_rows
                )
                if count != 20:
                    raise ValueError("Day 13 score strata must contain 20 recordings")
    return tuple(rows)


def _auc_metrics(rows: Sequence[DevelopmentScore], maximum_fpr: float) -> dict[str, float]:
    labels = [row.label for row in rows]
    scores = [row.score for row in rows]
    pauc = partial_roc_auc_binary(labels, scores, maximum_fpr)
    return {
        "roc_auc": roc_auc_binary(labels, scores),
        "raw_pauc": float(pauc["raw_area"]),
        "standardized_pauc": float(pauc["standardized_area"]),
    }


def _group_metrics(
    rows: Sequence[DevelopmentScore], threshold: float, maximum_fpr: float
) -> dict[str, object]:
    return {
        **_auc_metrics(rows, maximum_fpr),
        "thresholded": threshold_metrics_binary(
            [row.label for row in rows], [row.score for row in rows], threshold
        ),
    }


def _distribution(
    rows: Sequence[DevelopmentScore],
    quantiles: Sequence[float],
    histogram_edges: Sequence[float],
) -> dict[str, object]:
    values = np.asarray([row.score for row in rows], dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot describe an empty score group")
    edges = np.asarray(histogram_edges, dtype=np.float64)
    if float(np.min(values)) < edges[0] or float(np.max(values)) > edges[-1]:
        raise ValueError("A score falls outside the frozen Day 13 histogram edges")
    counts, _ = np.histogram(values, bins=edges)
    quantile_values = np.quantile(values, quantiles, method="linear")
    return {
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "standard_deviation_ddof_0": float(np.std(values, ddof=0)),
        "quantiles": {
            f"{quantile:.2f}": float(value)
            for quantile, value in zip(quantiles, quantile_values, strict=True)
        },
        "histogram_edges": [float(value) for value in edges],
        "histogram_counts": [int(value) for value in counts],
    }


def _compare_tree(
    observed: object,
    expected: object,
    path: str,
    tolerance: float,
) -> int:
    """Compare a report subtree and return the number of reconciled leaves."""

    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            raise ValueError(f"Reconciliation type mismatch at {path}")
        count = 0
        for key, value in expected.items():
            if key not in observed:
                raise ValueError(f"Reconciliation field missing at {path}.{key}")
            count += _compare_tree(observed[key], value, f"{path}.{key}", tolerance)
        return count
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not isinstance(observed, (float, int)) or isinstance(observed, bool):
            raise ValueError(f"Reconciliation numeric type mismatch at {path}")
        if not math.isclose(float(observed), float(expected), rel_tol=0.0, abs_tol=tolerance):
            raise ValueError(
                f"Reconciliation mismatch at {path}: observed={observed}, expected={expected}"
            )
        return 1
    if observed != expected:
        raise ValueError(f"Reconciliation mismatch at {path}")
    return 1


def _csv_text(fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _metric_csv_rows(
    grouped: Mapping[str, Mapping[str, Mapping[str, object]]], threshold: float
) -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    for role in EXPECTED_ROLES:
        for group in ("overall", "00", "01", "02"):
            metrics = grouped[role][group]
            thresholded = metrics["thresholded"]
            confusion = thresholded["confusion_matrix"]
            rows.append(
                {
                    "split_role": role,
                    "section": group,
                    "domain": "source",
                    "normal_count": confusion["true_negative"] + confusion["false_positive"],
                    "anomaly_count": confusion["false_negative"] + confusion["true_positive"],
                    "roc_auc": f"{float(metrics['roc_auc']):.17g}",
                    "raw_pauc_at_0_1": f"{float(metrics['raw_pauc']):.17g}",
                    "standardized_pauc_at_0_1": f"{float(metrics['standardized_pauc']):.17g}",
                    "threshold": f"{threshold:.17g}",
                    "true_negative": confusion["true_negative"],
                    "false_positive": confusion["false_positive"],
                    "false_negative": confusion["false_negative"],
                    "true_positive": confusion["true_positive"],
                    "precision": "" if thresholded["precision"] is None else f"{float(thresholded['precision']):.17g}",
                    "recall": "" if thresholded["recall"] is None else f"{float(thresholded['recall']):.17g}",
                    "f1": "" if thresholded["f1"] is None else f"{float(thresholded['f1']):.17g}",
                    "false_positive_rate": f"{float(thresholded['false_positive_rate']):.17g}",
                    "accuracy_non_headline": f"{float(thresholded['accuracy_non_headline']):.17g}",
                    "interpretation_warning": (
                        "hyperparameter-selection evidence; not an unbiased estimate"
                        if role == "model_selection_source"
                        else "threshold-fit diagnostic evidence; not final performance"
                    ),
                }
            )
    return tuple(rows)


def _representative_errors(
    rows: Sequence[DevelopmentScore], threshold: float, count: int
) -> tuple[tuple[dict[str, object], ...], dict[str, dict[str, int]]]:
    calibration = [row for row in rows if row.split_role == "threshold_calibration_source"]
    representatives: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    for section in ("00", "01", "02"):
        section_rows = [row for row in calibration if row.section == section]
        false_positives = sorted(
            (
                row
                for row in section_rows
                if row.label == 0 and row.score >= threshold
            ),
            key=lambda row: (-row.score, row.record_id),
        )
        false_negatives = sorted(
            (
                row
                for row in section_rows
                if row.label == 1 and row.score < threshold
            ),
            key=lambda row: (row.score, row.record_id),
        )
        counts[section] = {
            "false_positive": len(false_positives),
            "false_negative": len(false_negatives),
        }
        for error_type, candidates in (
            ("false_positive", false_positives),
            ("false_negative", false_negatives),
        ):
            for rank, row in enumerate(candidates[:count], start=1):
                representatives.append(
                    {
                        "error_type": error_type,
                        "section": section,
                        "rank_within_section_and_type": rank,
                        "record_id": row.record_id,
                        "condition_label": row.condition_label,
                        "score": f"{row.score:.17g}",
                        "threshold": f"{threshold:.17g}",
                        "absolute_threshold_margin": f"{abs(row.score - threshold):.17g}",
                        "selection_rule": (
                            "highest_score_false_positive"
                            if error_type == "false_positive"
                            else "lowest_score_false_negative"
                        ),
                    }
                )
    return tuple(representatives), counts


def _distribution_svg(
    distributions: Mapping[str, Mapping[str, Mapping[str, Mapping[str, object]]]],
    threshold: float,
    edges: Sequence[float],
) -> str:
    width, height = 1260, 690
    panel_width, panel_height = 380, 255
    left_positions = (70, 460, 850)
    top_positions = (80, 390)
    x_min, x_max = float(edges[0]), float(edges[-1])
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#1f2937}.title{font-size:22px;font-weight:700}.label{font-size:13px}.small{font-size:11px}</style>',
        '<text x="40" y="34" class="title">Day 13 development score distributions (descriptive only)</text>',
        '<rect x="790" y="17" width="13" height="13" fill="#2563eb" opacity="0.70"/><text x="809" y="28" class="label">normal</text>',
        '<rect x="875" y="17" width="13" height="13" fill="#f97316" opacity="0.62"/><text x="894" y="28" class="label">anomaly</text>',
        '<line x1="985" y1="17" x2="985" y2="32" stroke="#dc2626" stroke-width="2"/><text x="993" y="28" class="label">frozen threshold</text>',
    ]
    for row_index, role in enumerate(EXPECTED_ROLES):
        role_title = "model selection" if role == "model_selection_source" else "threshold calibration"
        for column_index, section in enumerate(("00", "01", "02")):
            left = left_positions[column_index]
            top = top_positions[row_index]
            plot_left, plot_top = left + 42, top + 32
            plot_width, plot_height = panel_width - 58, panel_height - 68
            normal = distributions[role][section]["normal"]["histogram_counts"]
            anomaly = distributions[role][section]["anomaly"]["histogram_counts"]
            maximum_count = max(1, max(normal), max(anomaly))
            bin_width = plot_width / len(normal)
            parts.extend(
                [
                    f'<text x="{left}" y="{top + 14}" class="label" font-weight="700">{role_title} · section {section}</text>',
                    f'<rect x="{plot_left}" y="{plot_top}" width="{plot_width}" height="{plot_height}" fill="#f8fafc" stroke="#cbd5e1"/>',
                ]
            )
            for bin_index, (normal_count, anomaly_count) in enumerate(zip(normal, anomaly, strict=True)):
                x = plot_left + bin_index * bin_width
                normal_height = plot_height * normal_count / maximum_count
                anomaly_height = plot_height * anomaly_count / maximum_count
                parts.append(
                    f'<rect x="{x + 0.5:.2f}" y="{plot_top + plot_height - normal_height:.2f}" width="{max(0.5, bin_width / 2 - 1):.2f}" height="{normal_height:.2f}" fill="#2563eb" opacity="0.70"/>'
                )
                parts.append(
                    f'<rect x="{x + bin_width / 2:.2f}" y="{plot_top + plot_height - anomaly_height:.2f}" width="{max(0.5, bin_width / 2 - 1):.2f}" height="{anomaly_height:.2f}" fill="#f97316" opacity="0.62"/>'
                )
            threshold_x = plot_left + (threshold - x_min) / (x_max - x_min) * plot_width
            parts.extend(
                [
                    f'<line x1="{threshold_x:.2f}" y1="{plot_top}" x2="{threshold_x:.2f}" y2="{plot_top + plot_height}" stroke="#dc2626" stroke-width="2"/>',
                    f'<text x="{plot_left}" y="{plot_top + plot_height + 18}" class="small">{x_min:g}</text>',
                    f'<text x="{plot_left + plot_width - 18}" y="{plot_top + plot_height + 18}" class="small">{x_max:g}</text>',
                    f'<text x="{plot_left - 24}" y="{plot_top + 10}" class="small">{maximum_count}</text>',
                    f'<text x="{plot_left - 8}" y="{plot_top + plot_height + 4}" class="small">0</text>',
                ]
            )
    parts.extend(
        [
            '<text x="40" y="674" class="small">Scores are recording-level; higher is more anomalous. These roles selected hyperparameters/fitted the threshold and are not final-test estimates.</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def build_baseline_evaluation(
    spec: BaselineEvaluationSpec,
) -> BaselineEvaluationArtifacts:
    """Reconcile the clean run and build deterministic Day 13 evidence."""

    if _sha256(spec.baseline_report_path) != spec.baseline_report_sha256:
        raise ValueError("Clean baseline report SHA-256 mismatch")
    baseline = json.loads(spec.baseline_report_path.read_text(encoding="utf-8"))
    builder = baseline["builder"]
    if baseline["run_status"] != "clean_development_result":
        raise ValueError("Day 13 requires a clean committed development run")
    if builder["git_commit"] != spec.clean_run_commit or builder["working_tree_clean"] is not True:
        raise ValueError("Clean-run Git provenance does not match Day 13 configuration")
    if baseline["data"]["score_csv_sha256"] != spec.score_csv_sha256:
        raise ValueError("Clean report and configured score SHA-256 disagree")
    if baseline["data"]["feature_cache_sha256"] != spec.feature_cache_sha256:
        raise ValueError("Clean report and configured feature-cache SHA-256 disagree")
    required_false_scope = (
        "normal_validation_accessed",
        "target_adaptation_accessed",
        "final_source_test_accessed",
        "final_target_test_accessed",
        "final_metrics_calculated",
    )
    if any(baseline["scope_guard"][name] is not False for name in required_false_scope):
        raise ValueError("Clean baseline report records prohibited data access")

    scores = load_development_scores(spec)
    calibration_normal = tuple(
        ScoreRecord(
            record_id=row.record_id,
            fixture_partition="threshold_calibration",
            domain=row.domain,
            section=row.section,
            condition_label=row.condition_label,
            label=row.label,
            score=row.score,
            data_role=row.split_role,
        )
        for row in scores
        if row.split_role == "threshold_calibration_source" and row.label == 0
    )
    independent_threshold = fit_conservative_normal_threshold(
        calibration_normal, spec.maximum_false_positive_rate
    )
    threshold = float(independent_threshold["threshold"])
    reconciled_values = _compare_tree(
        baseline["development_results"]["threshold_calibration"]["threshold_fit_normal_only"],
        independent_threshold,
        "threshold_fit_normal_only",
        spec.numeric_tolerance,
    )

    grouped: dict[str, dict[str, dict[str, object]]] = {}
    distributions: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for role in spec.allowed_roles:
        role_rows = [row for row in scores if row.split_role == role]
        grouped[role] = {}
        distributions[role] = {}
        for group in ("overall", *spec.sections):
            group_rows = role_rows if group == "overall" else [row for row in role_rows if row.section == group]
            grouped[role][group] = _group_metrics(
                group_rows, threshold, spec.maximum_false_positive_rate
            )
            distributions[role][group] = {}
            for condition in ("normal", "anomaly"):
                condition_rows = [row for row in group_rows if row.condition_label == condition]
                distributions[role][group][condition] = _distribution(
                    condition_rows, spec.quantiles, spec.histogram_edges
                )

    selection_recomputed = {
        "overall_descriptive": {
            key: grouped["model_selection_source"]["overall"][key]
            for key in ("roc_auc", "raw_pauc", "standardized_pauc")
        },
        "section_metrics": {
            section: {
                key: grouped["model_selection_source"][section][key]
                for key in ("roc_auc", "raw_pauc", "standardized_pauc")
            }
            for section in spec.sections
        },
        "macro_section_roc_auc": float(
            np.mean([grouped["model_selection_source"][section]["roc_auc"] for section in spec.sections])
        ),
        "macro_section_standardized_pauc": float(
            np.mean([grouped["model_selection_source"][section]["standardized_pauc"] for section in spec.sections])
        ),
    }
    selection_reported = baseline["development_results"]["model_selection"]["selected_candidate_metrics"]
    reconciled_values += _compare_tree(
        selection_reported, selection_recomputed, "model_selection", spec.numeric_tolerance
    )
    calibration_recomputed = {
        "overall": grouped["threshold_calibration_source"]["overall"],
        "sections": {
            section: grouped["threshold_calibration_source"][section]
            for section in spec.sections
        },
    }
    calibration_reported = baseline["development_results"]["threshold_calibration"]["metrics"]
    reconciled_values += _compare_tree(
        calibration_reported,
        calibration_recomputed,
        "threshold_calibration",
        spec.numeric_tolerance,
    )

    representatives, error_counts = _representative_errors(
        scores, threshold, spec.representative_errors_per_type_per_section
    )
    metric_rows = _metric_csv_rows(grouped, threshold)
    metrics_csv = _csv_text(
        (
            "split_role", "section", "domain", "normal_count", "anomaly_count",
            "roc_auc", "raw_pauc_at_0_1", "standardized_pauc_at_0_1", "threshold",
            "true_negative", "false_positive", "false_negative", "true_positive",
            "precision", "recall", "f1", "false_positive_rate",
            "accuracy_non_headline", "interpretation_warning",
        ),
        metric_rows,
    )
    distribution_rows: list[dict[str, object]] = []
    for role in spec.allowed_roles:
        for group in ("overall", *spec.sections):
            for condition in ("normal", "anomaly"):
                value = distributions[role][group][condition]
                distribution_rows.append(
                    {
                        "split_role": role,
                        "section": group,
                        "domain": "source",
                        "condition_label": condition,
                        "count": value["count"],
                        "minimum": f"{float(value['minimum']):.17g}",
                        "q25": f"{float(value['quantiles']['0.25']):.17g}",
                        "median": f"{float(value['quantiles']['0.50']):.17g}",
                        "q75": f"{float(value['quantiles']['0.75']):.17g}",
                        "maximum": f"{float(value['maximum']):.17g}",
                        "mean": f"{float(value['mean']):.17g}",
                        "standard_deviation_ddof_0": f"{float(value['standard_deviation_ddof_0']):.17g}",
                        "histogram_edges": ";".join(f"{edge:g}" for edge in value["histogram_edges"]),
                        "histogram_counts": ";".join(str(count) for count in value["histogram_counts"]),
                    }
                )
    distributions_csv = _csv_text(
        (
            "split_role", "section", "domain", "condition_label", "count",
            "minimum", "q25", "median", "q75", "maximum", "mean",
            "standard_deviation_ddof_0", "histogram_edges", "histogram_counts",
        ),
        distribution_rows,
    )
    representative_errors_csv = _csv_text(
        (
            "error_type", "section", "rank_within_section_and_type", "record_id",
            "condition_label", "score", "threshold", "absolute_threshold_margin",
            "selection_rule",
        ),
        representatives,
    )
    distribution_svg = _distribution_svg(
        distributions, threshold, spec.histogram_edges
    )
    artifacts = {
        "section_metrics_csv": {
            "path": str(spec.metrics_csv_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "sha256": hashlib.sha256(metrics_csv.encode("utf-8")).hexdigest(),
        },
        "score_distributions_csv": {
            "path": str(spec.distributions_csv_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "sha256": hashlib.sha256(distributions_csv.encode("utf-8")).hexdigest(),
        },
        "representative_errors_csv": {
            "path": str(spec.representative_errors_csv_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "sha256": hashlib.sha256(representative_errors_csv.encode("utf-8")).hexdigest(),
        },
        "score_distribution_svg": {
            "path": str(spec.distribution_svg_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "sha256": hashlib.sha256(distribution_svg.encode("utf-8")).hexdigest(),
        },
    }
    selection = grouped["model_selection_source"]
    calibration = grouped["threshold_calibration_source"]
    report = {
        "schema_version": 1,
        "evidence_type": "independent_development_baseline_evaluation",
        "report_id": spec.report_id,
        "question": "Does the frozen handcrafted OCSVM provide convincing development evidence of acoustic anomaly discrimination?",
        "source": {
            "protocol_family": spec.protocol_family,
            "clean_run_commit": spec.clean_run_commit,
            "clean_run_status": baseline["run_status"],
            "clean_run_working_tree_clean": builder["working_tree_clean"],
            "baseline_report_path": str(spec.baseline_report_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "baseline_report_sha256": spec.baseline_report_sha256,
            "score_csv_path": str(spec.score_csv_path.relative_to(spec.repository_root)).replace("\\", "/"),
            "score_csv_sha256": spec.score_csv_sha256,
            "feature_cache_sha256": spec.feature_cache_sha256,
            "score_row_count": len(scores),
            "roles": list(spec.allowed_roles),
            "domain": "source",
        },
        "method": {
            "analysis_only": True,
            "threshold": threshold,
            "threshold_origin": "normal rows of threshold_calibration_source; independently refitted only to reconcile the already frozen value",
            "maximum_false_positive_rate": spec.maximum_false_positive_rate,
            "score_direction": "higher_is_more_anomalous",
            "section_aggregation": "three-section macro for the model-selection summary; section cells retained",
            "representative_error_selection": "per section: highest-score false positives and lowest-score false negatives",
        },
        "reconciliation": {
            "status": "pass",
            "independent_values_checked": reconciled_values,
            "numeric_tolerance": spec.numeric_tolerance,
            "clean_report_hash_verified": True,
            "score_hash_verified": True,
            "threshold_refit_from_normal_calibration_only": True,
            "source_report_static_limitation_note": "The clean source report retains a legacy static dirty-run sentence in known_limitations; run_status and builder provenance are the authoritative clean-run fields.",
        },
        "development_results": {
            "model_selection": {
                "warning": "hyperparameters were selected on these recordings; this is not an unbiased performance estimate",
                "macro_section_roc_auc": selection_recomputed["macro_section_roc_auc"],
                "macro_section_standardized_pauc_at_0_1": selection_recomputed["macro_section_standardized_pauc"],
                "overall_descriptive": selection["overall"],
                "sections": {section: selection[section] for section in spec.sections},
            },
            "threshold_calibration": {
                "warning": "the threshold was fitted on normal rows from this role; these diagnostics are not final performance",
                "overall": calibration["overall"],
                "sections": {section: calibration[section] for section in spec.sections},
            },
            "target_domain": {
                "status": "not_calculated",
                "reason": "strict target evaluation recordings remain protected final test",
            },
        },
        "score_distributions": distributions,
        "error_analysis": {
            "role": "threshold_calibration_source",
            "counts_by_section": error_counts,
            "total_false_positive": sum(value["false_positive"] for value in error_counts.values()),
            "total_false_negative": sum(value["false_negative"] for value in error_counts.values()),
            "representative_count": len(representatives),
            "interpretation": "The fixed threshold misses most calibration anomalies and section 02 shows reversed score tendency; inspect representation and domain/section effects prospectively rather than tuning on these errors.",
        },
        "conclusion": {
            "result_classification": "weak_development_baseline_not_effectiveness_evidence",
            "answer": "No. The frozen development evidence does not support a claim that this OCSVM is an effective anomaly detector.",
            "evidence": [
                "model-selection macro section ROC-AUC is 0.5925 on the role used to select hyperparameters",
                "threshold-calibration descriptive ROC-AUC is approximately 0.5506",
                "the normal-only threshold produces 6 false positives and 48 false negatives among 120 calibration recordings",
                "target-domain and final-test performance remain unknown",
            ],
            "permitted_claim": "The normal-only classical baseline pipeline is reproducible and leakage-guarded; its present development discrimination is weak.",
            "prohibited_claims": [
                "effective fault detection",
                "fault diagnosis",
                "domain generalisation",
                "noise robustness",
                "target-domain performance",
                "final benchmark performance",
            ],
            "candidate_grid_expanded_after_results": False,
            "negative_result_retained": True,
        },
        "artifacts": artifacts,
        "scope_guard": {
            "score_table_only": True,
            "audio_loaded": False,
            "feature_cache_loaded": False,
            "model_trained": False,
            "hyperparameters_fitted": False,
            "threshold_policy_changed": False,
            "candidate_grid_expanded": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "final_metrics_calculated": False,
        },
        "known_limitations": [
            "both reported roles participated in model selection or threshold fitting",
            "only one deterministic model run is available",
            "no confidence interval or multiple-seed estimate is claimed",
            "the representative errors are score-table cases, not verified physical fault explanations",
            "target and final-source performance are intentionally unknown",
        ],
    }
    return BaselineEvaluationArtifacts(
        report=report,
        metrics_csv=metrics_csv,
        distributions_csv=distributions_csv,
        representative_errors_csv=representative_errors_csv,
        distribution_svg=distribution_svg,
    )


def write_baseline_evaluation(
    spec: BaselineEvaluationSpec, artifacts: BaselineEvaluationArtifacts
) -> None:
    """Write deterministic curated Day 13 evidence files."""

    text_outputs = (
        (spec.metrics_csv_path, artifacts.metrics_csv),
        (spec.distributions_csv_path, artifacts.distributions_csv),
        (spec.representative_errors_csv_path, artifacts.representative_errors_csv),
        (spec.distribution_svg_path, artifacts.distribution_svg),
        (
            spec.report_json_path,
            json.dumps(artifacts.report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        ),
    )
    for path, text in text_outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
