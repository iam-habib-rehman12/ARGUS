"""Recording-level temporal window aggregation and Group D/E ablation engine.

Implements PSD §21 (Experiment Group E: Temporal Window Aggregation Ablation):
Given K analysis windows (default K=5 x 2.0s windows per 10.0s recording), reduces
window-level anomaly scores {s_{i,1}, ..., s_{i,K}} to a single recording-level
decision score S_i under controlled aggregation rules:

- `mean`: arithmetic average across all windows (baseline default).
- `max`: maximum window score (captures short-duration impulsive / transient faults).
- `top_2_mean`: average of the 2 highest-scoring windows per recording.
- `top_3_mean`: average of the 3 highest-scoring windows per recording.
- `percentile_80`: 80th percentile across the K window scores.
- `trimmed_mean`: interior mean after dropping the single minimum and maximum window
  (when K >= 3), providing robustness against a single transient noise spike.

All functions enforce the Zero-Leakage Data Governance Protocol (§14, §15):
protected holdout roles (`normal_validation_source`, `reserved_target_adaptation_normal`,
`final_source_test`, `final_target_test`) are unconditionally rejected.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.evaluation.score_standardization import (
    CALIBRATION_FIT_SCORE_ROLE,
    FIT_SCORE_ROLE,
    PERMITTED_STANDARDIZER_FIT_ROLES,
    PROTECTED_HOLD_OUT_ROLES,
    ScoreStandardizationLeakageError,
    fit_section_score_standardizer,
    standardize_scores,
)


SUPPORTED_AGGREGATION_METHODS: tuple[str, ...] = (
    "mean",
    "max",
    "top_2_mean",
    "top_3_mean",
    "percentile_80",
    "percentile_90",
    "trimmed_mean",
)

SUPPORTED_STANDARDIZATION_MODES: tuple[str, ...] = (
    "none",
    "zscore",
    "iqr",
)

WINDOW_SCORE_COLUMNS: tuple[str, ...] = (
    "method_id",
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "split_role",
    "parent_file_sha256",
    "window_count",
    "window_0_score",
    "window_1_score",
    "window_2_score",
    "window_3_score",
    "window_4_score",
    "score",
)


@dataclass(frozen=True)
class AggregationAblationCell:
    """Single cell in the Group D (standardization) x Group E (aggregation) matrix."""

    aggregation_method: str
    standardization_mode: str
    split_role: str
    section: str
    threshold: float
    roc_auc: float
    standardized_pauc_at_0_1: float
    recall: float
    precision: float
    f1: float
    false_positive_rate: float
    standardizer_fit_role: str = FIT_SCORE_ROLE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reduce_window_scores(
    window_scores: Sequence[float] | np.ndarray,
    method: str = "mean",
) -> float:
    """Reduce a 1D sequence of finite window anomaly scores into a recording score."""
    if method not in SUPPORTED_AGGREGATION_METHODS:
        raise ValueError(
            f"Unsupported temporal aggregation method {method!r}; "
            f"expected one of {SUPPORTED_AGGREGATION_METHODS}"
        )
    arr = np.asarray(window_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("window_scores must be a non-empty 1D array or sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("window_scores contains non-finite values")

    if method == "mean":
        return float(np.mean(arr, dtype=np.float64))
    if method == "max":
        return float(np.max(arr))
    if method == "top_2_mean":
        k = min(2, arr.size)
        sorted_desc = np.sort(arr)[::-1]
        return float(np.mean(sorted_desc[:k], dtype=np.float64))
    if method == "top_3_mean":
        k = min(3, arr.size)
        sorted_desc = np.sort(arr)[::-1]
        return float(np.mean(sorted_desc[:k], dtype=np.float64))
    if method == "percentile_80":
        return float(np.percentile(arr, 80.0))
    if method == "percentile_90":
        return float(np.percentile(arr, 90.0))
    if method == "trimmed_mean":
        if arr.size < 3:
            return float(np.mean(arr, dtype=np.float64))
        sorted_asc = np.sort(arr)
        return float(np.mean(sorted_asc[1:-1], dtype=np.float64))
    raise AssertionError(f"Unhandled method: {method}")


def aggregate_windows_to_recordings(
    lineage_rows: Sequence[Mapping[str, str]],
    window_indices: np.ndarray,
    window_scores: np.ndarray,
    *,
    method: str = "mean",
    method_id: str = "compact_cnn_b5",
    expected_windows_per_recording: int | None = 5,
) -> tuple[tuple[dict[str, object], ...], tuple[ScoreRecord, ...]]:
    """Aggregate window-level anomaly scores to recording-level ScoreRecords.

    Enforces strict window index completeness (`0..K-1`), metadata consistency across
    sibling windows of the same recording, and zero access to protected holdout roles.
    """
    if method not in SUPPORTED_AGGREGATION_METHODS:
        raise ValueError(
            f"Unsupported temporal aggregation method {method!r}; "
            f"expected one of {SUPPORTED_AGGREGATION_METHODS}"
        )
    indices = np.asarray(window_indices, dtype=np.int64)
    scores = np.asarray(window_scores, dtype=np.float64)
    if indices.ndim != 1 or scores.ndim != 1 or indices.shape != scores.shape:
        raise ValueError("window_indices and window_scores must be 1D arrays of equal length")
    if indices.size == 0:
        raise ValueError("Cannot aggregate empty window arrays")
    if not np.all(np.isfinite(scores)):
        raise ValueError("window_scores contains non-finite values")

    grouped: dict[str, list[tuple[int, Mapping[str, str], float]]] = defaultdict(list)
    for row_index, score in zip(indices.tolist(), scores.tolist(), strict=True):
        row = lineage_rows[int(row_index)]
        role = str(row["inherited_split_role"])
        if role in PROTECTED_HOLD_OUT_ROLES:
            raise ScoreStandardizationLeakageError(
                f"Forbidden protected split role {role!r} encountered during temporal "
                f"window aggregation on recording {row.get('parent_file_id')!r}."
            )
        grouped[str(row["parent_file_id"])].append(
            (int(row["window_index"]), row, float(score))
        )

    csv_rows: list[dict[str, object]] = []
    score_records: list[ScoreRecord] = []
    for record_id in sorted(grouped):
        entries = sorted(grouped[record_id], key=lambda item: item[0])
        if expected_windows_per_recording is not None:
            expected_indices = list(range(expected_windows_per_recording))
            if [item[0] for item in entries] != expected_indices:
                raise ValueError(
                    f"Recording {record_id} does not have complete ordered windows "
                    f"0..{expected_windows_per_recording - 1}"
                )
        first = entries[0][1]
        identity = (
            first["section"],
            first["domain"],
            first["condition_label"],
            first["label"],
            first["inherited_split_role"],
            first["parent_file_sha256"],
            first["parent_recording_lineage"],
            first["inherited_access_class"],
        )
        for _, row, _ in entries[1:]:
            candidate = (
                row["section"],
                row["domain"],
                row["condition_label"],
                row["label"],
                row["inherited_split_role"],
                row["parent_file_sha256"],
                row["parent_recording_lineage"],
                row["inherited_access_class"],
            )
            if candidate != identity:
                raise ValueError(f"Window metadata mismatch inside recording {record_id}")

        ordered_window_scores = [item[2] for item in entries]
        recording_score = reduce_window_scores(ordered_window_scores, method=method)
        if not math.isfinite(recording_score):
            raise ValueError(f"Non-finite aggregated score for {record_id}")

        label = int(first["label"])
        csv_rows.append(
            {
                "method_id": f"{method_id}__{method}",
                "record_id": record_id,
                "section": first["section"],
                "domain": first["domain"],
                "condition_label": first["condition_label"],
                "label": label,
                "split_role": first["inherited_split_role"],
                "parent_file_sha256": first["parent_file_sha256"],
                "parent_recording_lineage": first["parent_recording_lineage"],
                "inherited_access_class": first["inherited_access_class"],
                "window_count": len(entries),
                "aggregation_method": method,
                "score": f"{recording_score:.12f}",
            }
        )
        partition_map = {
            "threshold_calibration_source": "threshold_calibration",
            "model_selection_source": "model_selection",
            "model_train_source_normal": "model_train",
        }
        score_records.append(
            ScoreRecord(
                record_id=record_id,
                fixture_partition=partition_map.get(
                    first["inherited_split_role"], first["inherited_split_role"]
                ),
                domain=first["domain"],
                section=first["section"],
                condition_label=first["condition_label"],
                label=label,
                score=recording_score,
                data_role=first["inherited_split_role"],
            )
        )
    return tuple(csv_rows), tuple(score_records)


def build_recording_window_score_rows(
    lineage_rows: Sequence[Mapping[str, str]],
    window_indices: np.ndarray,
    window_scores: np.ndarray,
    *,
    method_id: str = "compact_cnn_b5",
    expected_windows_per_recording: int = 5,
) -> tuple[dict[str, object], ...]:
    """Build recording-level rows retaining all K ordered window scores (`window_0_score`..`window_{K-1}_score`).

    Resolves Blocker BLK-001 and BLK-002 by exporting both the K individual window scores
    and their arithmetic mean (`score`) while enforcing strict window ordering (`0..K-1`)
    and rejecting protected holdout roles.
    """
    if expected_windows_per_recording <= 0:
        raise ValueError("expected_windows_per_recording must be positive")
    indices = np.asarray(window_indices, dtype=np.int64)
    scores = np.asarray(window_scores, dtype=np.float64)
    if indices.ndim != 1 or scores.ndim != 1 or indices.shape != scores.shape:
        raise ValueError("window_indices and window_scores must be 1D arrays of equal length")
    if indices.size == 0:
        raise ValueError("Cannot build window score rows from empty arrays")
    if not np.all(np.isfinite(scores)):
        raise ValueError("window_scores contains non-finite values")

    grouped: dict[str, list[tuple[int, Mapping[str, str], float]]] = defaultdict(list)
    for row_index, score in zip(indices.tolist(), scores.tolist(), strict=True):
        row = lineage_rows[int(row_index)]
        role = str(row["inherited_split_role"])
        if role in PROTECTED_HOLD_OUT_ROLES:
            raise ScoreStandardizationLeakageError(
                f"Forbidden protected split role {role!r} encountered during window score "
                f"export on recording {row.get('parent_file_id')!r}."
            )
        grouped[str(row["parent_file_id"])].append(
            (int(row["window_index"]), row, float(score))
        )

    rows: list[dict[str, object]] = []
    expected_indices = list(range(expected_windows_per_recording))
    for record_id in sorted(grouped):
        entries = sorted(grouped[record_id], key=lambda item: item[0])
        if [item[0] for item in entries] != expected_indices:
            raise ValueError(
                f"Recording {record_id} does not have complete ordered windows "
                f"0..{expected_windows_per_recording - 1}"
            )
        first = entries[0][1]
        ordered_scores = [item[2] for item in entries]
        mean_score = float(np.mean(ordered_scores, dtype=np.float64))
        row_dict: dict[str, object] = {
            "method_id": method_id,
            "record_id": record_id,
            "section": first["section"],
            "domain": first["domain"],
            "condition_label": first["condition_label"],
            "label": int(first["label"]),
            "split_role": first["inherited_split_role"],
            "parent_file_sha256": first["parent_file_sha256"],
            "window_count": expected_windows_per_recording,
        }
        for w_idx, w_score in enumerate(ordered_scores):
            row_dict[f"window_{w_idx}_score"] = w_score
        row_dict["score"] = mean_score
        rows.append(row_dict)

    return tuple(
        sorted(rows, key=lambda r: (str(r["split_role"]), str(r["section"]), str(r["record_id"])))
    )


def evaluate_scoring_and_aggregation_grid(
    lineage_rows: Sequence[Mapping[str, str]],
    training_indices: np.ndarray,
    training_window_scores: np.ndarray,
    scoring_indices: np.ndarray,
    scoring_window_scores: np.ndarray,
    *,
    aggregation_methods: Sequence[str] = SUPPORTED_AGGREGATION_METHODS,
    standardization_modes: Sequence[str] = SUPPORTED_STANDARDIZATION_MODES,
    standardizer_fit_role: str = FIT_SCORE_ROLE,
    maximum_normal_false_positive_rate: float = 0.10,
    maximum_pauc_false_positive_rate: float = 0.10,
    expected_windows_per_recording: int | None = 5,
) -> tuple[AggregationAblationCell, ...]:
    """Evaluate the full Group D (standardization) x Group E (aggregation) matrix.

    For each `aggregation_method` and `standardization_mode`:
    1. Aggregates `model_train_source_normal` window scores using `aggregation_method`.
    2. Aggregates `model_selection_source` and `threshold_calibration_source` window scores
       using the exact same `aggregation_method`.
    3. If `standardization_mode` is `'zscore'` or `'iqr'`, fits `SectionScoreStandardizer`
       strictly on the normal recording scores of `standardizer_fit_role` (`model_train_source_normal`
       by default per ADR-001 Option A, or `threshold_calibration_source` per ADR-001 Option B)
       and transforms calibration and selection recording scores without leakage.
    4. Fits the conservative normal threshold strictly on `threshold_calibration_source`
       normal recordings (`maximum_normal_false_positive_rate = 0.10`).
    5. Computes overall and per-section (`00`, `01`, `02`) ROC-AUC, pAUC@0.1, Recall,
       Precision, F1, and FPR on both `model_selection_source` and `threshold_calibration_source`.
    """
    if standardizer_fit_role not in PERMITTED_STANDARDIZER_FIT_ROLES:
        raise ScoreStandardizationLeakageError(
            f"Unsupported standardizer_fit_role {standardizer_fit_role!r}; "
            f"expected one of {sorted(PERMITTED_STANDARDIZER_FIT_ROLES)}"
        )
    cells: list[AggregationAblationCell] = []
    for agg_method in aggregation_methods:
        _, train_records = aggregate_windows_to_recordings(
            lineage_rows,
            training_indices,
            training_window_scores,
            method=agg_method,
            expected_windows_per_recording=expected_windows_per_recording,
        )
        if any(rec.data_role != FIT_SCORE_ROLE or rec.label != 0 for rec in train_records):
            raise ScoreStandardizationLeakageError(
                "training_indices must contain strictly model_train_source_normal normal rows"
            )
        _, eval_records = aggregate_windows_to_recordings(
            lineage_rows,
            scoring_indices,
            scoring_window_scores,
            method=agg_method,
            expected_windows_per_recording=expected_windows_per_recording,
        )

        for std_mode in standardization_modes:
            if std_mode not in SUPPORTED_STANDARDIZATION_MODES:
                raise ValueError(f"Unsupported standardization mode: {std_mode!r}")
            if std_mode == "none":
                active_eval_records = eval_records
                active_fit_role = "none"
            else:
                if standardizer_fit_role == FIT_SCORE_ROLE:
                    fit_pool = train_records
                else:
                    fit_pool = tuple(
                        rec
                        for rec in eval_records
                        if rec.data_role == CALIBRATION_FIT_SCORE_ROLE and rec.label == 0
                    )
                standardizer = fit_section_score_standardizer(
                    fit_pool, method=std_mode, fit_role=standardizer_fit_role
                )
                active_eval_records = tuple(
                    standardize_scores(eval_records, standardizer)
                )
                active_fit_role = standardizer_fit_role

            calibration_normals = [
                rec
                for rec in active_eval_records
                if rec.data_role == "threshold_calibration_source" and rec.label == 0
            ]
            threshold_result = fit_conservative_normal_threshold(
                calibration_normals,
                maximum_normal_false_positive_rate=maximum_normal_false_positive_rate,
            )
            threshold = float(threshold_result["threshold"])

            for role in ("model_selection_source", "threshold_calibration_source"):
                role_records = [rec for rec in active_eval_records if rec.data_role == role]
                sections = sorted({rec.section for rec in role_records})
                for scope_section in ["overall", *sections]:
                    subset = (
                        role_records
                        if scope_section == "overall"
                        else [rec for rec in role_records if rec.section == scope_section]
                    )
                    labels = [rec.label for rec in subset]
                    scores = [rec.score for rec in subset]
                    roc_auc = float(roc_auc_binary(labels, scores))
                    pauc_dict = partial_roc_auc_binary(
                        labels,
                        scores,
                        maximum_false_positive_rate=maximum_pauc_false_positive_rate,
                    )
                    pauc = float(pauc_dict["standardized_area"])
                    thresh_metrics = threshold_metrics_binary(
                        labels, scores, threshold=threshold
                    )
                    cells.append(
                        AggregationAblationCell(
                            aggregation_method=agg_method,
                            standardization_mode=std_mode,
                            split_role=role,
                            section=scope_section,
                            threshold=threshold,
                            roc_auc=roc_auc,
                            standardized_pauc_at_0_1=pauc,
                            recall=float(thresh_metrics["recall"] or 0.0),
                            precision=float(thresh_metrics["precision"] or 0.0),
                            f1=float(thresh_metrics["f1"] or 0.0),
                            false_positive_rate=float(
                                thresh_metrics["false_positive_rate"] or 0.0
                            ),
                            standardizer_fit_role=active_fit_role,
                        )
                    )
    return tuple(cells)
