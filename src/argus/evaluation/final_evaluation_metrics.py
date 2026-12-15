"""Metric aggregation for the single-shot final evaluation.

Pure computation over already-scored recording vectors. No data access, no
scoring, no threshold fitting. Thresholds are supplied from the frozen batch;
this module never derives one from evaluation data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from argus.evaluation.final_evaluation_kernel import ArmScoreSummary, require_matched_arms
from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary, threshold_metrics_binary

PRIMARY_METRICS = ("roc_auc", "standardized_pauc_max_fpr_0.1")
MAXIMUM_FPR = 0.1


@dataclass(frozen=True)
class CellResult:
    """One arm x section (or pooled) metric cell."""

    arm_id: str
    cohort: str
    section: str | None
    recording_count: int
    normal_count: int
    anomalous_count: int
    roc_auc: float | None
    standardized_pauc: float | None
    raw_pauc: float | None
    observed_fpr: float | None
    recall: float | None
    precision: float | None
    f1: float | None
    confusion: Mapping[str, int] | None
    threshold: float
    undefined_reason: str | None


@dataclass(frozen=True)
class ArmResult:
    arm_id: str
    threshold: float
    pooled: CellResult
    by_section: tuple[CellResult, ...]
    macro_roc_auc: float
    macro_standardized_pauc: float


def _select(summary: ArmScoreSummary, section: str | None) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(summary.labels, dtype=np.int64)
    scores = np.asarray(summary.scores, dtype=np.float64)
    if section is None:
        return labels, scores
    mask = np.asarray([value == section for value in summary.sections], dtype=bool)
    return labels[mask], scores[mask]


def evaluate_cell(
    *,
    arm_id: str,
    cohort: str,
    summary: ArmScoreSummary,
    section: str | None,
    threshold: float,
) -> CellResult:
    """Score one cell, retaining an explicit reason whenever a metric is undefined."""

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    labels, scores = _select(summary, section)
    normal_count = int(np.sum(labels == 0))
    anomalous_count = int(np.sum(labels == 1))

    undefined: str | None = None
    roc_auc: float | None = None
    raw_pauc: float | None = None
    standardized: float | None = None
    operating: Mapping[str, object] | None = None

    if normal_count == 0 or anomalous_count == 0:
        undefined = "cell_missing_required_class"
    else:
        roc_auc = float(roc_auc_binary(labels, scores))
        partial = partial_roc_auc_binary(labels, scores, MAXIMUM_FPR)
        raw_pauc = float(partial["raw_area"])
        standardized = float(partial["standardized_area"])
        operating = threshold_metrics_binary(labels, scores, threshold)

    observed_fpr = recall = precision = f1 = None
    confusion = None
    if operating is not None:
        def optional(value: object) -> float | None:
            return None if value is None else float(value)

        observed_fpr = optional(operating["false_positive_rate"])
        recall = optional(operating["recall"])
        precision = optional(operating["precision"])
        f1 = optional(operating["f1"])
        confusion = dict(operating["confusion_matrix"])
        if operating.get("undefined_metrics"):
            undefined = (
                f"operating_metric_undefined:{','.join(operating['undefined_metrics'])}"
            )

    return CellResult(
        arm_id=arm_id,
        cohort=cohort,
        section=section,
        recording_count=int(labels.size),
        normal_count=normal_count,
        anomalous_count=anomalous_count,
        roc_auc=roc_auc,
        standardized_pauc=standardized,
        raw_pauc=raw_pauc,
        observed_fpr=observed_fpr,
        recall=recall,
        precision=precision,
        f1=f1,
        confusion=confusion,
        threshold=float(threshold),
        undefined_reason=undefined,
    )


def evaluate_arm(
    summary: ArmScoreSummary,
    *,
    arm_id: str,
    cohort: str,
    threshold: float,
) -> ArmResult:
    """Evaluate an arm pooled and per section; macro averages use observed sections only."""

    sections = sorted(set(summary.sections))
    if not sections:
        raise ValueError("Cohort has no sections")
    pooled = evaluate_cell(
        arm_id=arm_id, cohort=cohort, summary=summary, section=None, threshold=threshold
    )
    per_section = tuple(
        evaluate_cell(
            arm_id=arm_id, cohort=cohort, summary=summary, section=section, threshold=threshold
        )
        for section in sections
    )
    defined = [cell for cell in per_section if cell.roc_auc is not None]
    if len(defined) != len(per_section):
        raise ValueError(
            "A required section is undefined; the frozen sparse-cell rule must be applied "
            "before averaging and no cell may be dropped"
        )
    macro_roc = float(np.mean([cell.roc_auc for cell in defined]))
    macro_pauc = float(np.mean([cell.standardized_pauc for cell in defined]))
    return ArmResult(
        arm_id=arm_id,
        threshold=float(threshold),
        pooled=pooled,
        by_section=per_section,
        macro_roc_auc=macro_roc,
        macro_standardized_pauc=macro_pauc,
    )


def paired_delta(
    control: ArmResult, treatment: ArmResult, *, cohort: str
) -> Mapping[str, object]:
    """Treatment-minus-control deltas on a matched cohort; no significance claim."""

    if [cell.section for cell in control.by_section] != [
        cell.section for cell in treatment.by_section
    ]:
        raise ValueError("Arms do not share section structure")

    sections: list[Mapping[str, object]] = []
    for left, right in zip(control.by_section, treatment.by_section, strict=True):
        if left.roc_auc is None or right.roc_auc is None:
            raise ValueError("Cannot difference an undefined section cell")
        sections.append(
            {
                "section": left.section,
                "roc_auc_delta": right.roc_auc - left.roc_auc,
                "standardized_pauc_delta": right.standardized_pauc
                - left.standardized_pauc,
            }
        )
    return {
        "cohort": cohort,
        "roc_auc_delta": treatment.macro_roc_auc - control.macro_roc_auc,
        "standardized_pauc_delta": treatment.macro_standardized_pauc
        - control.macro_standardized_pauc,
        "sections": tuple(sections),
    }


def domain_gap(
    source: Mapping[str, float], target: Mapping[str, float], *, metric: str
) -> Mapping[str, float]:
    """Report the source-minus-target gap for one metric.

    A positive value means source-domain performance was higher. This is a
    descriptive gap, not a test of statistical generalisation.
    """

    if metric not in PRIMARY_METRICS:
        raise ValueError(f"Unsupported domain-gap metric: {metric!r}")
    if metric not in source or metric not in target:
        raise ValueError(f"Metric {metric!r} absent from a cohort result")
    left = float(source[metric])
    right = float(target[metric])
    if not (np.isfinite(left) and np.isfinite(right)):
        raise ValueError("Domain gap requires finite metric values")
    return {"metric": metric, "source": left, "target": right, "source_minus_target": left - right}
