"""Diagnostic analysis tooling for investigating per-section score distributions.

This module operates strictly in read-only diagnostic mode on allowed development
splits: `model_train_source_normal` and `model_selection_source`.
It strictly refuses access to validation, target-adaptation, or final-test roles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


ALLOWED_DIAGNOSTIC_ROLES = frozenset(
    {"model_train_source_normal", "model_selection_source"}
)
FORBIDDEN_ROLES = frozenset(
    {
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)


@dataclass(frozen=True)
class DiagnosticScoreRecord:
    """One recording score strictly verified for diagnostic analysis."""

    record_id: str
    section: str
    condition_label: str  # "normal" or "anomaly"
    label: int  # 0 for normal, 1 for anomaly
    split_role: str
    score: float


@dataclass(frozen=True)
class SectionDistributionStats:
    """Descriptive statistics for a score distribution within a section."""

    section: str
    condition_label: str
    count: int
    minimum: float
    q25: float
    median: float
    q75: float
    maximum: float
    mean: float
    standard_deviation: float
    iqr: float


@dataclass(frozen=True)
class SectionThresholdImpact:
    """Impact of a threshold on a specific section."""

    section: str
    threshold: float
    total_normals: int
    total_anomalies: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    recall: float
    false_positive_rate: float


@dataclass(frozen=True)
class DiagnosticSummary:
    """Comprehensive diagnostic findings across sections."""

    stats_by_section_condition: Mapping[str, Mapping[str, SectionDistributionStats]]
    global_threshold_impacts: Sequence[SectionThresholdImpact]
    standardized_threshold_impacts: Sequence[SectionThresholdImpact]
    prospective_hypothesis: str


def validate_diagnostic_records(
    records: Sequence[DiagnosticScoreRecord],
) -> tuple[DiagnosticScoreRecord, ...]:
    """Validate that records strictly belong to allowed diagnostic roles."""
    validated: list[DiagnosticScoreRecord] = []
    for record in records:
        if record.split_role in FORBIDDEN_ROLES:
            raise ValueError(
                f"Data leakage guard: role {record.split_role!r} is strictly forbidden "
                "in diagnostic mode."
            )
        if record.split_role not in ALLOWED_DIAGNOSTIC_ROLES:
            raise ValueError(
                f"Role {record.split_role!r} is not an allowed diagnostic role. "
                f"Allowed roles: {sorted(ALLOWED_DIAGNOSTIC_ROLES)}"
            )
        if not math.isfinite(record.score):
            raise ValueError(f"Record {record.record_id} contains non-finite score {record.score}")
        validated.append(record)
    return tuple(validated)


def compute_distribution_stats(
    section: str,
    condition_label: str,
    scores: Sequence[float],
) -> SectionDistributionStats:
    """Compute summary statistics for a given sequence of scores."""
    if not scores:
        raise ValueError(f"Cannot compute stats on empty scores for section {section}")
    arr = np.array(scores, dtype=np.float64)
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return SectionDistributionStats(
        section=section,
        condition_label=condition_label,
        count=int(len(arr)),
        minimum=float(np.min(arr)),
        q25=float(q25),
        median=float(median),
        q75=float(q75),
        maximum=float(np.max(arr)),
        mean=float(np.mean(arr)),
        standard_deviation=float(np.std(arr, ddof=0)),
        iqr=float(q75 - q25),
    )


def analyze_per_section_distributions(
    records: Sequence[DiagnosticScoreRecord],
) -> dict[str, dict[str, SectionDistributionStats]]:
    """Compute per-section distribution statistics for normal and anomaly scores."""
    valid_records = validate_diagnostic_records(records)
    grouped: dict[str, dict[str, list[float]]] = {}
    for r in valid_records:
        sec_group = grouped.setdefault(r.section, {"normal": [], "anomaly": []})
        sec_group[r.condition_label].append(r.score)

    stats: dict[str, dict[str, SectionDistributionStats]] = {}
    for sec in sorted(grouped.keys()):
        stats[sec] = {}
        for cond in ("normal", "anomaly"):
            if grouped[sec][cond]:
                stats[sec][cond] = compute_distribution_stats(sec, cond, grouped[sec][cond])
    return stats


def evaluate_threshold_by_section(
    records: Sequence[DiagnosticScoreRecord],
    threshold: float,
) -> tuple[SectionThresholdImpact, ...]:
    """Evaluate classification performance of a single threshold per section."""
    valid_records = validate_diagnostic_records(records)
    by_section: dict[str, list[DiagnosticScoreRecord]] = {}
    for r in valid_records:
        by_section.setdefault(r.section, []).append(r)

    impacts: list[SectionThresholdImpact] = []
    for sec in sorted(by_section.keys()):
        sec_records = by_section[sec]
        normals = [r for r in sec_records if r.label == 0]
        anomalies = [r for r in sec_records if r.label == 1]

        tp = sum(1 for r in anomalies if r.score >= threshold)
        fn = sum(1 for r in anomalies if r.score < threshold)
        fp = sum(1 for r in normals if r.score >= threshold)
        tn = sum(1 for r in normals if r.score < threshold)

        recall = tp / len(anomalies) if anomalies else 0.0
        fpr = fp / len(normals) if normals else 0.0

        impacts.append(
            SectionThresholdImpact(
                section=sec,
                threshold=threshold,
                total_normals=len(normals),
                total_anomalies=len(anomalies),
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                true_negatives=tn,
                recall=recall,
                false_positive_rate=fpr,
            )
        )
    return tuple(impacts)


def fit_section_standardizers(
    training_normals: Sequence[DiagnosticScoreRecord],
    method: str = "zscore",
) -> dict[str, tuple[float, float]]:
    """Fit per-section standardization parameters (mean/std or median/iqr) from normal records only."""
    valid_records = validate_diagnostic_records(training_normals)
    for r in valid_records:
        if r.label != 0:
            raise ValueError("Standardizers must be fitted strictly on normal recordings")

    grouped: dict[str, list[float]] = {}
    for r in valid_records:
        grouped.setdefault(r.section, []).append(r.score)

    params: dict[str, tuple[float, float]] = {}
    for sec, scores in grouped.items():
        arr = np.array(scores, dtype=np.float64)
        if method == "zscore":
            mu = float(np.mean(arr))
            sigma = float(np.std(arr, ddof=0))
            if sigma < 1e-9:
                sigma = 1.0
            params[sec] = (mu, sigma)
        elif method == "iqr":
            med = float(np.median(arr))
            q25, q75 = np.percentile(arr, [25.0, 75.0])
            iqr = float(q75 - q25)
            if iqr < 1e-9:
                iqr = 1.0
            params[sec] = (med, iqr)
        else:
            raise ValueError(f"Unknown standardization method: {method}")
    return params


def apply_section_standardization(
    records: Sequence[DiagnosticScoreRecord],
    standardizers: Mapping[str, tuple[float, float]],
) -> tuple[DiagnosticScoreRecord, ...]:
    """Standardize scores per section using previously fitted reference parameters."""
    valid = validate_diagnostic_records(records)
    standardized: list[DiagnosticScoreRecord] = []
    for r in valid:
        if r.section not in standardizers:
            raise ValueError(f"No standardizer parameters found for section {r.section}")
        center, scale = standardizers[r.section]
        std_score = (r.score - center) / scale
        standardized.append(
            DiagnosticScoreRecord(
                record_id=r.record_id,
                section=r.section,
                condition_label=r.condition_label,
                label=r.label,
                split_role=r.split_role,
                score=float(std_score),
            )
        )
    return tuple(standardized)


def render_ascii_distribution(
    stats_by_section: Mapping[str, Mapping[str, SectionDistributionStats]],
) -> str:
    """Render an informative ASCII distribution view showing scale divergence."""
    lines = [
        "================================================================================",
        "  READ-ONLY DIAGNOSTIC MODE: Per-Section Mahalanobis Distance Distributions",
        "================================================================================",
        f"{'Section':<8} {'Cond':<8} {'Count':<6} {'Min':<8} {'Q25':<8} {'Median':<8} {'Q75':<8} {'Max':<8} {'Mean':<8} {'Std':<8}",
        "--------------------------------------------------------------------------------",
    ]
    for sec in sorted(stats_by_section.keys()):
        for cond in ("normal", "anomaly"):
            if cond in stats_by_section[sec]:
                s = stats_by_section[sec][cond]
                lines.append(
                    f"{sec:<8} {cond:<8} {s.count:<6} {s.minimum:<8.2f} {s.q25:<8.2f} "
                    f"{s.median:<8.2f} {s.q75:<8.2f} {s.maximum:<8.2f} {s.mean:<8.2f} {s.standard_deviation:<8.2f}"
                )
        lines.append("--------------------------------------------------------------------------------")
    return "\n".join(lines)


def render_svg_chart(
    stats_by_section: Mapping[str, Mapping[str, SectionDistributionStats]],
    width: int = 700,
    height: int = 400,
) -> str:
    """Generate a clean SVG visualization of normal vs anomaly score spans per section."""
    sections = sorted(stats_by_section.keys())
    if not sections:
        return "<svg></svg>"

    # Compute global min and max for scaling
    all_vals: list[float] = []
    for sec in sections:
        for cond in ("normal", "anomaly"):
            if cond in stats_by_section[sec]:
                all_vals.extend(
                    [
                        stats_by_section[sec][cond].minimum,
                        stats_by_section[sec][cond].maximum,
                    ]
                )
    g_min = min(all_vals) if all_vals else 0.0
    g_max = max(all_vals) if all_vals else 100.0
    margin = (g_max - g_min) * 0.05
    y_min = max(0.0, g_min - margin)
    y_max = g_max + margin
    y_range = max(1e-5, y_max - y_min)

    pad_left = 70
    pad_right = 30
    pad_top = 40
    pad_bottom = 50
    chart_w = width - pad_left - pad_right
    chart_h = height - pad_top - pad_bottom

    def y_to_px(val: float) -> float:
        return pad_top + chart_h - ((val - y_min) / y_range * chart_h)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="background-color: #1e1e2e; font-family: monospace;">',
        f'<text x="{width/2}" y="25" fill="#cdd6f4" font-size="14" font-weight="bold" text-anchor="middle">'
        "Diagnostic Score Distributions by Section (Normal vs Anomaly)</text>",
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + chart_h}" stroke="#6c7086" stroke-width="1.5"/>',
        f'<line x1="{pad_left}" y1="{pad_top + chart_h}" x2="{pad_left + chart_w}" y2="{pad_top + chart_h}" stroke="#6c7086" stroke-width="1.5"/>',
    ]

    # Gridlines and y-axis ticks
    for tick_val in np.linspace(y_min, y_max, 6):
        y_pos = y_to_px(tick_val)
        svg.append(
            f'<line x1="{pad_left}" y1="{y_pos}" x2="{pad_left + chart_w}" y2="{y_pos}" stroke="#313244" stroke-dasharray="4,4"/>'
        )
        svg.append(
            f'<text x="{pad_left - 8}" y="{y_pos + 4}" fill="#a6adc8" font-size="10" text-anchor="end">{tick_val:.1f}</text>'
        )

    # Plot sections
    sec_w = chart_w / len(sections)
    for i, sec in enumerate(sections):
        center_x = pad_left + i * sec_w + sec_w / 2
        svg.append(
            f'<text x="{center_x}" y="{pad_top + chart_h + 20}" fill="#cdd6f4" font-size="12" font-weight="bold" text-anchor="middle">Section {sec}</text>'
        )

        for j, (cond, color) in enumerate([("normal", "#89b4fa"), ("anomaly", "#f38ba8")]):
            if cond not in stats_by_section[sec]:
                continue
            s = stats_by_section[sec][cond]
            box_x = center_x - 30 + j * 35
            y_q25 = y_to_px(s.q25)
            y_q75 = y_to_px(s.q75)
            y_med = y_to_px(s.median)
            y_hi = y_to_px(s.maximum)
            y_lo = y_to_px(s.minimum)

            # Whiskers
            svg.append(f'<line x1="{box_x + 12}" y1="{y_lo}" x2="{box_x + 12}" y2="{y_hi}" stroke="{color}" stroke-width="1.5"/>')
            # Box
            b_top = min(y_q25, y_q75)
            b_h = max(2.0, abs(y_q25 - y_q75))
            svg.append(
                f'<rect x="{box_x}" y="{b_top}" width="24" height="{b_h}" fill="{color}" fill-opacity="0.6" stroke="{color}" stroke-width="1.5"/>'
            )
            # Median line
            svg.append(f'<line x1="{box_x}" y1="{y_med}" x2="{box_x + 24}" y2="{y_med}" stroke="#ffffff" stroke-width="2"/>')

    # Legend
    svg.append(
        f'<rect x="{pad_left + chart_w - 140}" y="{pad_top + 10}" width="12" height="12" fill="#89b4fa" fill-opacity="0.6" stroke="#89b4fa"/>'
    )
    svg.append(f'<text x="{pad_left + chart_w - 120}" y="{pad_top + 20}" fill="#cdd6f4" font-size="11">Normal</text>')
    svg.append(
        f'<rect x="{pad_left + chart_w - 70}" y="{pad_top + 10}" width="12" height="12" fill="#f38ba8" fill-opacity="0.6" stroke="#f38ba8"/>'
    )
    svg.append(f'<text x="{pad_left + chart_w - 50}" y="{pad_top + 20}" fill="#cdd6f4" font-size="11">Anomaly</text>')
    svg.append("</svg>")
    return "\n".join(svg)
