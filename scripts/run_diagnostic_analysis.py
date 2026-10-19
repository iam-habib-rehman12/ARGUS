"""Run a read-only diagnostic analysis session investigating Section 02 failure."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.evaluation.diagnostic_analysis import (
    DiagnosticScoreRecord,
    analyze_per_section_distributions,
    apply_section_standardization,
    evaluate_threshold_by_section,
    fit_section_standardizers,
    render_ascii_distribution,
    render_svg_chart,
)


def main() -> int:
    scores_path = (
        PROJECT_ROOT
        / "results/baselines/day23_compact_cnn_development_v1/development_scores.csv"
    )
    if not scores_path.exists():
        print(f"Scores file not found: {scores_path}")
        return 1

    records: list[DiagnosticScoreRecord] = []
    with scores_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Strictly filter to model_selection_source (allowed diagnostic role)
            if row["split_role"] == "model_selection_source":
                records.append(
                    DiagnosticScoreRecord(
                        record_id=row["record_id"],
                        section=row["section"],
                        condition_label=row["condition_label"],
                        label=int(row["label"]),
                        split_role=row["split_role"],
                        score=float(row["score"]),
                    )
                )

    print(f"Loaded {len(records)} verified records from model_selection_source.")

    # 1. Analyze per-section distributions
    stats = analyze_per_section_distributions(records)
    ascii_table = render_ascii_distribution(stats)
    print("\n" + ascii_table)

    # 2. Evaluate unstandardized global threshold collapse (Day 23 threshold = 120.0252)
    day23_threshold = 120.0252
    unstandardized_impacts = evaluate_threshold_by_section(records, day23_threshold)
    print(f"\nEvaluation under Global Unstandardized Threshold ({day23_threshold:.4f}):")
    for imp in unstandardized_impacts:
        print(
            f"  Section {imp.section}: Recall = {imp.recall:.4f} ({imp.true_positives}/{imp.total_anomalies}), "
            f"FPR = {imp.false_positive_rate:.4f} ({imp.false_positives}/{imp.total_normals})"
        )

    # 3. Fit per-section standardizers on normals only
    normals = [r for r in records if r.label == 0]
    z_standardizers = fit_section_standardizers(normals, method="zscore")
    print("\nFitted Per-Section Normal Reference Parameters (mean, std):")
    for sec, (mu, sigma) in sorted(z_standardizers.items()):
        print(f"  Section {sec}: mean = {mu:.4f}, std = {sigma:.4f}")

    # 4. Standardize and evaluate impact
    std_records = apply_section_standardization(records, z_standardizers)
    std_stats = analyze_per_section_distributions(std_records)

    # In z-score space, evaluate threshold corresponding to 90th percentile normal
    std_threshold = 1.28  # ~90% normal cutoff in standard normal
    standardized_impacts = evaluate_threshold_by_section(std_records, std_threshold)
    print(f"\nEvaluation under Standardized Threshold (z = {std_threshold:.2f}):")
    for imp in standardized_impacts:
        print(
            f"  Section {imp.section}: Recall = {imp.recall:.4f} ({imp.true_positives}/{imp.total_anomalies}), "
            f"FPR = {imp.false_positive_rate:.4f} ({imp.false_positives}/{imp.total_normals})"
        )

    # 5. Output reports
    out_dir = PROJECT_ROOT / "results/diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    svg_content = render_svg_chart(stats)
    svg_path = out_dir / "section_score_distributions.svg"
    svg_path.write_text(svg_content, encoding="utf-8")
    print(f"\nWrote distribution chart to: {svg_path}")

    report = {
        "diagnostic_session": "section_02_bottleneck_investigation",
        "scope": "model_selection_source only (read-only diagnostic mode)",
        "unstandardized_stats": {
            sec: {cond: asdict(s) for cond, s in cond_map.items()}
            for sec, cond_map in stats.items()
        },
        "global_threshold_120_impact": [asdict(imp) for imp in unstandardized_impacts],
        "per_section_standardizers": z_standardizers,
        "standardized_threshold_impact": [asdict(imp) for imp in standardized_impacts],
        "prospective_hypothesis": (
            "Because each machine section exhibits distinct score scales and variances, "
            "a single unstandardized global threshold systematically blinds the detector "
            "on tighter sections (e.g. sections 01 and 02). In future prospective experiment "
            "gates, anomaly scores must undergo per-section standardization (z-score or IQR scaling) "
            "fitted solely on training normals before threshold calibration."
        ),
    }
    report_path = out_dir / "section_distribution_diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote diagnostic report to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
