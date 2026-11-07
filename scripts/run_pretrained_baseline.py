"""Run Day 40 random-weight B4 topology controls or repair their recorded comparison table."""

from __future__ import annotations

import argparse
from pathlib import Path

from argus.models.pretrained_b4_development import (
    load_day40_experiment_spec,
    regenerate_frozen_baseline_comparison,
    run_day40_pretrained_b4_and_window_ablation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/day40_pretrained_b4_and_window_ablation_v1.toml"),
    )
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    parser.add_argument(
        "--verify-table-only",
        action="store_true",
        help="Repair only the comparison CSV from recorded B4 metrics, without model execution.",
    )
    arguments = parser.parse_args()

    if arguments.verify_table_only:
        spec = load_day40_experiment_spec(
            arguments.config.resolve(), arguments.repository_root.resolve()
        )
        receipt = regenerate_frozen_baseline_comparison(
            spec.b4_section_metrics_csv, spec.baseline_comparison_csv
        )
        print(f"B4 table-only repair: {receipt['b4_rows_updated']} rows")
        print(f"Artifact: {spec.baseline_comparison_csv}")
        print(f"SHA-256: {receipt['baseline_comparison_sha256']}")
        return 0

    report = run_day40_pretrained_b4_and_window_ablation(
        arguments.config.resolve(),
        arguments.repository_root.resolve(),
    )
    print(f"Day 40 status: {report['run_status']}")
    print(f"Elapsed time: {report['elapsed_seconds']} seconds")
    for key, output_info in report["outputs"].items():
        if key.endswith("_csv") or key.endswith("_json"):
            print(f"Artifact: {output_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
