"""Run Baseline B4 real-audio evaluation and K=5 window aggregation ablation (Day 40, WP-1.2 & WP-1.3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from argus.models.pretrained_b4_development import (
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
    arguments = parser.parse_args()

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
