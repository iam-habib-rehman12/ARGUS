"""Run the frozen Day 24 B5 uncertainty and failure audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.evaluation.compact_cnn_uncertainty import run_analysis  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/evaluation/day24_b5_uncertainty_failure_v1.toml",
    )
    arguments = parser.parse_args()
    report = run_analysis(REPOSITORY_ROOT / arguments.config, REPOSITORY_ROOT)
    print(f"Day 24 status: {report['run_status']}")
    print(
        "stable B5 ROC-AUC advantages:",
        report["comparison_summary"]["stable_primary_advantage_against"] or "none",
    )
    print("paired classifications:", report["comparison_summary"]["classification_counts"])
    print("B5 failures:", report["failure_audit"]["outcome_counts"])
    print("model fitting/selection: not performed")
    print("target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
