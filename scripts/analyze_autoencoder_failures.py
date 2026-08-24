"""Run the frozen Day 20 B3 failure and uncertainty analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.evaluation.autoencoder_failure import run_failure_analysis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose the frozen Day 19 B3 source-development result."
    )
    parser.add_argument(
        "--config",
        default="configs/evaluation/day20_b3_failure_analysis_v1.toml",
        help="Repository-relative Day 20 analysis TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_failure_analysis(REPOSITORY_ROOT / args.config, REPOSITORY_ROOT)
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    print(f"run status: {report['run_status']}")
    print(
        "paired classifications: "
        f"{report['paired_interval_classification_counts']}"
    )
    for row in report["primary_paired_differences"]:
        print(
            f"{row['comparison_id']} {row['split_role']}: "
            f"{row['candidate_minus_reference']:.6f} "
            f"[{row['lower']:.6f}, {row['upper']:.6f}] "
            f"{row['evidence_classification']}"
        )
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("model changes: none; target/final access: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
