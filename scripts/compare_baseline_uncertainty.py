"""Run the Day 17 paired baseline uncertainty audit."""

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

from argus.evaluation.baseline_uncertainty import (  # noqa: E402
    run_baseline_uncertainty,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 17 development-only paired bootstrap audit."
    )
    parser.add_argument(
        "--config",
        default="configs/evaluation/day17_baseline_uncertainty_v1.toml",
        help="Repository-relative Day 17 comparison TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_baseline_uncertainty(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    stable = report["comparison_summary"]["stable_primary_advantage_methods"]
    print("run status: complete")
    print(f"bootstrap resamples: {report['resampling_design']['bootstrap_resamples']}")
    print(f"stable primary advantages over B1: {stable or 'none'}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("model fitting/selection: not performed")
    print("target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
