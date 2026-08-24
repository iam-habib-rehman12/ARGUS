"""Run the Day 16 all-feature shrinkage Mahalanobis baseline."""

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

from argus.models.mahalanobis import run_mahalanobis_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 16 development-only shrinkage Mahalanobis baseline."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/day16_mahalanobis_development_v1.toml",
        help="Repository-relative Day 16 experiment TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_mahalanobis_baseline(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    selection = report["development_results"]["model_selection_source"]
    calibration = report["development_results"]["threshold_calibration_source"]
    print("run status: complete")
    print(f"model-selection ROC-AUC: {selection['roc_auc']:.9f}")
    print(f"calibration diagnostic ROC-AUC: {calibration['roc_auc']:.9f}")
    print(f"threshold: {report['threshold_fit']['threshold']:.17g}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
