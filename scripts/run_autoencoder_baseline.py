"""Run the frozen Day 19 dense autoencoder development baseline."""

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

from argus.models.autoencoder_development import (  # noqa: E402
    run_autoencoder_development,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the source-only Day 19 dense autoencoder baseline."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/day19_autoencoder_development_v1.toml",
        help="Repository-relative Day 19 experiment TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_autoencoder_development(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    selection = report["development_results"]["model_selection_source"]
    calibration = report["development_results"]["threshold_calibration_source"]
    print(f"run status: {report['run_status']}")
    print(f"model-selection ROC-AUC: {selection['roc_auc']:.9f}")
    print(f"calibration diagnostic ROC-AUC: {calibration['roc_auc']:.9f}")
    print(f"threshold: {report['threshold_fit']['threshold']:.17g}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
