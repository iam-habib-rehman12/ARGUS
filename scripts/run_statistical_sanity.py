"""Run the Day 15 transparent statistical sanity baselines."""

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

from argus.models.statistical_sanity import (  # noqa: E402
    DIAGONAL_METHOD,
    ENERGY_METHOD,
    run_statistical_sanity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 15 development-only statistical sanity baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/day15_statistical_sanity_v1.toml",
        help="Repository-relative Day 15 experiment TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    report = run_statistical_sanity(config_path, REPOSITORY_ROOT)
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    print("run status: complete")
    for method_id in (ENERGY_METHOD, DIAGONAL_METHOD):
        results = report["development_results"][method_id]
        print(
            f"{method_id}: selection AUC="
            f"{results['model_selection_source']['roc_auc']:.9f}, "
            f"calibration AUC="
            f"{results['threshold_calibration_source']['roc_auc']:.9f}"
        )
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
