"""Build the Day 13 independent development-baseline evaluation report."""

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

from argus.evaluation.baseline_report import (  # noqa: E402
    build_baseline_evaluation,
    load_baseline_evaluation_spec,
    write_baseline_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconcile and report the frozen Day 13 OCSVM development evidence."
    )
    parser.add_argument(
        "--config",
        default="configs/evaluation/day13_ocsvm_baseline_report_v1.toml",
        help="Repository-relative Day 13 report configuration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_baseline_evaluation_spec(config_path, REPOSITORY_ROOT)
    artifacts = build_baseline_evaluation(spec)
    write_baseline_evaluation(spec, artifacts)
    report_text = (
        json.dumps(artifacts.report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    selection = artifacts.report["development_results"]["model_selection"]
    calibration = artifacts.report["development_results"]["threshold_calibration"]
    errors = artifacts.report["error_analysis"]
    print(f"report: {spec.report_json_path.relative_to(REPOSITORY_ROOT)}")
    print(f"reconciliation: {artifacts.report['reconciliation']['status']}")
    print(
        "model-selection macro section ROC-AUC: "
        f"{selection['macro_section_roc_auc']:.9f}"
    )
    print(
        "calibration diagnostic ROC-AUC: "
        f"{calibration['overall']['roc_auc']:.9f}"
    )
    print(
        "calibration errors: "
        f"FP={errors['total_false_positive']}, FN={errors['total_false_negative']}"
    )
    print(f"report SHA-256: {hashlib.sha256(report_text.encode('utf-8')).hexdigest()}")
    print("target metrics: not calculated")
    print("final source test accessed: no")
    print("final target test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
