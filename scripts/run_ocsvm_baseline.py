"""Run the Day 12 development-only handcrafted One-Class SVM baseline."""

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

from argus.models.ocsvm import (  # noqa: E402
    load_experiment_spec,
    load_model_spec,
    run_development_baseline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and evaluate the Day 12 OCSVM on approved development roles only."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/day12_ocsvm_development_v1.toml",
        help="Repository-relative Day 12 experiment TOML.",
    )
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help="Re-extract the guarded development feature cache.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    experiment_config_path = REPOSITORY_ROOT / args.config
    experiment_spec = load_experiment_spec(
        experiment_config_path, REPOSITORY_ROOT
    )
    model_spec = load_model_spec(
        experiment_spec.model_config_path, REPOSITORY_ROOT
    )
    report = run_development_baseline(
        model_spec,
        experiment_spec,
        experiment_config_path,
        rebuild_features=args.rebuild_features,
        progress=lambda value: print(value, flush=True),
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    selected = report["method"]["selected"]
    calibration = report["development_results"]["threshold_calibration"]
    print(f"report: {experiment_spec.curated_report_path.relative_to(REPOSITORY_ROOT)}")
    print(f"run status: {report['run_status']}")
    print(
        "selected: "
        f"nu={selected['nu']}, gamma_multiplier={selected['gamma_multiplier']}"
    )
    print(
        "model-selection macro section ROC-AUC: "
        f"{selected['macro_section_roc_auc']:.9f}"
    )
    print(
        "calibration diagnostic ROC-AUC: "
        f"{calibration['metrics']['overall']['roc_auc']:.9f}"
    )
    print(
        "threshold: "
        f"{calibration['threshold_fit_normal_only']['threshold']:.17g}"
    )
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("target metrics: not calculated (protected final test)")
    print("final source test accessed: no")
    print("final target test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
