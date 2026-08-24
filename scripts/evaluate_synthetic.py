"""Generate Day 11 known-answer evaluation evidence from synthetic scores."""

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

from argus.evaluation.metrics import (  # noqa: E402
    load_evaluation_spec,
    write_synthetic_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 11 known-answer metrics without model/final scores."
    )
    parser.add_argument(
        "--config",
        default="configs/evaluation/synthetic_metrics_v1.toml",
        help="Repository-relative Day 11 evaluation TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_evaluation_spec(config_path, REPOSITORY_ROOT)
    report = write_synthetic_evaluation(spec, config_path)
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    domains = report["evaluation"]["domains"]
    print(
        "evaluation report: "
        f"{spec.output_report_path.relative_to(REPOSITORY_ROOT).as_posix()}"
    )
    print(f"threshold: {report['threshold_fit']['threshold']:.9f}")
    print(f"source ROC-AUC: {domains['source']['roc_auc']:.9f}")
    print(f"target ROC-AUC: {domains['target']['roc_auc']:.9f}")
    print(
        "target standardized pAUC@0.1: "
        f"{domains['target']['partial_auc']['standardized_area']:.9f}"
    )
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("real dataset files loaded: 0")
    print("real model scores loaded: 0")
    print("model trained: no")
    print("threshold fitted on final scores: no")
    print("final test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
