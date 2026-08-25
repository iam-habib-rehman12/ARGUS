"""Run the Day 22 compact-CNN synthetic software gate."""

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

from argus.models.compact_cnn import run_compact_cnn_smoke  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 22 synthetic-only compact-CNN verification."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/day22_compact_cnn_smoke_v1.toml",
        help="Repository-relative Day 22 experiment TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_compact_cnn_smoke(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    diagnostic = report["embedding_and_scoring_evidence"]
    print(f"run status: {report['run_status']}")
    print(f"parameters: {report['architecture']['parameter_count']}")
    print(f"embedding dimension: {report['architecture']['embedding_dimension']}")
    print(f"epochs: {report['training_evidence']['epochs_completed']}")
    print(
        "synthetic training accuracy: "
        f"{report['training_evidence']['synthetic_training_accuracy']:.6f}"
    )
    print(
        "synthetic shifted/normal score ratio: "
        f"{diagnostic['shifted_to_normal_mean_score_ratio']:.6f}"
    )
    print(f"synthetic software-check ROC-AUC: {diagnostic['synthetic_roc_auc']:.6f}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("MIMII/target/final metrics: not calculated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
