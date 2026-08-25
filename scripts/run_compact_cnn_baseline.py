"""Run the frozen Day 23 compact-CNN source-development baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

from argus.models.compact_cnn_development import run_compact_cnn_development


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/day23_compact_cnn_development_v1.toml"),
    )
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    arguments = parser.parse_args()

    def progress(epoch: int, loss: float) -> None:
        print(f"epoch {epoch:02d}/12 cross_entropy={loss:.9f}", flush=True)

    report = run_compact_cnn_development(
        arguments.config.resolve(),
        arguments.repository_root.resolve(),
        progress=progress,
    )
    print(f"Day 23 status: {report['run_status']}")
    for role, metrics in report["development_results"].items():
        print(
            f"{role}: ROC-AUC={metrics['roc_auc']:.6f}, "
            f"pAUC@0.1={metrics['standardized_pauc_at_0_1']:.6f}, "
            f"FPR={metrics['false_positive_rate']:.6f}, "
            f"recall={metrics['recall']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
