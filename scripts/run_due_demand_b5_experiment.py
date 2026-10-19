"""Run the Day 37 paired DUE + DEMAND compact-CNN experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from argus.models.due_demand_b5 import run_due_demand_b5_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/due_demand_b5_augmentation_v1.toml"),
    )
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    arguments = parser.parse_args()

    def progress(message: str) -> None:
        print(message, flush=True)

    report = run_due_demand_b5_comparison(
        arguments.config.resolve(),
        arguments.repository_root.resolve(),
        progress=progress,
    )
    print("\n======================================================")
    print(f"Day 37 Experiment Status: {report['status']}")
    print("======================================================")
    for summary in report["seed_summaries"]:
        seed = summary["seed"]
        ctrl = summary["control"]
        trt = summary["treatment"]
        print(
            f"Seed {seed}: "
            f"Control Selection ROC-AUC={ctrl['clean_selection_roc_auc']:.4f} (pAUC={ctrl['clean_selection_pauc']:.4f}) | "
            f"Treatment Selection ROC-AUC={trt['clean_selection_roc_auc']:.4f} (pAUC={trt['clean_selection_pauc']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
