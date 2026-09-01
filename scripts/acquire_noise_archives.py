"""Acquire and safely extract all Day 26 governed DEMAND archives."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.noise_acquisition import (  # noqa: E402
    acquire_demand_archives,
    load_demand_acquisition_spec,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Acquire, checksum and safely extract all 17 governed DEMAND "
            "16 kHz archives without decoding or admitting audio."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/demand_noise_acquisition_v1.toml"),
        help="Repository-relative Day 27 acquisition configuration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    spec = load_demand_acquisition_spec(config_path, PROJECT_ROOT)
    report = acquire_demand_archives(spec)
    report_sha256 = hashlib.sha256(spec.receipt_path.read_bytes()).hexdigest()
    acquisition = report["acquisition"]
    extraction = report["extraction"]
    print(f"run status: {report['run_status']}")
    print(
        "archives verified: "
        f"{acquisition['archive_count']} / "
        f"{acquisition['observed_compressed_bytes']} compressed bytes"
    )
    print(
        "extracted tree: "
        f"{extraction['file_count']} files / "
        f"{extraction['total_uncompressed_bytes']} bytes"
    )
    print(f"aggregate extracted-tree SHA-256: {extraction['aggregate_tree_sha256']}")
    print(f"receipt SHA-256: {report_sha256}")
    print("audio decode/audit/admission/augmentation/model work: not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
