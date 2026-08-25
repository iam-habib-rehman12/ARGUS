"""Run the Day 25 additive-noise synthetic software gate."""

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

from argus.audio.noise_augmentation import run_noise_augmentation_smoke  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 25 synthetic-only additive-noise verification."
    )
    parser.add_argument(
        "--config",
        default="configs/augmentation/day25_additive_noise_smoke_v1.toml",
        help="Repository-relative Day 25 augmentation TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_noise_augmentation_smoke(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    measurements = report["measurements"]
    print(f"run status: {report['run_status']}")
    print(f"candidate SNR levels: {report['mixing_contract']['candidate_snr_db']}")
    print(
        "maximum absolute SNR error: "
        f"{measurements['maximum_absolute_snr_error_db']:.12f} dB"
    )
    print(f"shared-gain cases: {measurements['shared_gain_exercised_count']}")
    print(f"measurements SHA-256: {measurements['sha256']}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("environmental noise source: not selected")
    print("dataset/model/target/final operation: not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
