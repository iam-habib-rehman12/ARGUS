"""Query and verify the official Day 26 DEMAND source metadata."""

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

from argus.data.noise_source import run_noise_source_verification  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the official DEMAND metadata without downloading audio."
    )
    parser.add_argument(
        "--config",
        default="configs/data/demand_noise_source_v1.toml",
        help="Repository-relative Day 26 source TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_noise_source_verification(
        REPOSITORY_ROOT / args.config, REPOSITORY_ROOT
    )
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    selection = report["selection"]
    discrepancies = report["official_evidence_discrepancies"]
    print(f"run status: {report['run_status']}")
    print(f"source: {report['official_source']['short_name']} {report['official_source']['version']}")
    print(f"selected 16 kHz archives: {selection['selected_archive_count']}")
    print(f"selected compressed bytes: {selection['selected_archive_total_bytes']}")
    print(
        "official description/API object counts: "
        f"{discrepancies['description_recording_count']}/"
        f"{discrepancies['current_api_16k_archive_object_count']} (unresolved)"
    )
    print(
        "official licence fields: "
        f"{discrepancies['record_prose_license']}/"
        f"{discrepancies['api_metadata_license_id']} (conflict retained)"
    )
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("audio download/extraction/decode/augmentation: not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
