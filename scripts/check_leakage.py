"""Validate and publish the Day 7 leakage-guard report."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.leakage import (  # noqa: E402
    load_leakage_spec,
    serialize_report,
    write_leakage_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Revalidate frozen recording identities and leakage permissions."
    )
    parser.add_argument(
        "--config",
        default="configs/leakage/mimii_due_pump_primary_v1.toml",
        help="Repository-relative Day 7 leakage TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_leakage_spec(config_path, REPOSITORY_ROOT)
    report = write_leakage_report(spec, config_path)
    report_hash = hashlib.sha256(serialize_report(report).encode("utf-8")).hexdigest()
    checks = report["recording_checks"]
    print(f"leakage report: {spec.report_path.relative_to(REPOSITORY_ROOT).as_posix()}")
    print(f"overall status: {report['overall_status']}")
    print(f"recordings revalidated: {checks['row_count']}")
    print(f"unique recording IDs: {checks['unique_file_id_count']}")
    print(f"unique audio hashes: {checks['unique_file_sha256_count']}")
    print(f"final-test recordings protected: {checks['final_test_recording_count']}")
    print(
        "known parent-lineage groups: "
        f"{checks['known_lineage']['known_lineage_group_count']}"
    )
    print(f"operation policies enforced: {report['operation_policy']['operation_count']}")
    print(f"report SHA-256: {report_hash}")
    print("audio windowed: no")
    print("model trained: no")
    print("final test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
