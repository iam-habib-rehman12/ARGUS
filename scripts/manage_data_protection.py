"""Manage OS-level read locks and workspace protection for final-test evaluation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.data_protection import (
    PROTECTED_SPLIT_ROLES,
    apply_os_read_lock,
    audit_protected_manifests,
    remove_os_read_lock,
    scan_protected_split_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit and manage OS-level read locks on protected final-test evaluation data."
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit the number of protected records in the split and check lock status.",
    )
    parser.add_argument(
        "--lock-manifest",
        type=str,
        default="",
        help="Path to manifest file to lock with OS read-only attribute.",
    )
    parser.add_argument(
        "--unlock-token",
        type=str,
        default="",
        help="Authorization token required to unlock protected evaluation data.",
    )

    args = parser.parse_args()

    split_path = PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.csv"
    if not split_path.exists():
        print(f"Split file not found: {split_path}")
        return 1

    protected_records = scan_protected_split_records(split_path)
    print("=== Argus Final-Test & Evaluation Data Protection Audit ===")
    total_protected = sum(len(rows) for rows in protected_records.values())
    print(f"Total Protected Evaluation Rows: {total_protected:,}")
    for role, rows in sorted(protected_records.items()):
        print(f"  - {role:<36}: {len(rows):>5} rows (PROTECTED)")

    if args.lock_manifest:
        target = PROJECT_ROOT / args.lock_manifest
        if not target.exists():
            print(f"Target manifest not found: {target}")
            return 1
        apply_os_read_lock(target)
        print(f"Applied OS read lock to: {target}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
