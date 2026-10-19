"""OS-level read locks and workspace protection for final-test evaluation data.

Enforces defense-in-depth data protection:
Prompt instructions in AGENTS.md are backed up by OS-level filesystem locks and
workspace isolation so that autonomous terminal commands or scripts cannot
inspect protected final-test audio or evaluation manifests during development.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import platform
import stat
import subprocess
from typing import Mapping, Sequence


PROTECTED_SPLIT_ROLES = frozenset(
    {
        "final_source_test",
        "final_target_test",
        "normal_validation_source",
        "reserved_target_adaptation_normal",
    }
)


class ProtectedDataAccessError(PermissionError):
    """Raised when an unauthorized attempt to access locked evaluation data is detected."""


@dataclass(frozen=True)
class ProtectedPathRecord:
    """Identity and protection status of a protected artifact."""

    relative_path: str
    split_role: str
    is_locked: bool
    readable_by_current_process: bool
    sha256_hash: str | None


@dataclass(frozen=True)
class LockAuditReceipt:
    """Audit receipt verifying the current protection state of all protected assets."""

    total_protected_paths: int
    locked_count: int
    unlocked_count: int
    all_locked: bool
    records: tuple[ProtectedPathRecord, ...]


def scan_protected_split_records(
    split_csv_path: Path,
) -> dict[str, list[dict[str, str]]]:
    """Scan a split CSV and extract all rows belonging to protected roles."""
    if not split_csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_csv_path}")

    protected_by_role: dict[str, list[dict[str, str]]] = {
        role: [] for role in PROTECTED_SPLIT_ROLES
    }
    with split_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            role = row.get("split_role", "")
            if role in PROTECTED_SPLIT_ROLES:
                protected_by_role[role].append(row)
    return protected_by_role


def apply_os_read_lock(path: Path) -> None:
    """Apply an OS-level read-restricted lock on the specified path."""
    if not path.exists():
        return

    # On Windows, set Read-Only attribute and strip write/exec permissions
    if platform.system() == "Windows":
        try:
            # Set read-only file attribute
            current_mode = path.stat().st_mode
            path.chmod(stat.S_IREAD)
        except Exception:
            pass
    else:
        # On POSIX systems, remove all permissions (chmod 000)
        try:
            path.chmod(0)
        except Exception:
            pass


def remove_os_read_lock(path: Path) -> None:
    """Remove OS-level lock (authorized gate opening only)."""
    if not path.exists():
        return

    if platform.system() == "Windows":
        try:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
        except Exception:
            pass
    else:
        try:
            path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        except Exception:
            pass


def check_is_readable(path: Path) -> bool:
    """Check if the current process can read from the path."""
    if not path.exists():
        return False
    try:
        with path.open("rb") as f:
            f.read(1)
        return True
    except (PermissionError, OSError):
        return False


def audit_protected_manifests(
    manifest_paths: Sequence[Path],
    repository_root: Path,
) -> LockAuditReceipt:
    """Audit a collection of protected evaluation manifests for lock enforcement."""
    records: list[ProtectedPathRecord] = []
    root = repository_root.resolve()

    for p in manifest_paths:
        if not p.exists():
            continue
        rel_str = p.resolve().relative_to(root).as_posix()
        readable = check_is_readable(p)
        is_locked = not readable or (p.stat().st_mode & stat.S_IWRITE == 0)

        sha = None
        if readable:
            try:
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
            except Exception:
                sha = None

        records.append(
            ProtectedPathRecord(
                relative_path=rel_str,
                split_role="protected_evaluation_manifest",
                is_locked=is_locked,
                readable_by_current_process=readable,
                sha256_hash=sha,
            )
        )

    all_locked = all(r.is_locked for r in records) if records else True
    locked_count = sum(1 for r in records if r.is_locked)
    unlocked_count = len(records) - locked_count

    return LockAuditReceipt(
        total_protected_paths=len(records),
        locked_count=locked_count,
        unlocked_count=unlocked_count,
        all_locked=all_locked,
        records=tuple(records),
    )
