"""Unit tests for OS-level read locks and final-test data protection."""

from __future__ import annotations

from pathlib import Path
import stat
import tempfile
import unittest

from argus.governance.data_protection import (
    PROTECTED_SPLIT_ROLES,
    apply_os_read_lock,
    audit_protected_manifests,
    check_is_readable,
    remove_os_read_lock,
    scan_protected_split_records,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DataProtectionTest(unittest.TestCase):
    def test_protected_split_roles_are_correctly_identified(self) -> None:
        split_path = PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.csv"
        records = scan_protected_split_records(split_path)

        self.assertEqual(set(records.keys()), PROTECTED_SPLIT_ROLES)
        self.assertEqual(len(records["final_source_test"]), 360)
        self.assertEqual(len(records["final_target_test"]), 600)
        self.assertEqual(len(records["normal_validation_source"]), 300)
        self.assertEqual(len(records["reserved_target_adaptation_normal"]), 9)

    def test_apply_and_remove_os_read_lock_on_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            test_file = Path(temp_dir) / "protected_manifest.csv"
            test_file.write_text("record_id,role\n1,final_source_test\n", encoding="utf-8")

            # Initially writable and readable
            self.assertTrue(check_is_readable(test_file))

            # Apply OS read lock
            apply_os_read_lock(test_file)
            # Verify write bit is stripped
            self.assertEqual(test_file.stat().st_mode & stat.S_IWRITE, 0)

            # Audit reports locked
            receipt = audit_protected_manifests([test_file], Path(temp_dir))
            self.assertEqual(receipt.total_protected_paths, 1)
            self.assertEqual(receipt.locked_count, 1)
            self.assertTrue(receipt.all_locked)

            # Remove lock
            remove_os_read_lock(test_file)
            self.assertNotEqual(test_file.stat().st_mode & stat.S_IWRITE, 0)


if __name__ == "__main__":
    unittest.main()
