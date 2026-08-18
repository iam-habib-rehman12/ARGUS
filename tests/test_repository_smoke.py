"""Cross-day governance and evidence-contract smoke tests."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import argus  # noqa: E402  (src path is established above)


CHARTER_SHA256 = "dc9dd2af39497f4e5351d68f696afbaee8a1c75915b2b63fc0f356caceee437f"


class RepositorySmokeTest(unittest.TestCase):
    """Verify that completed daily gates retain their evidence contracts."""

    def test_package_imports(self) -> None:
        self.assertEqual(argus.__version__, "0.1.0")

    def test_required_day_one_files_exist(self) -> None:
        required_paths = (
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "docs/charter/Argus_Project_Charter_v1.0.pdf",
            "docs/project_charter.md",
            "docs/decision_log.md",
            "docs/definition_of_done.md",
            "docs/issue_tracker.md",
            "docs/decisions/ADR-004-solo-execution.md",
            "project/issues.json",
        )
        missing = [
            path for path in required_paths if not (PROJECT_ROOT / path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing Day 1 files: {missing}")

    def test_committed_charter_matches_frozen_hash(self) -> None:
        charter = (
            PROJECT_ROOT / "docs/charter/Argus_Project_Charter_v1.0.pdf"
        ).read_bytes()
        self.assertEqual(hashlib.sha256(charter).hexdigest(), CHARTER_SHA256)

    def test_issue_tracker_has_exact_scope_labels_and_solo_owner(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            set(tracker["labels"]), {"essential", "research", "product", "stretch"}
        )
        self.assertEqual(tracker["owner"], "Habib")
        self.assertEqual(tracker["execution_model"], "solo")

    def test_day_one_issue_remains_complete(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-001"]["status"], "done")

    def test_days_two_and_three_are_complete_and_day_four_is_pending(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-006"]["status"], "done")
        self.assertEqual(issues["ARGUS-007"]["status"], "done")
        self.assertEqual(issues["ARGUS-008"]["status"], "todo_day_4")

    def test_day_three_receipt_is_portable_and_scope_limited(self) -> None:
        receipt_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_acquisition.json"
        )
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(receipt["schema_version"], 1)
        self.assertEqual(receipt["evidence_type"], "dataset_acquisition_receipt")
        self.assertEqual(receipt["config_id"], "mimii-due-pump-development-v1")
        self.assertEqual(receipt["archive"]["size_bytes"], 1_077_021_452)
        self.assertEqual(
            receipt["archive"]["md5"],
            "8c7090f0974336404070315a1e1445f4",
        )
        self.assertEqual(
            receipt["archive"]["sha256"],
            "2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177",
        )
        self.assertEqual(receipt["extraction"]["archive_member_count"], 4_213)
        self.assertEqual(receipt["extraction"]["archive_file_count"], 4_209)
        self.assertEqual(receipt["extraction"]["extracted_file_count"], 4_209)
        self.assertEqual(
            receipt["extraction"]["extracted_total_bytes"], 1_347_065_196
        )
        self.assertEqual(receipt["extraction"]["suffix_counts"], {".wav": 4_209})
        self.assertEqual(
            receipt["scope_guard"],
            {
                "audio_metadata_audited": False,
                "model_trained": False,
                "recording_manifest_created": False,
                "split_created": False,
            },
        )

        serialized = receipt_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\\\Users\\\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_definition_of_done_is_accepted_for_solo_execution(self) -> None:
        definition = (PROJECT_ROOT / "docs/definition_of_done.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Owner: Habib", definition)
        self.assertIn("Execution model: solo", definition)
        self.assertIn("Self-review must never be labelled independent", definition)

    def test_experiment_template_records_protected_data_roles(self) -> None:
        template = (PROJECT_ROOT / "docs/experiment_template.md").read_text(
            encoding="utf-8"
        )
        required_fields = (
            "Git commit:",
            "Manifest path and SHA-256:",
            "Split-file path and SHA-256:",
            "Normalization-fitting IDs/query:",
            "Augmentation-source IDs/query:",
            "Threshold-fitting IDs/query:",
            "Final-holdout accessed:",
        )
        missing = [field for field in required_fields if field not in template]
        self.assertEqual(missing, [], f"Missing evidence fields: {missing}")


if __name__ == "__main__":
    unittest.main()
