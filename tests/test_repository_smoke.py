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
from argus.data.manifest import sha256_text_lf  # noqa: E402


CHARTER_SHA256 = "dc9dd2af39497f4e5351d68f696afbaee8a1c75915b2b63fc0f356caceee437f"
DAY7_REPORT_SHA256 = "a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5"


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
            "docs/day1_manual_actions.md",
            "docs/submissions/proposal_proforma_submission_2026-08-20.md",
            "docs/issue_tracker.md",
            "docs/manifest_protocol.md",
            "docs/audio_audit_protocol.md",
            "docs/day5_review.md",
            "docs/split_protocol.md",
            "docs/day6_review.md",
            "docs/leakage_policy.md",
            "docs/day7_review.md",
            "docs/decisions/ADR-004-solo-execution.md",
            "docs/decisions/ADR-007-psd-v2-team-and-title-alignment.md",
            "data/manifests/mimii_due_pump_recordings_v1.csv",
            "data/manifests/mimii_due_pump_recordings_v1.meta.json",
            "configs/splits/mimii_due_pump_primary_v1.toml",
            "data/splits/mimii_due_pump_primary_v1.csv",
            "data/splits/mimii_due_pump_primary_v1.meta.json",
            "configs/leakage/mimii_due_pump_primary_v1.toml",
            "data/splits/mimii_due_pump_primary_v1.leakage.json",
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

    def test_issue_tracker_has_scope_labels_official_title_and_team_model(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            set(tracker["labels"]), {"essential", "research", "product", "stretch"}
        )
        self.assertEqual(tracker["owner"], "Habib")
        self.assertEqual(tracker["technical_lead"], "Habib")
        self.assertEqual(
            tracker["official_title"],
            "Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly "
            "Detection for Low-Cost Edge Machine Monitoring",
        )
        self.assertEqual(
            tracker["execution_model"],
            "registered_three_student_team_habib_primary_implementer",
        )

    def test_day_one_issue_remains_complete(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-001"]["status"], "done")

    def test_days_two_through_seven_are_complete_and_day_eight_is_pending(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-006"]["status"], "done")
        self.assertEqual(issues["ARGUS-007"]["status"], "done")
        self.assertEqual(issues["ARGUS-008"]["status"], "done")
        self.assertEqual(issues["ARGUS-009"]["status"], "done")
        self.assertEqual(issues["ARGUS-012"]["status"], "done")
        self.assertEqual(issues["ARGUS-013"]["status"], "done")
        self.assertEqual(issues["ARGUS-014"]["status"], "todo_day_8")

    def test_every_completed_issue_evidence_path_exists(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        missing = [
            path
            for issue in tracker["issues"]
            if issue["status"] == "done"
            for path in issue["evidence"]
            if not (PROJECT_ROOT / path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing completed-issue evidence: {missing}")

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

    def test_day_four_manifest_identity_and_scope_are_frozen(self) -> None:
        import csv

        manifest_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_recordings_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_recordings_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest_bytes = manifest_path.read_bytes()
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(metadata["evidence_type"], "recording_manifest_metadata")
        self.assertEqual(metadata["manifest"]["row_count"], 4_209)
        self.assertEqual(metadata["manifest"]["total_file_bytes"], 1_347_065_196)
        self.assertEqual(
            hashlib.sha256(manifest_bytes).hexdigest(),
            metadata["manifest"]["sha256"],
        )
        self.assertEqual(len(rows), 4_209)
        self.assertEqual(len({row["relative_path"] for row in rows}), 4_209)
        self.assertEqual(len({row["file_id"] for row in rows}), 4_209)
        self.assertEqual(
            metadata["scope_guard"],
            {
                "audio_decoded": False,
                "audio_metadata_audited": False,
                "duplicate_groups_assigned": False,
                "model_trained": False,
                "preprocessing_performed": False,
                "split_created": False,
            },
        )
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\\\Users\\\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_five_audio_audit_identity_and_scope_are_frozen(self) -> None:
        audit_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_audio_audit_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_audio_audit_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        self.assertEqual(metadata["evidence_type"], "decoded_audio_audit_metadata")
        self.assertEqual(metadata["overall_status"], "pass")
        self.assertEqual(metadata["audit"]["row_count"], 4_209)
        self.assertEqual(
            hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            metadata["audit"]["csv_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(
                PROJECT_ROOT / metadata["source"]["manifest_metadata_path"]
            ),
            metadata["source"]["manifest_metadata_sha256"],
        )
        self.assertEqual(
            metadata["observed_summary"]["integrity_status_counts"],
            {"verified": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["decode_status_counts"],
            {"ok": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["sample_rate_hz_counts"],
            {"16000": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["channel_count_counts"],
            {"1": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["pcm_subtype_counts"],
            {"PCM_S16LE": 4_209},
        )
        self.assertEqual(
            metadata["exact_duplicate_summary"]["exact_duplicate_group_count"],
            0,
        )
        self.assertEqual(metadata["scope_guard"]["audio_decoded"], True)
        self.assertEqual(
            metadata["scope_guard"]["experimental_split_created"], False
        )
        self.assertEqual(
            metadata["scope_guard"]["preprocessing_performed"], False
        )
        self.assertEqual(metadata["scope_guard"]["model_trained"], False)
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_six_split_identity_permissions_and_scope_are_frozen(self) -> None:
        import csv

        split_path = PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.csv"
        metadata_path = (
            PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with split_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(
            metadata["evidence_type"], "recording_level_split_metadata"
        )
        self.assertEqual(metadata["split_id"], "mimii-due-pump-primary-v1")
        self.assertEqual(metadata["protocol_family"], "source_only_domain_generalisation")
        self.assertEqual(metadata["split"]["row_count"], 4_209)
        self.assertEqual(len(rows), 4_209)
        self.assertEqual(len({row["file_id"] for row in rows}), 4_209)
        self.assertEqual(len({row["file_sha256"] for row in rows}), 4_209)
        self.assertEqual(
            hashlib.sha256(split_path.read_bytes()).hexdigest(),
            metadata["split"]["csv_sha256"],
        )
        self.assertEqual(
            metadata["role_counts"],
            {
                "final_source_test": 360,
                "final_target_test": 600,
                "model_selection_source": 120,
                "model_train_source_normal": 2_700,
                "normal_validation_source": 300,
                "reserved_target_adaptation_normal": 9,
                "threshold_calibration_source": 120,
            },
        )
        self.assertEqual(metadata["final_test"]["file_count"], 960)
        for permission in (
            "may_fit_model",
            "may_fit_normalization",
            "may_source_augmentation",
            "may_select_hyperparameters",
            "may_fit_threshold",
        ):
            self.assertIs(metadata["final_test"][permission], False)
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        for source_name in (
            "manifest_csv",
            "manifest_metadata",
            "audio_audit_csv",
            "audio_audit_metadata",
        ):
            self.assertEqual(
                sha256_text_lf(PROJECT_ROOT / metadata["source"][f"{source_name}_path"]),
                metadata["source"][f"{source_name}_sha256"],
            )
        self.assertEqual(
            metadata["scope_guard"],
            {
                "audio_windowed": False,
                "augmentation_performed": False,
                "features_extracted": False,
                "final_test_used_for_development": False,
                "model_scores_calculated": False,
                "model_trained": False,
                "normalization_fitted": False,
                "recording_level_roles_created": True,
                "threshold_fitted": False,
            },
        )
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_seven_leakage_report_and_scope_are_frozen(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "data/splits/mimii_due_pump_primary_v1.leakage.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY7_REPORT_SHA256,
        )
        self.assertEqual(report["evidence_type"], "leakage_guard_report")
        self.assertEqual(report["guard_id"], "argus-leakage-guard-v1")
        self.assertEqual(report["split_id"], "mimii-due-pump-primary-v1")
        self.assertEqual(
            report["overall_status"], "pass_with_known_lineage_limitation"
        )
        self.assertEqual(report["recording_checks"]["row_count"], 4_209)
        self.assertEqual(
            report["recording_checks"]["unique_file_id_count"], 4_209
        )
        self.assertEqual(
            report["recording_checks"]["unique_file_sha256_count"], 4_209
        )
        self.assertEqual(
            report["recording_checks"]["final_test_recording_count"], 960
        )
        self.assertEqual(
            report["recording_checks"]["known_lineage"][
                "known_lineage_group_count"
            ],
            0,
        )
        self.assertEqual(report["operation_policy"]["operation_count"], 18)
        self.assertEqual(
            report["operation_policy"]["final_access_operations"],
            [
                "frozen_source_metric_reporting",
                "frozen_target_metric_reporting",
            ],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["config_path"]),
            report["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["module_path"]),
            report["builder"]["module_sha256"],
        )
        split_path = PROJECT_ROOT / report["source"]["split_csv_path"]
        self.assertEqual(
            hashlib.sha256(split_path.read_bytes()).hexdigest(),
            report["source"]["split_csv_sha256"],
        )
        self.assertEqual(
            report["future_artifact_state"]["real_derivative_rows_checked"],
            0,
        )
        self.assertEqual(
            report["future_artifact_state"]["real_experiment_records_checked"],
            0,
        )
        self.assertIs(report["scope_guard"]["audio_windowed"], False)
        self.assertIs(report["scope_guard"]["model_trained"], False)
        self.assertIs(report["scope_guard"]["final_test_accessed"], False)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_definition_of_done_has_team_review_and_honest_contingency(self) -> None:
        definition = (PROJECT_ROOT / "docs/definition_of_done.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Registered team: three students", definition)
        self.assertIn("Technical lead and current primary implementer: Habib", definition)
        self.assertIn("Self-review must never be labelled independent", definition)
        self.assertIn("Every principal final result requires reproduction", definition)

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
