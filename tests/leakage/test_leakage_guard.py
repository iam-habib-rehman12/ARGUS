"""Positive and deliberate-failure tests for the Day 7 leakage guard."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.leakage import (  # noqa: E402
    STRICT_DG,
    TARGET_ASSISTED,
    authorize_operation,
    build_leakage_report,
    load_and_validate_recordings,
    load_leakage_spec,
    membership_sha256,
    recording_index,
    serialize_report,
    validate_derivative_records,
    validate_experiment_record,
    validate_group_role_exclusivity,
)
from argus.data.manifest import sha256_text_lf  # noqa: E402
from argus.data.split import SPLIT_COLUMNS  # noqa: E402


CONFIG_PATH = (
    PROJECT_ROOT / "configs/leakage/mimii_due_pump_primary_v1.toml"
)


class LeakageGuardTest(unittest.TestCase):
    """Prove valid flows pass and every reviewed leakage route fails closed."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_leakage_spec(CONFIG_PATH, PROJECT_ROOT)
        cls.rows, cls.metadata, cls.checks = load_and_validate_recordings(cls.spec)
        cls.recordings = recording_index(cls.rows)

    @classmethod
    def _row(cls, role: str, condition: str | None = None):
        return next(
            row
            for row in cls.rows
            if row.split_role == role
            and (condition is None or row.condition_label == condition)
        )

    @staticmethod
    def _derivative(row, artifact_id: str, **overrides):
        derivative = {
            "artifact_id": artifact_id,
            "artifact_kind": "window",
            "parent_file_id": row.file_id,
            "parent_file_sha256": row.file_sha256,
            "inherited_split_role": row.split_role,
            "inherited_access_class": row.access_class,
            "parent_recording_lineage": row.parent_recording_lineage,
            "start_sample": 0,
            "end_sample": 16_000,
        }
        derivative.update(overrides)
        return derivative

    def test_canonical_split_revalidates_all_recording_identities(self) -> None:
        self.assertEqual(self.checks["row_count"], 4_209)
        self.assertEqual(self.checks["unique_file_id_count"], 4_209)
        self.assertEqual(self.checks["unique_file_sha256_count"], 4_209)
        self.assertEqual(self.checks["final_test_recording_count"], 960)
        self.assertEqual(
            self.checks["known_lineage"],
            {
                "known_lineage_row_count": 0,
                "known_lineage_group_count": 0,
                "cross_role_group_count": 0,
            },
        )

    def test_configuration_cannot_authorize_final_data_for_normalization(self) -> None:
        source = CONFIG_PATH.read_text(encoding="utf-8")
        weakened = source.replace(
            '[operations.normalization_fitting]\nallowed_roles = '
            '["model_train_source_normal"]',
            '[operations.normalization_fitting]\nallowed_roles = '
            '["final_source_test"]',
        )
        self.assertNotEqual(source, weakened)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unsafe.toml"
            path.write_text(weakened, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsafe permission change"):
                load_leakage_spec(path, PROJECT_ROOT)

    def _mutated_split_spec(self, mutation):
        temporary = tempfile.TemporaryDirectory(dir=PROJECT_ROOT)
        root = Path(temporary.name)
        with self.spec.split_csv_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        mutation(rows)
        csv_path = root / "split.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SPLIT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        metadata = json.loads(
            self.spec.split_metadata_path.read_text(encoding="utf-8")
        )
        metadata["split"]["csv_path"] = csv_path.relative_to(PROJECT_ROOT).as_posix()
        metadata["split"]["csv_sha256"] = hashlib.sha256(
            csv_path.read_bytes()
        ).hexdigest()
        metadata_path = root / "split.meta.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return temporary, replace(
            self.spec,
            split_csv_path=csv_path,
            split_metadata_path=metadata_path,
        )

    def test_duplicate_recording_id_fails_closed(self) -> None:
        temporary, spec = self._mutated_split_spec(
            lambda rows: rows[1].__setitem__("file_id", rows[0]["file_id"])
        )
        try:
            with self.assertRaisesRegex(ValueError, "recording ID appears"):
                load_and_validate_recordings(spec)
        finally:
            temporary.cleanup()

    def test_duplicate_audio_bytes_fail_closed(self) -> None:
        temporary, spec = self._mutated_split_spec(
            lambda rows: rows[1].__setitem__(
                "file_sha256", rows[0]["file_sha256"]
            )
        )
        try:
            with self.assertRaisesRegex(ValueError, "Exact audio bytes"):
                load_and_validate_recordings(spec)
        finally:
            temporary.cleanup()

    def test_declared_machine_or_session_group_cannot_cross_roles(self) -> None:
        with self.assertRaisesRegex(ValueError, "declared machine identity"):
            validate_group_role_exclusivity(
                [
                    ("pump-A", "model_train_source_normal"),
                    ("pump-A", "final_source_test"),
                ],
                group_name="declared machine identity",
            )
        summary = validate_group_role_exclusivity(
            [
                ("section-00-pump-A", "model_train_source_normal"),
                ("section-00-pump-A", "model_train_source_normal"),
            ],
            group_name="verified section-machine identity",
        )
        self.assertEqual(summary["cross_role_group_count"], 0)

    def test_windows_inherit_one_parent_recording_role(self) -> None:
        parent = self._row("model_train_source_normal")
        windows = [
            self._derivative(parent, "window-000"),
            self._derivative(
                parent,
                "window-001",
                start_sample=8_000,
                end_sample=24_000,
            ),
        ]
        result = validate_derivative_records(
            self.spec,
            self.recordings,
            windows,
            operation="development_cache_write",
            protocol_family=STRICT_DG,
        )
        self.assertEqual(result["derivative_row_count"], 2)
        self.assertEqual(result["unique_parent_recording_count"], 1)

        contaminated = dict(windows[1])
        contaminated["inherited_split_role"] = "final_source_test"
        with self.assertRaisesRegex(ValueError, "does not inherit"):
            validate_derivative_records(
                self.spec,
                self.recordings,
                [windows[0], contaminated],
                operation="development_cache_write",
                protocol_family=STRICT_DG,
            )

    def test_unknown_parent_or_invalid_window_bounds_fail(self) -> None:
        parent = self._row("model_train_source_normal")
        unknown = self._derivative(parent, "window-unknown")
        unknown["parent_file_id"] = "not-in-split"
        with self.assertRaisesRegex(ValueError, "unknown parent"):
            validate_derivative_records(
                self.spec,
                self.recordings,
                [unknown],
                operation="development_cache_write",
                protocol_family=STRICT_DG,
            )

        invalid_bounds = self._derivative(
            parent, "window-bad-bounds", start_sample=10, end_sample=10
        )
        with self.assertRaisesRegex(ValueError, "invalid sample bounds"):
            validate_derivative_records(
                self.spec,
                self.recordings,
                [invalid_bounds],
                operation="development_cache_write",
                protocol_family=STRICT_DG,
            )

    def test_final_test_cannot_enter_any_development_operation(self) -> None:
        final_row = self._row("final_source_test", "normal")
        for operation in (
            "normalization_fitting",
            "training_augmentation_input",
            "normal_only_early_stopping",
            "hyperparameter_selection",
            "feature_selection",
            "model_comparison",
            "development_cache_write",
        ):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(ValueError, "forbidden"):
                    authorize_operation(
                        self.spec,
                        self.recordings,
                        operation=operation,
                        protocol_family=STRICT_DG,
                        input_file_ids=[final_row.file_id],
                    )

        final_window = self._derivative(final_row, "final-window")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            validate_derivative_records(
                self.spec,
                self.recordings,
                [final_window],
                operation="development_cache_write",
                protocol_family=STRICT_DG,
            )

    def test_final_test_scores_cannot_fit_a_threshold(self) -> None:
        final_row = self._row("final_target_test", "normal")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            authorize_operation(
                self.spec,
                self.recordings,
                operation="normal_only_threshold_fitting",
                protocol_family=STRICT_DG,
                input_file_ids=[final_row.file_id],
            )

    def test_anomalous_final_test_recording_cannot_enter_training(self) -> None:
        final_anomaly = self._row("final_source_test", "anomaly")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            authorize_operation(
                self.spec,
                self.recordings,
                operation="model_fitting",
                protocol_family=STRICT_DG,
                input_file_ids=[final_anomaly.file_id],
            )

    def test_threshold_modes_keep_condition_rules_distinct(self) -> None:
        normal = self._row("threshold_calibration_source", "normal")
        anomaly = self._row("threshold_calibration_source", "anomaly")
        with self.assertRaisesRegex(ValueError, "Condition anomaly is forbidden"):
            authorize_operation(
                self.spec,
                self.recordings,
                operation="normal_only_threshold_fitting",
                protocol_family=STRICT_DG,
                input_file_ids=[normal.file_id, anomaly.file_id],
            )
        supervised = authorize_operation(
            self.spec,
            self.recordings,
            operation="supervised_threshold_fitting",
            protocol_family=STRICT_DG,
            input_file_ids=[normal.file_id, anomaly.file_id],
        )
        self.assertEqual(
            supervised["condition_counts"], {"anomaly": 1, "normal": 1}
        )

    def test_reserved_target_audio_requires_target_assisted_protocol(self) -> None:
        source = self._row("model_train_source_normal")
        target = self._row("reserved_target_adaptation_normal")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            authorize_operation(
                self.spec,
                self.recordings,
                operation="model_fitting",
                protocol_family=STRICT_DG,
                input_file_ids=[source.file_id, target.file_id],
            )
        authorized = authorize_operation(
            self.spec,
            self.recordings,
            operation="target_assisted_model_fitting",
            protocol_family=TARGET_ASSISTED,
            input_file_ids=[source.file_id, target.file_id],
        )
        self.assertEqual(authorized["input_file_count"], 2)

    def _valid_experiment_record(self, temporary_root: Path, row, operation: str):
        preprocessing = temporary_root / "preprocessing.toml"
        experiment = temporary_root / "experiment.toml"
        preprocessing.write_text("schema_version = 1\n", encoding="utf-8")
        experiment.write_text("schema_version = 1\n", encoding="utf-8")
        file_ids = [row.file_id]
        return {
            "schema_version": 1,
            "experiment_id": "fixture-exp-001",
            "split_id": self.spec.split_id,
            "protocol_family": STRICT_DG,
            "operation": operation,
            "git_commit": "a" * 40,
            "working_tree_clean": True,
            "seeds": [17],
            "input_file_ids": file_ids,
            "input_file_ids_sha256": membership_sha256(file_ids),
            "manifest_csv_path": self.metadata["source"]["manifest_csv_path"],
            "manifest_csv_sha256": self.metadata["source"]["manifest_csv_sha256"],
            "audio_audit_csv_path": self.metadata["source"][
                "audio_audit_csv_path"
            ],
            "audio_audit_csv_sha256": self.metadata["source"][
                "audio_audit_csv_sha256"
            ],
            "split_csv_path": self.metadata["split"]["csv_path"],
            "split_csv_sha256": self.metadata["split"]["csv_sha256"],
            "preprocessing_config_path": preprocessing.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "preprocessing_config_sha256": sha256_text_lf(preprocessing),
            "experiment_config_path": experiment.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "experiment_config_sha256": sha256_text_lf(experiment),
            "final_test_accessed": False,
            "final_access_authorization": "not_applicable",
        }

    def test_experiment_provenance_requires_frozen_hashes_and_exact_inputs(self) -> None:
        row = self._row("model_train_source_normal")
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            record = self._valid_experiment_record(
                Path(temporary), row, "model_fitting"
            )
            result = validate_experiment_record(
                self.spec, self.recordings, self.metadata, record
            )
            self.assertEqual(result["provenance_status"], "pass")

            contaminated = dict(record)
            contaminated["split_csv_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "does not match"):
                validate_experiment_record(
                    self.spec, self.recordings, self.metadata, contaminated
                )

            unclean = dict(record)
            unclean["working_tree_clean"] = False
            with self.assertRaisesRegex(ValueError, "clean working tree"):
                validate_experiment_record(
                    self.spec, self.recordings, self.metadata, unclean
                )

    def test_final_reporting_requires_explicit_existing_authorization(self) -> None:
        row = self._row("final_target_test")
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            temporary_root = Path(temporary)
            record = self._valid_experiment_record(
                temporary_root, row, "frozen_target_metric_reporting"
            )
            record["final_test_accessed"] = True
            with self.assertRaisesRegex(ValueError, "requires an authorization"):
                validate_experiment_record(
                    self.spec, self.recordings, self.metadata, record
                )

            authorization = temporary_root / "final-authorization.md"
            authorization.write_text("fixture authorization\n", encoding="utf-8")
            record["final_access_authorization"] = authorization.relative_to(
                PROJECT_ROOT
            ).as_posix()
            result = validate_experiment_record(
                self.spec, self.recordings, self.metadata, record
            )
            self.assertTrue(
                result["operation_authorization"]["final_test_accessed"]
            )

    def test_canonical_report_is_deterministic_and_honest_about_unknowns(self) -> None:
        first = serialize_report(build_leakage_report(self.spec, CONFIG_PATH))
        second = serialize_report(build_leakage_report(self.spec, CONFIG_PATH))
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual(
            report["overall_status"], "pass_with_known_lineage_limitation"
        )
        lineage_check = next(
            item
            for item in report["check_results"]
            if item["check"] == "known_parent_lineage_single_role"
        )
        self.assertEqual(
            lineage_check["status"], "not_evaluable_all_lineage_unknown"
        )
        self.assertEqual(
            report["future_artifact_state"]["real_derivative_rows_checked"], 0
        )
        self.assertFalse(report["scope_guard"]["final_test_accessed"])
        self.assertFalse(report["scope_guard"]["model_trained"])


if __name__ == "__main__":
    unittest.main()
