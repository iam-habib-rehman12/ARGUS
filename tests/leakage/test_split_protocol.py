"""Day 6 recording-role and final-test protection tests."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.split import (  # noqa: E402
    REQUIRED_ROLES,
    RolePolicy,
    SplitSpec,
    build_split_rows,
    load_split_spec,
    serialize_split_csv,
    validate_split_rows,
)


def _roles() -> dict[str, RolePolicy]:
    return {
        "model_train_source_normal": RolePolicy("fit", ("model_fitting",)),
        "normal_validation_source": RolePolicy(
            "development", ("normal_only_early_stopping",)
        ),
        "model_selection_source": RolePolicy(
            "development", ("hyperparameter_selection",)
        ),
        "threshold_calibration_source": RolePolicy(
            "calibration", ("supervised_threshold_fitting",)
        ),
        "final_source_test": RolePolicy(
            "final_test", ("frozen_source_metric_reporting",)
        ),
        "reserved_target_adaptation_normal": RolePolicy(
            "reserved", ("separately_declared_target_assisted_experiment_only",)
        ),
        "final_target_test": RolePolicy(
            "final_test", ("frozen_target_metric_reporting",)
        ),
    }


def _protection() -> dict[str, tuple[str, ...]]:
    return {
        "fit_only_roles": ("model_train_source_normal",),
        "normalizer_only_roles": ("model_train_source_normal",),
        "augmentation_input_only_roles": ("model_train_source_normal",),
        "early_stopping_only_roles": ("normal_validation_source",),
        "hyperparameter_selection_only_roles": ("model_selection_source",),
        "threshold_fitting_only_roles": ("threshold_calibration_source",),
        "strict_dg_prohibited_roles": (
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ),
        "final_test_roles": ("final_source_test", "final_target_test"),
    }


class SplitProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        dummy = PROJECT_ROOT / "unused"
        self.spec = SplitSpec(
            split_id="synthetic-primary-v1",
            builder_id="synthetic-builder-v1",
            protocol_family="source_only_domain_generalisation",
            repository_root=PROJECT_ROOT,
            dataset_config_id="synthetic-dataset-v1",
            machine_type="pump",
            sections=("00",),
            manifest_csv_path=dummy,
            manifest_metadata_path=dummy,
            audit_csv_path=dummy,
            audit_metadata_path=dummy,
            output_csv_path=dummy,
            output_metadata_path=dummy,
            seed="fixed-test-seed",
            source_train_expected=4,
            source_train_fit_count=3,
            source_train_validation_count=1,
            source_test_expected=5,
            source_test_selection_count=1,
            source_test_calibration_count=1,
            source_test_final_count=3,
            target_train_expected=2,
            target_train_role="reserved_target_adaptation_normal",
            target_test_expected=5,
            target_test_role="final_target_test",
            roles=_roles(),
            protection=_protection(),
        )
        self.manifest_rows, self.audit_by_id = self._synthetic_sources()

    def _row(
        self,
        number: int,
        partition: str,
        domain: str,
        task_role: str,
        condition: str,
    ) -> dict[str, str]:
        file_id = f"file-{number:03d}"
        digest = hashlib.sha256(file_id.encode("utf-8")).hexdigest()
        return {
            "file_id": file_id,
            "dataset_config_id": "synthetic-dataset-v1",
            "relative_path": f"pump/{partition}/{file_id}.wav",
            "file_sha256": digest,
            "machine_type": "pump",
            "section": "00",
            "domain": domain,
            "provided_partition": partition,
            "task_role": task_role,
            "condition_label": condition,
            "parent_recording_lineage": "unknown",
        }

    def _synthetic_sources(
        self,
    ) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
        rows: list[dict[str, str]] = []
        number = 0
        for _ in range(4):
            rows.append(self._row(number, "train", "source", "train", "normal"))
            number += 1
        for _ in range(2):
            rows.append(self._row(number, "train", "target", "train", "normal"))
            number += 1
        for condition in ("normal", "anomaly"):
            for _ in range(5):
                rows.append(
                    self._row(number, "source_test", "source", "test", condition)
                )
                number += 1
            for _ in range(5):
                rows.append(
                    self._row(number, "target_test", "target", "test", condition)
                )
                number += 1
        audit = {
            row["file_id"]: {
                "file_id": row["file_id"],
                "exact_duplicate_group_id": "none",
            }
            for row in rows
        }
        return rows, audit

    def test_real_configuration_loads_exact_reviewed_contract(self) -> None:
        spec = load_split_spec(
            PROJECT_ROOT / "configs/splits/mimii_due_pump_primary_v1.toml",
            PROJECT_ROOT,
        )
        self.assertEqual(spec.protocol_family, "source_only_domain_generalisation")
        self.assertEqual(set(spec.roles), REQUIRED_ROLES)
        self.assertEqual(spec.source_train_fit_count, 900)
        self.assertEqual(spec.source_train_validation_count, 100)
        self.assertEqual(spec.source_test_selection_count, 20)
        self.assertEqual(spec.source_test_calibration_count, 20)
        self.assertEqual(spec.source_test_final_count, 60)
        self.assertEqual(spec.target_train_role, "reserved_target_adaptation_normal")
        self.assertEqual(spec.target_test_role, "final_target_test")

    def test_assignment_is_deterministic_exclusive_and_complete(self) -> None:
        first = build_split_rows(self.manifest_rows, self.audit_by_id, self.spec)
        second = build_split_rows(
            list(reversed(self.manifest_rows)), self.audit_by_id, self.spec
        )

        self.assertEqual(serialize_split_csv(first), serialize_split_csv(second))
        self.assertEqual(len(first), len(self.manifest_rows))
        self.assertEqual(len({row.file_id for row in first}), len(first))
        counts = {role: 0 for role in REQUIRED_ROLES}
        for row in first:
            counts[row.split_role] += 1
        self.assertEqual(
            counts,
            {
                "model_train_source_normal": 3,
                "normal_validation_source": 1,
                "model_selection_source": 2,
                "threshold_calibration_source": 2,
                "final_source_test": 6,
                "reserved_target_adaptation_normal": 2,
                "final_target_test": 10,
            },
        )

    def test_anomalies_and_target_audio_never_enter_strict_fit_roles(self) -> None:
        rows = build_split_rows(self.manifest_rows, self.audit_by_id, self.spec)
        fit_rows = [row for row in rows if row.access_class == "fit"]
        self.assertTrue(fit_rows)
        self.assertTrue(all(row.domain == "source" for row in fit_rows))
        self.assertTrue(all(row.condition_label == "normal" for row in fit_rows))
        self.assertTrue(all(row.task_role == "train" for row in fit_rows))
        target_train = [row for row in rows if row.domain == "target" and row.task_role == "train"]
        self.assertTrue(
            all(
                row.split_role == "reserved_target_adaptation_normal"
                for row in target_train
            )
        )

    def test_final_roles_are_isolated_from_every_development_permission(self) -> None:
        final_roles = set(self.spec.protection["final_test_roles"])
        development_permissions = (
            "fit_only_roles",
            "normalizer_only_roles",
            "augmentation_input_only_roles",
            "early_stopping_only_roles",
            "hyperparameter_selection_only_roles",
            "threshold_fitting_only_roles",
        )
        for permission in development_permissions:
            self.assertTrue(final_roles.isdisjoint(self.spec.protection[permission]))
        rows = build_split_rows(self.manifest_rows, self.audit_by_id, self.spec)
        self.assertTrue(
            all(row.access_class == "final_test" for row in rows if row.split_role in final_roles)
        )

    def test_exact_duplicate_group_fails_closed(self) -> None:
        rows = list(build_split_rows(self.manifest_rows, self.audit_by_id, self.spec))
        rows[0] = replace(rows[0], exact_duplicate_group_id="sha256:duplicate")
        with self.assertRaisesRegex(ValueError, "exact duplicate"):
            validate_split_rows(rows, self.spec)

    def test_missing_stratum_member_fails_instead_of_rebalancing(self) -> None:
        shortened = self.manifest_rows[:-1]
        with self.assertRaisesRegex(ValueError, "Stratum count mismatch"):
            build_split_rows(shortened, self.audit_by_id, self.spec)

    def test_configuration_cannot_authorize_final_data_for_fitting(self) -> None:
        source = (
            PROJECT_ROOT / "configs/splits/mimii_due_pump_primary_v1.toml"
        ).read_text(encoding="utf-8")
        unsafe = source.replace(
            'allowed_uses = ["frozen_source_metric_reporting"]',
            'allowed_uses = ["model_fitting"]',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.toml"
            path.write_text(unsafe, encoding="utf-8", newline="")
            with self.assertRaisesRegex(ValueError, "unsafe allowed uses"):
                load_split_spec(path, PROJECT_ROOT)


if __name__ == "__main__":
    unittest.main()
