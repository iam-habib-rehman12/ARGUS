"""Generated in-memory fixtures only; no recordings, caches or scores are loaded."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from argus.data.leakage import RecordingIdentity
from argus.models.compact_cnn import CompactSectionEncoder
from argus.models.matched_reference_b5 import (
    FIT_ROLE, clean_feature_sha256, fit_matched_clean_references,
    fit_matched_normal_thresholds, load_matched_reference_contract,
    score_matched_clean_windows, validate_clean_window_batch,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/b5_matched_reference_contract_v1.toml"


class ObservedEncoder(nn.Module):
    """Small deterministic encoder spy; its outputs are not research results."""

    def __init__(self, dimension: int, offset: float = 0.0):
        super().__init__()
        self.offset = nn.Parameter(torch.full((dimension,), offset))
        self.inputs = []
        self.grad_modes = []
        self.training_modes = []

    def forward(self, values):
        self.inputs.append(values.detach().clone())
        self.grad_modes.append(torch.is_grad_enabled())
        self.training_modes.append(self.training)
        embedding = values.mean(dim=(1, 2, 3))[:, None] + self.offset[None, :]
        return torch.zeros((len(values), 3)), embedding


class MatchedReferenceB5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_matched_reference_contract(CONFIG, ROOT)

    def fixture(self, role=FIT_ROLE, *, condition="normal", lineages=None):
        rng = np.random.default_rng(self.contract.synthetic_seeds["data_seed"])
        features = rng.normal(size=(15, 198, 64)).astype(np.float32)
        parents, payloads, counts, rows = {}, {}, {}, []
        for section in ("00", "01", "02"):
            file_id = f"synthetic:{role}:{condition}:{section}"
            payload = file_id.encode("ascii")
            parent = RecordingIdentity(
                file_id=file_id, relative_path=f"synthetic-{section}.fixture",
                file_sha256=hashlib.sha256(payload).hexdigest(), section=section,
                domain="source", provided_partition="synthetic", task_role="synthetic",
                condition_label=condition, parent_recording_lineage=(lineages or {}).get(section, "unknown"),
                exact_duplicate_group_id="none", split_role=role,
                access_class="fit" if role == FIT_ROLE else "development",
            )
            parents[file_id], payloads[file_id], counts[file_id] = parent, payload, 160000
            for index in range(5):
                rows.append({
                    "artifact_id": f"{file_id}:window:{index}", "artifact_kind": "window",
                    "parent_file_id": file_id, "parent_file_sha256": parent.file_sha256,
                    "parent_recording_lineage": parent.parent_recording_lineage,
                    "inherited_split_role": role, "inherited_access_class": parent.access_class,
                    "section": section, "domain": "source", "condition_label": condition,
                    "label": 0 if condition == "normal" else 1, "window_index": index,
                    "start_sample": index * 32000, "end_sample": (index + 1) * 32000,
                    "input_condition": "clean", "augmentation_applied": False,
                })
        return features, rows, parents, payloads, counts

    def batch(self, fixture=None, **kwargs):
        features, rows, parents, payloads, counts = fixture or self.fixture(**kwargs)
        return validate_clean_window_batch(
            self.contract, features, rows, parents=parents, parent_bytes=payloads,
            parent_sample_counts=counts, expected_features_sha256=clean_feature_sha256(features),
        )

    def pair(self, training=None):
        control = ObservedEncoder(128)
        treatment = ObservedEncoder(128, 2.0)
        return fit_matched_clean_references(self.contract, training or self.batch(), control, treatment)

    def test_pinned_contract_load_does_not_read_declared_data_sources(self):
        original = Path.read_text
        accessed = []

        def checked(path, *args, **kwargs):
            self.assertNotIn("data", path.relative_to(ROOT).parts)
            accessed.append(path)
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", checked):
            contract = load_matched_reference_contract(CONFIG, ROOT)
        self.assertEqual(contract.model.embedding_dimension, 128)
        self.assertEqual(len(accessed), 3)

    def test_contract_rejects_real_execution_and_scoring_policy_drift(self):
        source = CONFIG.read_text(encoding="utf-8")
        for old, new in (("real_data_execution_enabled = false", "real_data_execution_enabled = true"),
                         ("real_data_execution_enabled = false", "real_data_execution_enabled = 0"),
                         ('aggregation = "mean"', 'aggregation = "max"'),
                         ('score_standardization = "none"', 'score_standardization = "zscore"'),
                         ('reference_fit_unit = "training_window_embedding"', 'reference_fit_unit = "recording_mean_embedding"'),
                         ('model_config_sha256 = "db73', 'model_config_sha256 = "ab73')):
            with self.subTest(new=new), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.toml"
                path.write_text(source.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_matched_reference_contract(path, ROOT)

    def test_batch_copies_features_and_lineage_and_keeps_hashes(self):
        fixture = self.fixture()
        batch = self.batch(fixture)
        fixture[0][:] = 123.0
        fixture[1][0]["section"] = "02"
        self.assertEqual(batch.features_sha256, clean_feature_sha256(batch.features))
        self.assertEqual(batch.rows[0]["section"], "00")
        self.assertFalse(batch.features.flags.writeable)
        with self.assertRaises(TypeError):
            batch.rows[0]["section"] = "02"

    def test_source_configuration_cannot_redirect_to_a_dataset_path(self):
        source = CONFIG.read_text(encoding="utf-8").replace(
            'model_config_path = "configs/models/compact_cnn_v1.toml"',
            'model_config_path = "data/raw/forbidden.fixture"',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.toml"
            path.write_text(source, encoding="utf-8")
            with patch.object(Path, "read_bytes", side_effect=AssertionError("Reject redirected source paths before hashing bytes")), self.assertRaisesRegex(ValueError, "Source paths"):
                load_matched_reference_contract(path, ROOT)

    def test_protected_and_target_roles_fail_before_feature_or_byte_access(self):
        class UnreadableFeatures:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Forbidden feature values were accessed")

        for role in ("normal_validation_source", "reserved_target_adaptation_normal", "final_source_test", "final_target_test"):
            _, rows, parents, payloads, counts = self.fixture(role)
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, "Forbidden role"):
                validate_clean_window_batch(self.contract, UnreadableFeatures(), rows, parents=parents,
                    parent_bytes=payloads, parent_sample_counts=counts, expected_features_sha256="a" * 64)

    def test_training_anomaly_and_target_domain_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "training normals"):
            self.batch(condition="anomaly")
        fixture = self.fixture()
        first_id = fixture[1][0]["parent_file_id"]
        fixture[2][first_id] = replace(fixture[2][first_id], domain="target")
        with self.assertRaisesRegex(ValueError, "Forbidden role or domain"):
            self.batch(fixture)

    def test_parent_bytes_and_clean_features_need_matching_sha256(self):
        features, rows, parents, payloads, counts = self.fixture()
        corrupted = {**payloads, next(iter(payloads)): b"substituted bytes"}
        with self.assertRaisesRegex(ValueError, "Parent byte-level SHA-256 mismatch"):
            validate_clean_window_batch(self.contract, features, rows, parents=parents,
                parent_bytes=corrupted, parent_sample_counts=counts, expected_features_sha256=clean_feature_sha256(features))
        for expected in ("", "a" * 64):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_clean_window_batch(self.contract, features, rows, parents=parents,
                    parent_bytes=payloads, parent_sample_counts=counts, expected_features_sha256=expected)

    def test_missing_parent_or_byte_evidence_is_rejected(self):
        for field in (2, 3, 4):
            fixture = self.fixture()
            fixture[field].pop(next(iter(fixture[field])))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.batch(fixture)

    def test_augmentation_and_metadata_mismatches_are_rejected(self):
        for field, value in (("augmentation_applied", True), ("input_condition", "demand_snr_+6db"),
                             ("parent_file_sha256", "a" * 64), ("inherited_split_role", "model_selection_source"),
                             ("inherited_access_class", "wrong"), ("parent_recording_lineage", "wrong"),
                             ("section", "02"), ("label", 1), ("label", False)):
            fixture = self.fixture()
            fixture[1][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.batch(fixture)

    def test_incomplete_duplicate_or_out_of_parent_windows_are_rejected(self):
        fixture = self.fixture()
        with self.assertRaises(ValueError):
            self.batch((fixture[0][:-1], fixture[1][:-1], *fixture[2:]))
        for field, value in (("artifact_id", fixture[1][1]["artifact_id"]), ("window_index", 1),
                             ("window_index", True), ("start_sample", -1), ("end_sample", 160001),
                             ("start_sample", 0.0)):
            invalid = self.fixture()
            invalid[1][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.batch(invalid)
        fixture[4][next(iter(fixture[4]))] = 159999
        with self.assertRaisesRegex(ValueError, "out-of-parent"):
            self.batch(fixture)

    def test_invalid_feature_shape_dtype_and_non_finite_values_are_rejected(self):
        fixture = self.fixture()
        for matrix in (fixture[0].astype(np.float64), fixture[0][:, :-1, :]):
            with self.subTest(shape=matrix.shape), self.assertRaises(ValueError):
                self.batch((matrix, *fixture[1:]))
        for value in (np.nan, np.inf, -np.inf):
            matrix = fixture[0].copy()
            matrix[0, 0, 0] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-finite"):
                self.batch((matrix, *fixture[1:]))

    def test_both_own_encoders_receive_identical_clean_windows_in_eval_no_grad(self):
        pair = self.pair()
        control, treatment = pair.arms
        torch.testing.assert_close(control.model.inputs[0], treatment.model.inputs[0], rtol=0, atol=0)
        for arm in pair.arms:
            self.assertEqual(arm.model.grad_modes, [False])
            self.assertEqual(arm.model.training_modes, [False])
            self.assertIsNone(arm.model.offset.grad)
            self.assertEqual([ref.training_embedding_count for ref in arm.references], [5, 5, 5])
        for left, right in zip(control.references, treatment.references):
            self.assertIsNot(left, right)
            self.assertFalse(np.shares_memory(left.precision, right.precision))
            np.testing.assert_allclose(right.center - left.center, 2.0, atol=1e-6)

    def test_calibration_and_selection_cannot_fit_references(self):
        for role in ("threshold_calibration_source", "model_selection_source"):
            with self.subTest(role=role), patch("argus.models.matched_reference_b5._embed", side_effect=AssertionError("Fit guard must run first")), self.assertRaisesRegex(ValueError, "model_train_source_normal"):
                fit_matched_clean_references(self.contract, self.batch(role=role), ObservedEncoder(128), ObservedEncoder(128, 1.0))

    def test_shared_encoder_or_shared_parameter_storage_is_rejected(self):
        left, right = ObservedEncoder(128), ObservedEncoder(128)
        for treatment in (left, right):
            right.offset = left.offset
            with self.subTest(treatment=treatment), self.assertRaisesRegex(ValueError, "own encoder state"):
                fit_matched_clean_references(self.contract, self.batch(), left, treatment)

    def test_non_finite_encoder_state_or_output_is_rejected(self):
        bad = ObservedEncoder(128)
        with torch.no_grad():
            bad.offset[0] = torch.nan
        with self.assertRaisesRegex(ValueError, "Encoder state"):
            fit_matched_clean_references(self.contract, self.batch(), bad, ObservedEncoder(128))
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), patch("argus.models.matched_reference_b5.fit_section_references", side_effect=AssertionError("Invalid embeddings must not reach fitting")), patch.object(ObservedEncoder, "forward", return_value=(torch.zeros((15, 3)), torch.full((15, 128), float(value)))), self.assertRaisesRegex(ValueError, "embeddings"):
                self.pair()

    def test_inference_that_updates_encoder_state_fails_closed_and_restores_runtime(self):
        class MutatingEncoder(ObservedEncoder):
            def forward(self, values):
                with torch.no_grad():
                    self.offset.add_(1.0)
                return super().forward(values)

        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        with self.assertRaisesRegex(ValueError, "changed encoder state"):
            fit_matched_clean_references(self.contract, self.batch(), MutatingEncoder(128), ObservedEncoder(128))
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), deterministic)

    def test_scoring_uses_mean_of_five_own_reference_window_distances(self):
        pair = self.pair()
        batch = self.batch(role="model_selection_source")
        scored = score_matched_clean_windows(pair, batch)
        self.assertEqual(len(scored.rows_by_arm), 2)
        for arm, rows, records in zip(pair.arms, scored.rows_by_arm, scored.records_by_arm):
            embeddings = arm.model.inputs[-1].mean(dim=(1, 2, 3)).numpy()[:, None] + arm.model.offset.detach().numpy()[None, :]
            for index, (reference, row, record) in enumerate(zip(arm.references, rows, records)):
                differences = embeddings[index * 5:(index + 1) * 5].astype(np.float64) - reference.center
                expected = np.mean(np.einsum("ij,jk,ik->i", differences, reference.precision, differences))
                self.assertAlmostEqual(record.score, expected, places=7)
                self.assertEqual(row["score"], record.score)
                self.assertEqual(row["window_count"], 5)
                self.assertEqual(row["score_standardization"], "none")
                self.assertEqual(row["reference_fit_role"], FIT_ROLE)
                self.assertEqual(row["arm_id"], arm.arm_id)

    def test_frozen_model_normalizer_and_reference_mutations_are_rejected(self):
        for field in ("model", "normalizer", "reference", "features"):
            pair = self.pair()
            if field == "model":
                with torch.no_grad():
                    pair.arms[0].model.offset.add_(1.0)
            else:
                array = {"normalizer": pair.standardizer.mean, "reference": pair.arms[0].references[0].center, "features": pair.training.features}[field]
                array.setflags(write=True)
                array.flat[0] += 1.0
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed"):
                score_matched_clean_windows(pair, self.batch(role="model_selection_source"))

    def test_training_and_scoring_parent_lineage_overlap_is_rejected(self):
        pair = self.pair(self.batch(lineages={"00": "synthetic-session-a"}))
        with self.assertRaisesRegex(ValueError, "overlap"):
            score_matched_clean_windows(pair, self.batch(role="model_selection_source", lineages={"02": "synthetic-session-a"}))
        batch = self.batch(role="model_selection_source")
        for field in ("parent_ids", "parent_hashes"):
            overlapping = replace(batch, **{field: getattr(pair.training, field)})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "overlap"):
                score_matched_clean_windows(pair, overlapping)

    def test_thresholds_use_same_clean_calibration_normals_and_own_scores(self):
        pair = self.pair()
        with patch("argus.models.matched_reference_b5.fit_section_references", side_effect=AssertionError("Calibration must not refit references")):
            scored = score_matched_clean_windows(pair, self.batch(role="threshold_calibration_source"))
            thresholds = fit_matched_normal_thresholds(scored)
        self.assertEqual(thresholds[0]["input_record_ids_sha256"], thresholds[1]["input_record_ids_sha256"])
        for threshold, arm, records in zip(thresholds, pair.arms, scored.records_by_arm):
            self.assertEqual(threshold["arm_id"], arm.arm_id)
            self.assertEqual(threshold["reference_sha256"], arm.references_sha256)
            self.assertEqual(threshold["calibration_record_count"], 3)
            self.assertEqual(threshold["allowed_false_positive_count"], 0)
            self.assertEqual(threshold["threshold"], np.nextafter(max(row.score for row in records), np.inf))

    def test_thresholds_reject_anomalies_selection_and_unpaired_records(self):
        pair = self.pair()
        for role, condition in (("threshold_calibration_source", "anomaly"), ("model_selection_source", "normal")):
            scored = score_matched_clean_windows(pair, self.batch(role=role, condition=condition))
            with self.subTest(role=role, condition=condition), self.assertRaisesRegex(ValueError, "calibration normals"):
                fit_matched_normal_thresholds(scored)
        scored = score_matched_clean_windows(pair, self.batch(role="threshold_calibration_source"))
        for changed in (scored.records_by_arm[1][:-1], tuple(reversed(scored.records_by_arm[1])),
                        (replace(scored.records_by_arm[1][0], section="02"), *scored.records_by_arm[1][1:])):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "pairing or metadata"):
                fit_matched_normal_thresholds(replace(scored, records_by_arm=(scored.records_by_arm[0], changed)))

    def test_changed_encoder_after_scoring_cannot_fit_thresholds(self):
        pair = self.pair()
        scored = score_matched_clean_windows(pair, self.batch(role="threshold_calibration_source"))
        with torch.no_grad():
            pair.arms[1].model.offset.add_(1.0)
        with patch("argus.models.matched_reference_b5.fit_conservative_normal_threshold", side_effect=AssertionError("State check must precede fitting")), self.assertRaisesRegex(ValueError, "state changed"):
            fit_matched_normal_thresholds(scored)

    def test_changed_reference_count_cannot_change_fitting_unit(self):
        pair = self.pair()
        arm = pair.arms[0]
        modified = replace(arm, references=(replace(arm.references[0], training_embedding_count=1), *arm.references[1:]))
        with self.assertRaisesRegex(ValueError, "fitting-unit counts"):
            score_matched_clean_windows(replace(pair, arms=(modified, pair.arms[1])), self.batch(role="model_selection_source"))

    def test_determinism_warn_only_setting_is_restored(self):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            pair = self.pair()
            scored = score_matched_clean_windows(pair, self.batch(role="threshold_calibration_source"))
            fit_matched_normal_thresholds(scored)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    def test_repeat_fitting_is_exact_and_preserves_global_rng(self):
        state = torch.random.get_rng_state().clone()
        first, second = self.pair(), self.pair()
        self.assertEqual(first.training.lineage_sha256, second.training.lineage_sha256)
        self.assertEqual([arm.references_sha256 for arm in first.arms], [arm.references_sha256 for arm in second.arms])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_actual_configured_b5_encoders_fit_and_score_without_training(self):
        with torch.random.fork_rng():
            torch.manual_seed(self.contract.synthetic_seeds["control_initialization_seed"])
            control = CompactSectionEncoder(self.contract.model)
            torch.manual_seed(self.contract.synthetic_seeds["treatment_initialization_seed"])
            treatment = CompactSectionEncoder(self.contract.model)
        pair = fit_matched_clean_references(self.contract, self.batch(), control, treatment)
        scored = score_matched_clean_windows(pair, self.batch(role="threshold_calibration_source"))
        thresholds = fit_matched_normal_thresholds(scored)
        self.assertEqual(len(thresholds), 2)
        self.assertEqual(pair.arms[0].references[0].center.shape, (128,))
        self.assertTrue(all(np.isfinite(record.score) for records in scored.records_by_arm for record in records))


if __name__ == "__main__":
    unittest.main()
