"""Three-cohort orchestration witnesses; all inputs are generated fixtures."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from argus.data.leakage import RecordingIdentity
from argus.models.matched_reference_b5 import clean_feature_sha256, validate_clean_window_batch
import argus.models.matched_reference_comparison as comparison


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml"


class FixtureEncoder(nn.Module):
    def __init__(self, offset=0.0):
        super().__init__()
        self.offset = nn.Parameter(torch.full((128,), offset))

    def forward(self, values):
        embedding = values.mean(dim=(1, 2, 3))[:, None] + self.offset[None, :]
        return torch.zeros((len(values), 3)), embedding


class MatchedComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = comparison.load_comparison_smoke_spec(CONFIG, ROOT)

    def setUp(self):
        self.cohorts = comparison.generate_comparison_fixtures(self.spec)

    def run_comparison(self, cohorts=None):
        return comparison.compare_matched_reference_cohorts(
            self.spec.contract, cohorts or self.cohorts,
            FixtureEncoder(), FixtureEncoder(2.0),
        )

    def rebuild_batch(self, batch, overrides, payload_overrides=None):
        """Admit altered synthetic parents through the actual lineage boundary."""
        rows, parents, payloads, counts = [], {}, {}, {}
        for original in batch.rows:
            row = {**dict(original), **overrides.get(original["parent_file_id"], {})}
            parent_id = row["parent_file_id"]
            payload = (payload_overrides or {}).get(parent_id, parent_id.encode("ascii"))
            row["parent_file_sha256"] = hashlib.sha256(payload).hexdigest()
            row["artifact_id"] = f"{parent_id}:window:{row['window_index']}"
            parents[parent_id] = RecordingIdentity(
                parent_id, f"{parent_id}.fixture", row["parent_file_sha256"],
                row["section"], row["domain"], "synthetic", "synthetic",
                row["condition_label"], row["parent_recording_lineage"], "none",
                row["inherited_split_role"], row["inherited_access_class"],
            )
            payloads[parent_id], counts[parent_id] = payload, row["parent_sample_count"]
            rows.append(row)
        return validate_clean_window_batch(
            self.spec.contract, batch.features, rows, parents=parents,
            parent_bytes=payloads, parent_sample_counts=counts,
            expected_features_sha256=clean_feature_sha256(batch.features),
        )

    def assert_rejected_before_fitting(self, cohorts, message):
        with patch.object(comparison, "fit_matched_clean_references", side_effect=AssertionError("No reference fitting before complete preflight")) as fit, self.assertRaisesRegex(ValueError, message):
            self.run_comparison(cohorts)
        fit.assert_not_called()

    def test_success_checks_all_three_roles_and_retains_paired_scores(self):
        result = self.run_comparison()
        self.assertEqual([entry.role for entry in result.cohorts], [
            "model_train_source_normal", "threshold_calibration_source", "model_selection_source",
        ])
        self.assertEqual([len(entry.parent_ids) for entry in result.cohorts], [3, 3, 6])
        self.assertEqual([entry.window_count for entry in result.cohorts], [15, 15, 30])
        self.assertEqual(len(result.thresholds), 2)
        self.assertEqual(result.thresholds[0]["input_record_ids_sha256"], result.thresholds[1]["input_record_ids_sha256"])
        for arm, threshold, records in zip(result.pair.arms, result.thresholds, result.selection_scores.records_by_arm):
            self.assertEqual(threshold["arm_id"], arm.arm_id)
            self.assertEqual(len(records), 6)
            self.assertEqual({record.label for record in records}, {0, 1})
            self.assertTrue(all(np.isfinite(record.score) for record in records))

    def test_controller_orders_reference_fit_calibration_fit_and_selection(self):
        calls = []
        original_fit = comparison.fit_matched_clean_references
        original_score = comparison.score_matched_clean_windows
        original_threshold = comparison.fit_matched_normal_thresholds

        def fit(*args):
            calls.append("references")
            return original_fit(*args)

        def score(pair, batch):
            calls.append("calibration_scores" if batch is self.cohorts.calibration else "selection_scores")
            return original_score(pair, batch)

        def threshold(*args):
            calls.append("thresholds")
            return original_threshold(*args)

        with patch.object(comparison, "fit_matched_clean_references", side_effect=fit), patch.object(comparison, "score_matched_clean_windows", side_effect=score), patch.object(comparison, "fit_matched_normal_thresholds", side_effect=threshold):
            self.run_comparison()
        self.assertEqual(calls, ["references", "calibration_scores", "thresholds", "selection_scores"])

    def test_all_pairwise_parent_id_overlap_is_rejected_before_fitting(self):
        for left, right in (("training", "calibration"), ("training", "selection"), ("calibration", "selection")):
            original = getattr(self.cohorts, right)
            source_id = next(iter(getattr(self.cohorts, left).parent_ids))
            target_id = next(iter(original.parent_ids))
            changed = self.rebuild_batch(original, {target_id: {"parent_file_id": source_id}})
            with self.subTest(pair=(left, right)):
                self.assert_rejected_before_fitting(replace(self.cohorts, **{right: changed}), f"{left}/{right} parent ID overlap")

    def test_calibration_selection_byte_alias_is_rejected_before_fitting(self):
        selected_id = next(iter(self.cohorts.selection.parent_ids))
        calibration_id = next(iter(self.cohorts.calibration.parent_ids))
        alias = self.rebuild_batch(self.cohorts.selection, {}, {selected_id: calibration_id.encode("ascii")})
        self.assert_rejected_before_fitting(replace(self.cohorts, selection=alias), "calibration/selection parent SHA-256 overlap")

    def test_calibration_selection_known_lineage_overlap_is_rejected(self):
        selected_id = next(iter(self.cohorts.selection.parent_ids))
        shared_lineage = next(iter(self.cohorts.calibration.known_parent_lineages))
        changed = self.rebuild_batch(self.cohorts.selection, {selected_id: {"parent_recording_lineage": shared_lineage}})
        self.assert_rejected_before_fitting(replace(self.cohorts, selection=changed), "calibration/selection known recording lineage overlap")

    def test_unknown_lineages_are_not_treated_as_one_shared_session(self):
        batches = {}
        for name in comparison.COHORT_ROLES:
            original = getattr(self.cohorts, name)
            batches[name] = self.rebuild_batch(original, {parent: {"parent_recording_lineage": "unknown"} for parent in original.parent_ids})
        identities = comparison.validate_comparison_cohorts(self.spec.contract, comparison.ComparisonCohorts(**batches))
        self.assertTrue(all(not identity.known_lineages for identity in identities))

    def test_stale_identity_index_cannot_hide_overlap(self):
        altered = replace(self.cohorts.selection, parent_hashes=frozenset({"a" * 64}))
        self.assert_rejected_before_fitting(replace(self.cohorts, selection=altered), "identity index differs")

    def test_wrong_roles_and_calibration_anomalies_fail_before_fitting(self):
        self.assert_rejected_before_fitting(replace(self.cohorts, calibration=self.cohorts.selection), "calibration cohort")
        self.assert_rejected_before_fitting(replace(self.cohorts, selection=self.cohorts.training), "selection cohort")
        parent = next(iter(self.cohorts.calibration.parent_ids))
        changed = self.rebuild_batch(self.cohorts.calibration, {parent: {"condition_label": "anomaly", "label": 1}})
        self.assert_rejected_before_fitting(replace(self.cohorts, calibration=changed), "normals only")

    def test_protected_selection_role_fails_before_reading_selection_features(self):
        class Unreadable:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Protected feature array must not be read")

        rows = tuple(MappingProxyType({**row, "inherited_split_role": "final_source_test"}) for row in self.cohorts.selection.rows)
        changed = replace(self.cohorts.selection, rows=rows, features=Unreadable())
        self.assert_rejected_before_fitting(replace(self.cohorts, selection=changed), "selection cohort")

    def test_non_finite_or_changed_selection_features_fail_before_fitting(self):
        for value in (np.nan, np.inf, 123.0):
            features = self.cohorts.selection.features.copy()
            features[0, 0, 0] = value
            changed = replace(self.cohorts.selection, features=features)
            with self.subTest(value=value):
                self.assert_rejected_before_fitting(replace(self.cohorts, selection=changed), "snapshot changed")

    def test_changed_cohort_after_calibration_scores_blocks_threshold_fit(self):
        original = comparison.score_matched_clean_windows

        def score(pair, batch):
            result = original(pair, batch)
            if batch is self.cohorts.calibration:
                self.cohorts.selection.features.setflags(write=True)
                self.cohorts.selection.features[0, 0, 0] += 1.0
            return result

        with patch.object(comparison, "score_matched_clean_windows", side_effect=score), patch.object(comparison, "fit_matched_normal_thresholds", side_effect=AssertionError("Recheck cohorts before threshold fitting")), self.assertRaisesRegex(ValueError, "snapshot changed"):
            self.run_comparison()

    def test_smoke_config_rejects_execution_training_source_and_hash_changes(self):
        text = CONFIG.read_text(encoding="utf-8")
        component_hash = hashlib.sha256((ROOT / comparison.SOURCE_PATHS["component"]).read_bytes()).hexdigest()
        edits = (
            ("real_data_execution_enabled = false", "real_data_execution_enabled = true"),
            ("real_data_execution_enabled = false", "real_data_execution_enabled = 0"),
            ("train_encoders = false", "train_encoders = true"),
            ("parents_per_section_and_class = 1", "parents_per_section_and_class = 2"),
            ('component_path = "src/argus/models/matched_reference_b5.py"', 'component_path = "data/raw/protected.fixture"'),
            (f'component_sha256 = "{component_hash}"', 'component_sha256 = "' + '0' * 64 + '"'),
        )
        for old, new in edits:
            with self.subTest(edit=new), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.toml"
                path.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    comparison.load_comparison_smoke_spec(path, ROOT)

    def test_config_argument_cannot_open_a_data_or_result_file(self):
        for relative in ("data/raw/forbidden.toml", "results/forbidden.toml", "outputs/forbidden.toml", "data/raw/forbidden.wav"):
            with self.subTest(relative=relative), patch.object(Path, "read_bytes", side_effect=AssertionError("Reject data paths before reading")), self.assertRaisesRegex(ValueError, "outside data/results/outputs"):
                comparison.load_comparison_smoke_spec(ROOT / relative, ROOT)

    def test_smoke_receipt_is_repeatable_and_has_no_research_acceptance(self):
        rng_before = torch.random.get_rng_state().clone()
        first = comparison.run_comparison_smoke(self.spec)
        second = comparison.run_comparison_smoke(self.spec)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        self.assertEqual(first["evidence_kind"], "synthetic_software_mechanics_only")
        self.assertIs(first["encoder_training_performed"], False)
        self.assertIs(first["real_data_execution_enabled"], False)
        self.assertIs(first["scientific_acceptance_evaluated"], False)
        self.assertIs(first["gate0_passed"], False)
        self.assertEqual(len(first["arms"]), 2)
        json.dumps(first, allow_nan=False)

    def test_cli_accepts_no_dataset_or_checkpoint_argument(self):
        script = ROOT / "scripts/run_matched_reference_comparison_smoke.py"
        result = subprocess.run([sys.executable, "-B", str(script), "--dataset", "forbidden.fixture"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)


if __name__ == "__main__":
    unittest.main()
