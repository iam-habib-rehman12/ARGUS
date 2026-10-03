"""Tests for the Day 30 split-safe, deterministic noise pipeline."""

from __future__ import annotations

from dataclasses import replace
import json
import csv
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.audio.augmentation_pipeline import (
    TRAIN_ROLE,
    augment_training_window,
    clean_training_view,
    derive_noisy_evaluation_condition,
    load_noise_pipeline_spec,
    make_synthetic_noise_source,
    run_noise_pipeline_smoke,
    validate_augmentation_provenance,
    waveform_sha256,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/augmentation/day30_noise_pipeline_smoke_v1.toml"


def example(parent_id: str = "train-a", role: str = TRAIN_ROLE) -> dict[str, object]:
    return {
        "parent_recording_id": parent_id,
        "parent_recording_sha256": (parent_id.encode("utf-8").hex() * 4)[:64].ljust(64, "0"),
        "parent_recording_lineage": f"lineage:{parent_id}",
        "split_role": role,
        "window_index": 2,
        "start_sample": 4096,
        "end_sample": 6144,
        "sample_rate_hz": 16000,
    }


class AugmentationPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_noise_pipeline_spec(CONFIG, ROOT)
        self.train_noise = make_synthetic_noise_source(
            self.spec.train_noise_source_id,
            "augmentation_noise_train_only",
            self.spec.train_noise_seed,
            self.spec.sample_rate_hz,
            self.spec.train_noise_sample_count,
            0.95,
        )
        time = np.arange(2048, dtype=np.float64) / self.spec.sample_rate_hz
        self.clean = (0.45 * np.sin(2 * np.pi * 233 * time)).astype(np.float32)

    def test_pinned_split_and_leakage_report_are_verified_without_audio(self) -> None:
        self.assertEqual(self.spec.split_csv_sha256, "80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e")
        self.assertEqual(self.spec.training_seed, 22082026)
        leakage = json.loads(self.spec.leakage_report_path.read_text(encoding="utf-8"))
        self.assertEqual(leakage["overall_status"], "pass_with_known_lineage_limitation")
        self.assertTrue(any("parent-recording lineage is unknown" in item for item in leakage["known_limitations"]))

    def test_train_augmentation_is_repeatable_and_hits_requested_snr(self) -> None:
        record = example()
        always_apply = replace(self.spec, train_probability=1.0)
        first = augment_training_window(self.clean, record, self.train_noise, always_apply, epoch=3, view_index=1)
        second = augment_training_window(self.clean, record, self.train_noise, always_apply, epoch=3, view_index=1)
        self.assertTrue(first.provenance["augmentation_applied"])
        self.assertEqual(first.provenance, second.provenance)
        np.testing.assert_array_equal(first.waveform, second.waveform)
        self.assertLessEqual(float(first.provenance["snr_error_db"]), self.spec.maximum_snr_error_db)
        self.assertEqual(first.provenance["split_role"], TRAIN_ROLE)
        self.assertEqual(first.provenance["noise_source_role"], "augmentation_noise_train_only")
        self.assertEqual(first.provenance["noise_source_seed"], self.train_noise.seed)
        self.assertGreaterEqual(float(first.provenance["augmentation_probability_draw"]), 0.0)
        self.assertLess(float(first.provenance["augmentation_probability_draw"]), 1.0)
        self.assertEqual(first.provenance["derived_waveform_sha256"], waveform_sha256(first.waveform))

    def test_zero_probability_yields_an_exact_clean_copy(self) -> None:
        never_apply = replace(self.spec, train_probability=0.0)
        result = augment_training_window(self.clean, example(), self.train_noise, never_apply, epoch=0, view_index=0)
        self.assertFalse(result.provenance["augmentation_applied"])
        np.testing.assert_array_equal(result.waveform, self.clean)

    def test_train_transform_rejects_validation_and_non_train_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "only on model_train_source_normal"):
            augment_training_window(self.clean, example(role="normal_validation_source"), self.train_noise, self.spec, epoch=0, view_index=0)
        wrong_role = make_synthetic_noise_source("test-source", "augmentation_noise_test_only", 77, 16000, 65536, 0.95)
        with self.assertRaisesRegex(ValueError, "non-training noise source"):
            augment_training_window(self.clean, example(), wrong_role, self.spec, epoch=0, view_index=0)

    def test_parent_window_bounds_must_match_exact_sample_count(self) -> None:
        wrong_bounds = example()
        wrong_bounds["end_sample"] = int(wrong_bounds["end_sample"]) + 1
        with self.assertRaisesRegex(ValueError, "length differs from its recorded parent sample bounds"):
            augment_training_window(self.clean, wrong_bounds, self.train_noise, self.spec, epoch=0, view_index=0)

    def test_clean_training_view_preserves_waveform_and_requires_train_role(self) -> None:
        before = waveform_sha256(self.clean)
        view = clean_training_view(self.clean, example())
        self.assertFalse(view.provenance["augmentation_applied"])
        self.assertEqual(view.provenance["rng_seed"], "none")
        self.assertEqual(view.provenance["parent_waveform_sha256"], before)
        np.testing.assert_array_equal(self.clean, view.waveform)
        with self.assertRaises(ValueError):
            clean_training_view(self.clean, example(role="model_selection_source"))

    def test_noisy_development_condition_is_separate_and_does_not_mutate_clean(self) -> None:
        evaluation_noise = make_synthetic_noise_source(
            self.spec.test_noise_source_id, "augmentation_noise_test_only",
            self.spec.test_noise_seed, 16000, self.spec.test_noise_sample_count, 0.95,
        )
        record = example("dev-test-a", "model_selection_source")
        original_hash = waveform_sha256(self.clean)
        result = derive_noisy_evaluation_condition(
            self.clean, record, evaluation_noise, 6.0, self.spec,
            condition_id="synthetic-white-6db",
        )
        self.assertEqual(waveform_sha256(self.clean), original_hash)
        self.assertNotEqual(waveform_sha256(result.waveform), original_hash)
        self.assertEqual(result.provenance["artifact_kind"], "derived_noisy_test_condition")
        self.assertEqual(result.provenance["split_role"], "model_selection_source")
        self.assertEqual(result.provenance["noise_source_role"], "augmentation_noise_test_only")

    def test_final_primary_test_derivation_is_rejected_by_default(self) -> None:
        evaluation_noise = make_synthetic_noise_source(
            self.spec.test_noise_source_id, "augmentation_noise_test_only",
            self.spec.test_noise_seed, 16000, self.spec.test_noise_sample_count, 0.95,
        )
        with self.assertRaisesRegex(ValueError, "not authorized"):
            derive_noisy_evaluation_condition(
                self.clean, example("final-a", "final_source_test"), evaluation_noise,
                6.0, self.spec, condition_id="derived-final-6db",
            )

    def test_provenance_rejects_same_parent_crossing_split_roles(self) -> None:
        first = clean_training_view(self.clean, example("same-parent", TRAIN_ROLE)).provenance
        second = dict(first)
        second["artifact_id"] = "different-artifact"
        second["artifact_kind"] = "derived_noisy_test_condition"
        second["split_role"] = "model_selection_source"
        with self.assertRaisesRegex(ValueError, "crosses split roles"):
            validate_augmentation_provenance([first, second])

    def test_provenance_rejects_known_lineage_crossing_roles(self) -> None:
        train_row = clean_training_view(self.clean, example("train-lineage-a", TRAIN_ROLE)).provenance
        evaluation_noise = make_synthetic_noise_source(
            self.spec.test_noise_source_id, "augmentation_noise_test_only",
            self.spec.test_noise_seed, 16000, self.spec.test_noise_sample_count, 0.95,
        )
        eval_example = example("eval-lineage-a", "model_selection_source")
        eval_example["parent_recording_lineage"] = "lineage:train-lineage-a"
        eval_row = derive_noisy_evaluation_condition(
            self.clean, eval_example, evaluation_noise, 6.0, self.spec,
            condition_id="independent-condition",
        ).provenance
        with self.assertRaisesRegex(ValueError, "lineage crosses split roles"):
            validate_augmentation_provenance([train_row, eval_row])

    def test_smoke_report_and_provenance_bytes_are_deterministic_and_honest(self) -> None:
        first_report, first_csv = run_noise_pipeline_smoke(CONFIG, ROOT)
        second_report, second_csv = run_noise_pipeline_smoke(CONFIG, ROOT)
        self.assertEqual(first_report, second_report)
        self.assertEqual(first_csv, second_csv)
        rows = list(csv.DictReader(StringIO(first_csv.decode("utf-8"))))
        clean_parents = {row["parent_recording_id"] for row in rows if row["condition_id"] == "clean_training"}
        augmented_parents = {row["parent_recording_id"] for row in rows if row["condition_id"] == "snr_augmented_training"}
        self.assertEqual(clean_parents, augmented_parents)
        self.assertEqual(len(clean_parents), self.spec.training_example_count)
        self.assertTrue(all(row["split_role"] == TRAIN_ROLE for row in rows if row["condition_id"] in {"clean_training", "snr_augmented_training"}))
        self.assertEqual(first_report["evidence_type"], "synthetic_noise_pipeline_validation_only")
        self.assertFalse(first_report["scope_guard"]["dataset_audio_loaded"])
        self.assertFalse(first_report["scope_guard"]["model_trained"])
        self.assertTrue(first_report["evaluation_conditions"]["primary_clean_evaluation_immutable"])
        self.assertTrue(first_report["evaluation_conditions"]["synthetic_draws_are_not_unseen_noise_domains"])
        self.assertEqual(first_report["known_split_limitations"]["parent_recording_lineage"], "not evaluable; all source lineage is unknown in the frozen split")

    def test_immutable_hash_drift_fails_closed(self) -> None:
        config_text = CONFIG.read_text(encoding="utf-8").replace(
            "80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e",
            "0" * 64,
        )
        # The config loader intentionally refuses external config roots, so a
        # copied temporary config first fails closed on repository containment.
        with tempfile.TemporaryDirectory(dir=CONFIG.parent) as temp:
            outside = Path(temp) / "config.toml"
            outside.write_text(config_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Frozen split_csv identity mismatch"):
                load_noise_pipeline_spec(outside, ROOT)


if __name__ == "__main__":
    unittest.main()
