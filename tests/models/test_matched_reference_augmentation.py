"""Generated-only integrity and integration checks for the waveform bridge."""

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

from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
import argus.models.matched_reference_augmentation as bridge
from argus.models.matched_reference_b5 import clean_feature_sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml"


class GeneratedAugmentationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = bridge.load_augmentation_bridge_spec(CONFIG, ROOT)
        cls.fixtures = bridge.generate_waveform_fixtures()
        cls.cohorts, cls.waveforms, cls.noise = bridge.prepare_waveform_cohorts(cls.spec, cls.fixtures)

    def provider(self, **kwargs):
        return bridge.GeneratedEpochProvider(self.spec, self.cohorts, self.fixtures,
                                             self.waveforms, self.noise, bridge.PAIRED_SEEDS[0], **kwargs)

    def changed_parent(self, name, change):
        parents = list(self.fixtures.cohorts[name])
        parents[0] = replace(parents[0], identity=replace(parents[0].identity, **change))
        return replace(self.fixtures, cohorts=MappingProxyType({**self.fixtures.cohorts, name: tuple(parents)}))

    def assert_preflight_rejects(self, fixtures):
        with patch.object(bridge, "_decode", side_effect=AssertionError("Preflight before decoding")), \
                patch.object(bridge, "extract_logmel_matrix", side_effect=AssertionError("Preflight before features")), \
                self.assertRaises(ValueError):
            bridge.prepare_waveform_cohorts(self.spec, fixtures)

    def test_protected_roles_and_training_anomalies_fail_before_decode(self):
        for role in ("normal_validation_source", "reserved_target_adaptation_normal", "final_source_test", "final_target_test"):
            with self.subTest(role=role):
                self.assert_preflight_rejects(self.changed_parent("training", {"split_role": role}))
        self.assert_preflight_rejects(self.changed_parent("training", {"condition_label": "anomaly"}))

    def test_cross_cohort_id_hash_and_session_aliases_fail_before_decode(self):
        source = self.fixtures.cohorts["training"][0].identity
        for field in ("file_id", "file_sha256", "parent_recording_lineage"):
            with self.subTest(field=field):
                self.assert_preflight_rejects(self.changed_parent("calibration", {field: getattr(source, field)}))

    def test_duplicate_or_missing_parent_grid_fails_before_decode(self):
        source = self.fixtures.cohorts["training"][1].identity
        self.assert_preflight_rejects(self.changed_parent("training", {"file_id": source.file_id}))
        self.assert_preflight_rejects(replace(self.fixtures, cohorts={"training": self.fixtures.cohorts["training"]}))

    def test_noise_parent_archive_hash_overlap_and_wrong_role_fail_before_decode(self):
        source = self.fixtures.training_noise.identity
        for field in ("noise_id", "file_sha256", "archive_group_id"):
            with self.subTest(field=field):
                noise = replace(self.fixtures.reserved_noise, identity=replace(self.fixtures.reserved_noise.identity, **{field: getattr(source, field)}))
                self.assert_preflight_rejects(replace(self.fixtures, reserved_noise=noise))
        noise = replace(self.fixtures.training_noise, identity=replace(source, assigned_role="augmentation_noise_eval_only"))
        self.assert_preflight_rejects(replace(self.fixtures, training_noise=noise))

    def test_wav_hash_count_and_truncation_are_checked(self):
        parent = self.fixtures.cohorts["training"][0]
        for payload, digest, count in ((parent.wav_bytes, "0" * 64, 160000),
                                      (parent.wav_bytes, parent.identity.file_sha256, 159999),
                                      (parent.wav_bytes[:-2], hashlib.sha256(parent.wav_bytes[:-2]).hexdigest(), 160000)):
            with self.subTest(count=count, length=len(payload)), self.assertRaises(ValueError):
                bridge._decode(payload, digest, count)

    def test_lineage_guard_precedes_feature_extraction(self):
        with patch.object(bridge, "validate_derivative_records", side_effect=ValueError("lineage rejected")), \
                patch.object(bridge, "extract_logmel_matrix", side_effect=AssertionError("Never extract")), \
                self.assertRaisesRegex(ValueError, "lineage rejected"):
            bridge.prepare_waveform_cohorts(self.spec, self.fixtures)

    def test_clean_features_come_from_verified_pcm_and_five_fixed_windows(self):
        kernel = make_logmel_kernel(self.spec.features)
        for name in bridge.COHORT_ROLES:
            batch = getattr(self.cohorts, name)
            for index, row in enumerate(batch.rows):
                parent = self.waveforms[row["parent_file_id"]]
                self.assertEqual(row["parent_sample_count"], len(parent))
                self.assertEqual(row["end_sample"] - row["start_sample"], 32000)
                expected = extract_logmel_matrix(parent[row["start_sample"]:row["end_sample"]], self.spec.features, kernel).astype(np.float32)
                np.testing.assert_array_equal(batch.features[index], expected)

    def test_probability_zero_preserves_exact_clean_features(self):
        provider = self.provider(probability=0.0)
        np.testing.assert_array_equal(provider(0), self.cohorts.training.features)
        self.assertTrue(all(not parent["augmentation_applied"] for parent in provider.epochs[0]["parents"]))

    def test_epoch_mixtures_repeat_and_preserve_noise_bounds_and_clean_cohorts(self):
        left, right = self.provider(), self.provider()
        calibration_hash = self.cohorts.calibration.features_sha256
        selection_hash = self.cohorts.selection.features_sha256
        mixed_count = 0
        for epoch in range(12):
            np.testing.assert_array_equal(left(epoch), right(epoch))
            self.assertEqual(left.epochs[-1], right.epochs[-1])
            for parent in left.epochs[-1]["parents"]:
                self.assertEqual(parent["inherited_split_role"], "model_train_source_normal")
                if parent["augmentation_applied"]:
                    mixed_count += 1
                    self.assertEqual(parent["noise_inherited_role"], "augmentation_noise_train_only")
                    self.assertEqual(parent["noise_end_sample"] - parent["noise_start_sample"], 160000)
                    self.assertLessEqual(parent["noise_end_sample"], 320000)
                    self.assertIn(parent["requested_snr_db"], bridge.RECIPE["snr_db"])
                    self.assertLessEqual(parent["absolute_snr_error_db"], 1e-5)
                    self.assertLessEqual(parent["peak_after_mix"], 0.99)
        self.assertGreater(mixed_count, 0)
        self.assertLess(mixed_count, 36)
        self.assertEqual(clean_feature_sha256(self.cohorts.calibration.features), calibration_hash)
        self.assertEqual(clean_feature_sha256(self.cohorts.selection.features), selection_hash)

    def test_invalid_seed_probability_and_epoch_order_are_rejected(self):
        for seed in (True, 1, 22082029):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                bridge.GeneratedEpochProvider(self.spec, self.cohorts, self.fixtures, self.waveforms, self.noise, seed)
        for probability in (False, 1.0, -0.5):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                self.provider(probability=probability)
        provider = self.provider()
        for epoch in (True, -1, 1, 12):
            with self.subTest(epoch=epoch), self.assertRaises(ValueError):
                provider(epoch)
        provider(0)
        with self.assertRaises(ValueError):
            provider(0)

    def test_waveform_mutation_is_rejected_before_mixing(self):
        waveforms = dict(self.waveforms)
        key = self.fixtures.cohorts["training"][0].identity.file_id
        waveforms[key] = waveforms[key].copy()
        provider = bridge.GeneratedEpochProvider(self.spec, self.cohorts, self.fixtures, waveforms, self.noise, bridge.PAIRED_SEEDS[0])
        waveforms[key][0] += 0.1
        with patch.object(bridge, "mix_at_snr", side_effect=AssertionError("Never mix")), self.assertRaisesRegex(ValueError, "snapshot changed"):
            provider(0)

    def test_preloaded_waveform_and_noise_cannot_bypass_parent_bytes(self):
        waveforms = dict(self.waveforms)
        key = self.fixtures.cohorts["training"][0].identity.file_id
        waveforms[key] = waveforms[key] + np.float32(0.01)
        with self.assertRaisesRegex(ValueError, "verified parent bytes"):
            bridge.GeneratedEpochProvider(self.spec, self.cohorts, self.fixtures, waveforms, self.noise, bridge.PAIRED_SEEDS[0])
        with self.assertRaisesRegex(ValueError, "verified training parent"):
            bridge.GeneratedEpochProvider(self.spec, self.cohorts, self.fixtures, self.waveforms, self.noise + np.float32(0.01), bridge.PAIRED_SEEDS[0])

    def test_config_protected_paths_scope_recipe_and_hash_drift_reject(self):
        for relative in ("data/forbidden.toml", "results/forbidden.toml", "outputs/forbidden.toml", "config.wav"):
            with self.subTest(relative=relative), patch.object(Path, "read_bytes", side_effect=AssertionError("Never read")), self.assertRaises(ValueError):
                bridge.load_augmentation_bridge_spec(ROOT / relative, ROOT)
        original = CONFIG.read_text()
        for before, after in (("real_data_execution_enabled = false", "real_data_execution_enabled = true"),
                              ("augmentation_probability = 0.5", "augmentation_probability = 1.0"),
                              ("fixed_epochs = 12", "fixed_epochs = 13")):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.toml"
                path.write_text(original.replace(before, after), encoding="utf-8")
                with self.assertRaises(ValueError):
                    bridge.load_augmentation_bridge_spec(path, ROOT)
        with patch.object(bridge.hashlib, "sha256") as digest:
            digest.return_value.hexdigest.return_value = "0" * 64
            with self.assertRaises(ValueError):
                bridge.load_augmentation_bridge_spec(CONFIG, ROOT)

    def test_missing_provider_epochs_reject_before_reference_fitting(self):
        def incomplete(cache, indices, labels, normalizer, model, *, progress, epoch_training_features):
            if epoch_training_features is not None:
                epoch_training_features(0)
            return None

        with patch.object(bridge, "train_streaming_compact_cnn", side_effect=incomplete), \
                patch.object(bridge, "compare_matched_reference_cohorts", side_effect=AssertionError("Never fit references")), \
                self.assertRaisesRegex(ValueError, "incomplete epoch"):
            bridge.train_generated_pair(self.spec, self.cohorts, self.fixtures, self.waveforms, self.noise, bridge.PAIRED_SEEDS[0])

    def test_exception_restores_rng_threads_and_deterministic_warning_state(self):
        rng = torch.random.get_rng_state().clone()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()

        def fail(*args, **kwargs):
            torch.manual_seed(987)
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(True, warn_only=True)
            raise RuntimeError("synthetic training failure")

        with patch.object(bridge, "train_streaming_compact_cnn", side_effect=fail), \
                self.assertRaisesRegex(RuntimeError, "synthetic training failure"):
            bridge.train_generated_pair(self.spec, self.cohorts, self.fixtures, self.waveforms, self.noise, bridge.PAIRED_SEEDS[0])
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), deterministic)
        self.assertEqual(torch.is_deterministic_algorithms_warn_only_enabled(), warn)

    def test_three_seed_real_b5_bridge_and_cli_repeat_with_restored_rng(self):
        old_rng = torch.random.get_rng_state().clone()
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        receipt = bridge.run_augmentation_bridge_smoke(self.spec)
        self.assertTrue(torch.equal(old_rng, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), old_threads)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), old_deterministic)
        self.assertEqual(torch.is_deterministic_algorithms_warn_only_enabled(), old_warn)
        self.assertEqual([check["seed"] for check in receipt["paired_checks"]], list(bridge.PAIRED_SEEDS))
        for check in receipt["paired_checks"]:
            self.assertEqual(check["reference_input_condition"], "clean")
            self.assertEqual(len(check["provider_epochs"]), 12)
            self.assertEqual(check["reference_training_features_sha256"], self.cohorts.training.features_sha256)
            for arm in check["arms"]:
                self.assertEqual(len(arm["loss_curve"]), 12)
                self.assertNotEqual(arm["model_sha256"], check["initial_model_sha256"])
                self.assertEqual(len(arm["selection_recording_scores"]), 6)
                self.assertEqual(arm["calibration"]["calibration_record_count"], 3)
        process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_matched_reference_augmentation_smoke.py")], capture_output=True, text=True, timeout=180)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(receipt, json.loads(process.stdout))
        self.assertFalse(receipt["scope"]["real_data_execution_enabled"])
        self.assertFalse(receipt["scope"]["scientific_acceptance_evaluated"])
        self.assertFalse(receipt["reserved_generated_noise_scored"])

    def test_cli_has_no_dataset_or_checkpoint_input(self):
        for flag in ("--dataset", "--checkpoint"):
            process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_matched_reference_augmentation_smoke.py"), flag, "forbidden.fixture"], capture_output=True, text=True, timeout=30)
            self.assertEqual(process.returncode, 2)
            self.assertIn("unrecognized arguments", process.stderr)


if __name__ == "__main__":
    unittest.main()
