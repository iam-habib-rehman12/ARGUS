"""Synthetic-only witnesses for the clean-cache/identity-hook training bridge."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from argus.models.compact_cnn import SpectralStandardizer, TrainedCompactCnn, _fingerprint_model
from argus.models.matched_reference_comparison import generate_comparison_fixtures
import argus.models.matched_reference_training as training


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/b5_matched_reference_training_parity_v1.toml"


class FixtureEncoder(nn.Module):
    def __init__(self, offset=1.0):
        super().__init__()
        self.offset = nn.Parameter(torch.full((128,), offset))

    def forward(self, values):
        embedding = values.mean(dim=(1, 2, 3))[:, None] + self.offset[None, :]
        return torch.zeros((len(values), 3)), embedding


class MatchedTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = training.load_training_parity_spec(CONFIG, ROOT)

    def setUp(self):
        self.cohorts = generate_comparison_fixtures(self.spec.comparison)
        self.calls = []

    def fake_trainer(self, cache, indices, labels, standardizer, spec, *, progress, epoch_training_features):
        self.calls.append((cache, indices, labels, standardizer, spec, epoch_training_features))
        for epoch in range(spec.fixed_epochs):
            if epoch_training_features is not None:
                self.assertIs(epoch_training_features(epoch), cache)
            progress(epoch + 1, 0.5)
        model = FixtureEncoder()
        losses = np.full(spec.fixed_epochs, 0.5)
        model_hash, loss_hash, learned = _fingerprint_model(model, standardizer, losses)
        return TrainedCompactCnn(model, standardizer, losses, 0.0, True, 128, model_hash, loss_hash, learned)

    def run_pair(self, **kwargs):
        return training.train_matched_reference_parity(
            self.spec.comparison.contract, kwargs.get("cohorts", self.cohorts), kwargs.get("seed", training.PAIRED_SEEDS[0]),
        )

    def test_same_seed_normalizer_order_and_clean_hook_reach_matched_scoring(self):
        with patch.object(training, "train_streaming_compact_cnn", side_effect=self.fake_trainer):
            result = self.run_pair()
        left, right = self.calls
        self.assertIs(left[0], self.cohorts.training.features)
        self.assertIs(left[0], right[0])
        self.assertIs(left[3], right[3])
        self.assertEqual(left[4], right[4])
        np.testing.assert_array_equal(left[1], np.arange(15))
        np.testing.assert_array_equal(left[2], np.repeat([0, 1, 2], 5))
        self.assertIsNone(left[5])
        self.assertTrue(callable(right[5]))
        self.assertFalse(left[3].mean.flags.writeable)
        self.assertFalse(left[3].scale.flags.writeable)
        self.assertEqual([entry["epoch_index"] for entry in result.provider_epochs], list(range(12)))
        self.assertTrue(all(entry["features_sha256"] == self.cohorts.training.features_sha256 for entry in result.provider_epochs))
        self.assertEqual(result.normalizer_hashes, training._normalizer_hashes(result.comparison.pair.standardizer))
        self.assertEqual(result.comparison.selection_scores.records_by_arm[0], result.comparison.selection_scores.records_by_arm[1])

    def test_protected_selection_fails_before_normalizer_or_optimizer(self):
        class Unreadable:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Do not read protected features")

        rows = tuple({**row, "inherited_split_role": "final_source_test"} for row in self.cohorts.selection.rows)
        selected = replace(self.cohorts.selection, rows=rows, features=Unreadable())
        with patch.object(training, "fit_spectral_standardizer", side_effect=AssertionError("Preflight first")), patch.object(training, "train_streaming_compact_cnn") as trainer, self.assertRaisesRegex(ValueError, "selection cohort"):
            self.run_pair(cohorts=replace(self.cohorts, selection=selected))
        trainer.assert_not_called()

    def test_calibration_and_selection_role_alias_fails_before_optimizer(self):
        with patch.object(training, "train_streaming_compact_cnn") as trainer, self.assertRaisesRegex(ValueError, "calibration cohort"):
            self.run_pair(cohorts=replace(self.cohorts, calibration=self.cohorts.selection))
        trainer.assert_not_called()

    def test_undeclared_or_boolean_seed_fails_before_optimizer(self):
        for seed in (True, 1, 22082029):
            with self.subTest(seed=seed), patch.object(training, "train_streaming_compact_cnn") as trainer, self.assertRaisesRegex(ValueError, "declared paired seed"):
                self.run_pair(seed=seed)
            trainer.assert_not_called()

    def test_cohort_mutation_during_training_blocks_reference_fitting(self):
        def mutate(*args, **kwargs):
            self.cohorts.calibration.features.setflags(write=True)
            self.cohorts.calibration.features[0, 0, 0] += 1.0
            return self.fake_trainer(*args, **kwargs)

        with patch.object(training, "train_streaming_compact_cnn", side_effect=mutate), patch.object(training, "compare_matched_reference_cohorts") as compare, self.assertRaisesRegex(ValueError, "snapshot changed"):
            self.run_pair()
        compare.assert_not_called()

    def test_normalizer_mutation_during_training_blocks_reference_fitting(self):
        def mutate(cache, indices, labels, standardizer, spec, **kwargs):
            standardizer.mean.setflags(write=True)
            standardizer.mean[0] += 1.0
            return self.fake_trainer(cache, indices, labels, standardizer, spec, **kwargs)

        with patch.object(training, "train_streaming_compact_cnn", side_effect=mutate), patch.object(training, "compare_matched_reference_cohorts") as compare, self.assertRaisesRegex(ValueError, "normalizer changed"):
            self.run_pair()
        compare.assert_not_called()

    def test_duplicate_provider_epoch_is_rejected(self):
        def duplicate(*args, **kwargs):
            provider = kwargs["epoch_training_features"]
            if provider is not None:
                provider(0)
                provider(0)
            return self.fake_trainer(*args, **kwargs)

        with patch.object(training, "train_streaming_compact_cnn", side_effect=duplicate), self.assertRaisesRegex(ValueError, "epoch order"):
            self.run_pair()

    def test_section_label_mutation_during_training_blocks_scoring(self):
        def mutate(cache, indices, labels, standardizer, spec, **kwargs):
            labels[0] = 2
            return self.fake_trainer(cache, indices, labels, standardizer, spec, **kwargs)

        with patch.object(training, "train_streaming_compact_cnn", side_effect=mutate), patch.object(training, "compare_matched_reference_cohorts") as compare, self.assertRaisesRegex(ValueError, "section labels changed"):
            self.run_pair()
        compare.assert_not_called()

    def test_missing_provider_epoch_blocks_scoring_even_with_complete_loss_curve(self):
        def omit(*args, **kwargs):
            provider = kwargs["epoch_training_features"]
            if provider is not None:
                for epoch in range(11):
                    provider(epoch)
                kwargs["epoch_training_features"] = None
            return self.fake_trainer(*args, **kwargs)

        with patch.object(training, "train_streaming_compact_cnn", side_effect=omit), patch.object(training, "compare_matched_reference_cohorts") as compare, self.assertRaisesRegex(ValueError, "training parity failed"):
            self.run_pair()
        compare.assert_not_called()

    def test_different_trained_arm_or_incomplete_losses_block_scoring(self):
        for mode in ("model", "losses", "normalizer"):
            self.calls.clear()

            def alter(*args, **kwargs):
                result = self.fake_trainer(*args, **kwargs)
                if len(self.calls) == 2:
                    if mode == "model":
                        model = FixtureEncoder(2.0)
                        model_hash, loss_hash, learned = _fingerprint_model(model, result.standardizer, result.loss_curve)
                        return replace(result, model=model, model_fingerprint_sha256=model_hash, loss_curve_sha256=loss_hash, learned_array_sha256=learned)
                    if mode == "losses":
                        return replace(result, loss_curve=result.loss_curve[:-1])
                    return replace(result, standardizer=replace(result.standardizer))
                return result

            with self.subTest(mode=mode), patch.object(training, "train_streaming_compact_cnn", side_effect=alter), patch.object(training, "compare_matched_reference_cohorts") as compare, self.assertRaises(ValueError):
                self.run_pair()
            compare.assert_not_called()

    def test_reference_normalizer_must_match_training_bytes(self):
        original = training.compare_matched_reference_cohorts

        def alter(*args):
            result = original(*args)
            standardizer = result.pair.standardizer
            changed = SpectralStandardizer(standardizer.mean + 1.0, standardizer.scale.copy(), standardizer.zero_scale_mel_count)
            return replace(result, pair=replace(result.pair, standardizer=changed))

        with patch.object(training, "train_streaming_compact_cnn", side_effect=self.fake_trainer), patch.object(training, "compare_matched_reference_cohorts", side_effect=alter), self.assertRaisesRegex(ValueError, "normalizer bytes differ"):
            self.run_pair()

    def test_rng_threads_and_deterministic_warning_mode_restore_after_error(self):
        rng = torch.random.get_rng_state().clone()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

        def fail(*args, **kwargs):
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.rand(5)
            raise ValueError("Injected failure")

        with patch.object(training, "train_streaming_compact_cnn", side_effect=fail), self.assertRaisesRegex(ValueError, "Injected failure"):
            self.run_pair()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), deterministic)
        self.assertEqual(torch.is_deterministic_algorithms_warn_only_enabled(), warn_only)

    def test_config_rejects_data_paths_before_reading(self):
        for relative in ("data/protected.toml", "results/old.toml", "outputs/old.toml", "fixture.wav"):
            with self.subTest(relative=relative), patch.object(Path, "read_bytes", side_effect=AssertionError("Never read")), self.assertRaisesRegex(ValueError, "outside data/results/outputs"):
                training.load_training_parity_spec(ROOT / relative, ROOT)

    def test_config_rejects_augmentation_scope_pairing_and_source_drift(self):
        text = CONFIG.read_text(encoding="utf-8")
        trainer_binding = next(line for line in text.splitlines() if line.startswith("trainer_sha256 = "))
        invalid_digest = f'trainer_sha256 = "{"0" * 64}"'
        for old, new in (
            ("real_data_execution_enabled = false", "real_data_execution_enabled = true"),
            ("apply_augmentation = false", "apply_augmentation = true"),
            ("train_synthetic_encoders = true", "train_synthetic_encoders = 1"),
            ("22082028", "22082029"),
            ("override_recipe = false", "override_recipe = true"),
            ('trainer_path = "src/argus/models/compact_cnn_development.py"', 'trainer_path = "data/raw/protected.toml"'),
            (trainer_binding, invalid_digest),
        ):
            with self.subTest(edit=new), tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / "invalid.toml"
                config.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    training.load_training_parity_spec(config, ROOT)

    def test_three_seed_full_b5_training_smoke_is_repeatable_and_restores_rng(self):
        rng = torch.random.get_rng_state().clone()
        first = training.run_training_parity_smoke(self.spec)
        second = training.run_training_parity_smoke(self.spec)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual([check["seed"] for check in first["paired_checks"]], list(training.PAIRED_SEEDS))
        for check in first["paired_checks"]:
            self.assertTrue(check["exact_training_and_scoring_parity"])
            self.assertEqual(len(check["provider_epochs"]), 12)
            for arm in check["arms"]:
                self.assertEqual(len(arm["loss_curve"]), 12)
                self.assertNotEqual(arm["model_sha256"], check["initial_model_sha256"])
                self.assertTrue(arm["finite_gradients"])
                self.assertEqual(len(arm["selection_recording_scores"]), 6)
        self.assertTrue(first["encoder_training_performed"])
        for key in ("augmentation_applied", "real_data_execution_enabled", "scientific_acceptance_evaluated", "gate0_passed"):
            self.assertIs(first[key], False)

    def test_cli_rejects_dataset_and_checkpoint_inputs(self):
        for flag in ("--dataset", "--checkpoint"):
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_matched_reference_training_parity.py"), flag, "forbidden.fixture"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("unrecognized arguments", result.stderr)


if __name__ == "__main__":
    unittest.main()
