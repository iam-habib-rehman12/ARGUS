"""Tests for the frozen normal-only dense feature autoencoder."""

from __future__ import annotations

from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import numpy as np

from argus.models.autoencoder import (
    EXPECTED_VERSIONS,
    fit_training_standardizer,
    generate_synthetic_data,
    load_autoencoder_spec,
    load_smoke_spec,
    reconstruction_scores,
    train_autoencoder,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/dense_autoencoder_v1.toml"
SMOKE_CONFIG = PROJECT_ROOT / "configs/experiments/day18_autoencoder_smoke_v1.toml"


class AutoencoderTest(unittest.TestCase):
    def test_reviewed_configs_runtime_and_scope_are_exact(self) -> None:
        model = load_autoencoder_spec(MODEL_CONFIG, PROJECT_ROOT)
        smoke = load_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        self.assertEqual(model.feature_count, 166)
        self.assertEqual(model.hidden_layer_sizes, (64, 16, 64))
        self.assertEqual(model.max_iter, 50)
        self.assertEqual(model.n_iter_no_change, 51)
        self.assertEqual(model.section_seed_offsets, {"00": 0, "01": 1, "02": 2})
        self.assertEqual(smoke.feature_count, model.feature_count)
        self.assertEqual(smoke.required_epochs, model.max_iter)
        self.assertEqual(
            EXPECTED_VERSIONS,
            {"numpy": "2.3.5", "scikit_learn": "1.9.0"},
        )

        model_text = MODEL_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("hidden_layer_sizes = [64, 16, 64]", "hidden_layer_sizes = [128, 8, 128]"),
            ("early_stopping = false", "early_stopping = true"),
            ("architecture_search = false", "architecture_search = true"),
            ("allow_final_in_training = false", "allow_final_in_training = true"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "model.toml"
                altered.write_text(model_text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_autoencoder_spec(altered, PROJECT_ROOT)

        smoke_text = SMOKE_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("calculate_mimii_metrics = false", "calculate_mimii_metrics = true"),
            ("select_hyperparameters = false", "select_hyperparameters = true"),
            ("access_final_source_test = false", "access_final_source_test = true"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "smoke.toml"
                altered.write_text(smoke_text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_smoke_spec(altered, PROJECT_ROOT)

    def test_training_standardizer_has_known_values_and_zero_scale_fallback(self) -> None:
        matrix = np.asarray([[1.0, 5.0], [3.0, 5.0]], dtype=np.float64)
        standardizer = fit_training_standardizer(matrix, 2)
        np.testing.assert_array_equal(standardizer.mean, [2.0, 5.0])
        np.testing.assert_array_equal(standardizer.scale, [1.0, 1.0])
        self.assertEqual(standardizer.zero_scale_feature_count, 1)
        np.testing.assert_array_equal(
            standardizer.transform(matrix), [[-1.0, 0.0], [1.0, 0.0]]
        )
        with self.assertRaises(ValueError):
            fit_training_standardizer(np.asarray([[1.0, np.nan]]), 2)

    def test_fixed_seed_training_reproduces_exact_fingerprints_and_scores(self) -> None:
        reviewed = load_autoencoder_spec(MODEL_CONFIG, PROJECT_ROOT)
        small = replace(
            reviewed,
            hidden_layer_sizes=(8, 2, 8),
            bottleneck_width=2,
            batch_size=16,
            max_iter=5,
            n_iter_no_change=6,
        )
        matrix = np.random.default_rng(44).normal(size=(48, 166))
        first = train_autoencoder(matrix, small, random_seed=99)
        second = train_autoencoder(matrix, small, random_seed=99)
        self.assertEqual(first.model_fingerprint_sha256, second.model_fingerprint_sha256)
        self.assertEqual(first.loss_curve_sha256, second.loss_curve_sha256)
        self.assertEqual(first.learned_array_sha256, second.learned_array_sha256)
        np.testing.assert_array_equal(
            reconstruction_scores(first, matrix, 166),
            reconstruction_scores(second, matrix, 166),
        )
        self.assertEqual(first.estimator.n_iter_, 5)
        self.assertGreater(first.parameter_count, 0)

    def test_different_seed_changes_model_fingerprint(self) -> None:
        reviewed = load_autoencoder_spec(MODEL_CONFIG, PROJECT_ROOT)
        small = replace(
            reviewed,
            hidden_layer_sizes=(6, 2, 6),
            bottleneck_width=2,
            batch_size=16,
            max_iter=3,
            n_iter_no_change=4,
        )
        matrix = np.random.default_rng(2).normal(size=(32, 166))
        first = train_autoencoder(matrix, small, random_seed=100)
        second = train_autoencoder(matrix, small, random_seed=101)
        self.assertNotEqual(
            first.model_fingerprint_sha256, second.model_fingerprint_sha256
        )

    def test_synthetic_fixture_is_deterministic_and_scope_sized(self) -> None:
        spec = load_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        first = generate_synthetic_data(spec)
        second = generate_synthetic_data(spec)
        np.testing.assert_array_equal(first.train_normal, second.train_normal)
        np.testing.assert_array_equal(
            first.diagnostic_shifted, second.diagnostic_shifted
        )
        self.assertEqual(first.train_normal.shape, (512, 166))
        self.assertEqual(first.diagnostic_normal.shape, (128, 166))
        self.assertEqual(first.diagnostic_shifted.shape, (128, 166))

    def test_scoring_rejects_nonfinite_or_dimension_drift(self) -> None:
        reviewed = load_autoencoder_spec(MODEL_CONFIG, PROJECT_ROOT)
        small = replace(
            reviewed,
            hidden_layer_sizes=(4, 2, 4),
            bottleneck_width=2,
            batch_size=8,
            max_iter=2,
            n_iter_no_change=3,
        )
        matrix = np.random.default_rng(7).normal(size=(16, 166))
        model = train_autoencoder(matrix, small, random_seed=7)
        with self.assertRaises(ValueError):
            reconstruction_scores(model, np.ones((2, 165)), 166)
        contaminated = np.ones((2, 166))
        contaminated[0, 0] = np.inf
        with self.assertRaises(ValueError):
            reconstruction_scores(model, contaminated, 166)


if __name__ == "__main__":
    unittest.main()
