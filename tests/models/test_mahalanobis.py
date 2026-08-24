"""Known-answer and scope tests for the Day 16 Mahalanobis baseline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.covariance import LedoitWolf

from argus.models.mahalanobis import (
    EXPECTED_VERSIONS,
    SectionReference,
    apply_standardizer,
    fit_standardizer,
    load_experiment_spec,
    load_model_spec,
    squared_mahalanobis_scores,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/shrinkage_mahalanobis_v1.toml"
EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day16_mahalanobis_development_v1.toml"
)


class MahalanobisTest(unittest.TestCase):
    def test_reviewed_configs_and_runtime_are_exact(self) -> None:
        model = load_model_spec(MODEL_CONFIG, PROJECT_ROOT)
        experiment = load_experiment_spec(EXPERIMENT_CONFIG, PROJECT_ROOT)
        self.assertEqual(model.feature_count, 166)
        self.assertEqual(model.block_size, 1000)
        self.assertEqual(experiment.expected_rows, 14_700)
        self.assertEqual(
            EXPECTED_VERSIONS,
            {"numpy": "2.3.5", "scipy": "1.18.1", "scikit_learn": "1.9.0"},
        )

    def test_configs_reject_final_access_feature_selection_and_manual_shrinkage(self) -> None:
        model_text = MODEL_CONFIG.read_text(encoding="utf-8").replace(
            "manual_shrinkage_hyperparameter = false",
            "manual_shrinkage_hyperparameter = true",
        )
        experiment_text = EXPERIMENT_CONFIG.read_text(encoding="utf-8").replace(
            "access_final_test = false", "access_final_test = true"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.toml"
            experiment_path = root / "experiment.toml"
            model_path.write_text(model_text, encoding="utf-8")
            experiment_path.write_text(experiment_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "covariance definition"):
                load_model_spec(model_path, PROJECT_ROOT)
            with self.assertRaisesRegex(ValueError, "scope violation"):
                load_experiment_spec(experiment_path, PROJECT_ROOT)

    def test_training_standardizer_has_known_answer_and_zero_scale_fallback(self) -> None:
        mean, scale, zero_count = fit_standardizer(
            np.asarray([[1.0, 3.0, 5.0], [3.0, 3.0, 9.0]])
        )
        np.testing.assert_array_equal(mean, [2.0, 3.0, 7.0])
        np.testing.assert_array_equal(scale, [1.0, 1.0, 2.0])
        self.assertEqual(zero_count, 1)
        standardized = apply_standardizer(
            np.asarray([[2.0, 3.0, 9.0]]), mean, scale
        )
        np.testing.assert_array_equal(standardized, [[0.0, 0.0, 1.0]])

    def test_shifted_point_has_larger_squared_mahalanobis_score(self) -> None:
        rng = np.random.default_rng(1601)
        training = rng.normal(0.0, 1.0, size=(400, 3))
        mean, scale, zero_count = fit_standardizer(training)
        standardized = apply_standardizer(training, mean, scale)
        estimator = LedoitWolf(
            store_precision=True, assume_centered=True, block_size=1000
        ).fit(standardized)
        reference = SectionReference("00", mean, scale, estimator, zero_count)
        scores = squared_mahalanobis_scores(
            np.asarray([[0.0, 0.0, 0.0], [8.0, 8.0, 8.0]]), reference
        )
        self.assertGreater(scores[1], scores[0])
        self.assertGreaterEqual(scores[0], 0.0)

    def test_standardizer_rejects_nonfinite_or_dimension_drift(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-finite"):
            fit_standardizer(np.asarray([[0.0, np.nan], [1.0, 2.0]]))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            apply_standardizer(
                np.asarray([[1.0]]), np.asarray([0.0, 0.0]), np.ones(2)
            )


if __name__ == "__main__":
    unittest.main()
