"""Known-answer and scope tests for the Day 15 sanity baselines."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.models.statistical_sanity import (
    DiagonalReference,
    EnergyReference,
    diagonal_window_scores,
    energy_window_scores,
    fit_diagonal_reference,
    fit_energy_reference,
    load_experiment_spec,
    load_model_spec,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/statistical_sanity_v1.toml"
EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day15_statistical_sanity_v1.toml"
)


class StatisticalSanityTest(unittest.TestCase):
    def test_reviewed_configs_load_with_fixed_methods(self) -> None:
        model = load_model_spec(MODEL_CONFIG, PROJECT_ROOT)
        experiment = load_experiment_spec(EXPERIMENT_CONFIG, PROJECT_ROOT)
        self.assertEqual(model.energy_feature, "rms_mean")
        self.assertEqual(len(model.diagonal_features), 6)
        self.assertEqual(model.maximum_normal_false_positive_rate, 0.1)
        self.assertEqual(experiment.expected_rows, 14_700)
        self.assertEqual(experiment.windows_per_recording, 5)

    def test_config_rejects_final_access_and_method_selection(self) -> None:
        model_text = MODEL_CONFIG.read_text(encoding="utf-8").replace(
            "access_final_test = false", "access_final_test = true"
        )
        experiment_text = EXPERIMENT_CONFIG.read_text(encoding="utf-8").replace(
            "select_method = false", "select_method = true"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.toml"
            experiment_path = root / "experiment.toml"
            model_path.write_text(model_text, encoding="utf-8")
            experiment_path.write_text(experiment_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scope violation"):
                load_model_spec(model_path, PROJECT_ROOT)
            with self.assertRaisesRegex(ValueError, "scope violation"):
                load_experiment_spec(experiment_path, PROJECT_ROOT)

    def test_robust_energy_reference_and_scores_have_known_answers(self) -> None:
        reference = fit_energy_reference(
            np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0]), "00"
        )
        self.assertEqual(reference.median_db, 0.0)
        self.assertEqual(reference.mad_db, 1.0)
        self.assertAlmostEqual(reference.scale_db, 1.4826)
        scores = energy_window_scores(np.asarray([-1.4826, 0.0, 2.9652]), reference)
        np.testing.assert_allclose(scores, [1.0, 0.0, 2.0], rtol=0.0, atol=1e-12)

    def test_energy_zero_mad_fallback_is_deterministic(self) -> None:
        reference = fit_energy_reference(np.asarray([3.0, 3.0, 3.0]), "01")
        self.assertEqual(reference.scale_db, 1.0)
        self.assertEqual(reference.scale_fallback, "one")

    def test_diagonal_reference_and_scores_have_known_answers(self) -> None:
        training = np.asarray([[0.0, 2.0], [2.0, 2.0]])
        reference = fit_diagonal_reference(training, "02")
        np.testing.assert_array_equal(reference.mean, [1.0, 2.0])
        np.testing.assert_array_equal(reference.scale, [1.0, 1.0])
        self.assertEqual(reference.zero_scale_feature_count, 1)
        scores = diagonal_window_scores(
            np.asarray([[1.0, 2.0], [3.0, 4.0]]), reference
        )
        np.testing.assert_allclose(scores, [0.0, 2.0], rtol=0.0, atol=1e-12)

    def test_scoring_rejects_dimension_or_nonfinite_errors(self) -> None:
        energy = EnergyReference("00", 0.0, 1.0, 1.0, "none")
        with self.assertRaisesRegex(ValueError, "invalid"):
            energy_window_scores(np.asarray([np.nan]), energy)
        diagonal = DiagonalReference(
            "00", np.asarray([0.0, 0.0]), np.asarray([1.0, 1.0]), 0
        )
        with self.assertRaisesRegex(ValueError, "dimensions"):
            diagonal_window_scores(np.asarray([[1.0]]), diagonal)


if __name__ == "__main__":
    unittest.main()
