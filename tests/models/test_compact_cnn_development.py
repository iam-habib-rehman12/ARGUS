"""Tests for the frozen Day 23 B5 source-development experiment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.models.compact_cnn import load_compact_cnn_spec
from argus.models.compact_cnn_development import (
    METHOD_ID,
    fit_streaming_standardizer,
    fit_threshold,
    load_development_spec,
    train_streaming_compact_cnn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day23_compact_cnn_development_v1.toml"
)


class CompactCnnDevelopmentTest(unittest.TestCase):
    def test_reviewed_contract_and_protected_scope_are_exact(self) -> None:
        spec = load_development_spec(EXPERIMENT_CONFIG, PROJECT_ROOT)
        self.assertEqual(spec.experiment_id, "day23-compact-cnn-development-v1")
        self.assertEqual(spec.expected_cache_shape, (14700, 198, 64))
        self.assertEqual(spec.training_windows, 13500)
        self.assertEqual(spec.normalizer_chunk_size, 64)
        self.assertEqual(spec.windows_per_recording, 5)

        text = EXPERIMENT_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("select_architecture = false", "select_architecture = true"),
            ("apply_augmentation = false", "apply_augmentation = true"),
            ("access_target_adaptation = false", "access_target_adaptation = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
            ("run_single_predeclared_seed = true", "run_single_predeclared_seed = false"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "experiment.toml"
                path.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_development_spec(path, PROJECT_ROOT)

    def test_streaming_population_moments_match_direct_known_values(self) -> None:
        values = np.asarray(
            [
                [[1.0, 5.0], [3.0, 5.0]],
                [[5.0, 5.0], [7.0, 5.0]],
                [[9.0, 5.0], [11.0, 5.0]],
            ],
            dtype=np.float32,
        )
        result = fit_streaming_standardizer(
            values,
            np.asarray([0, 1, 2]),
            chunk_size=1,
            mel_bins=2,
        )
        np.testing.assert_allclose(result.mean, np.mean(values, axis=(0, 1)))
        np.testing.assert_allclose(result.scale[0], np.std(values[:, :, 0], ddof=0))
        self.assertEqual(result.scale[1], 1.0)
        self.assertEqual(result.zero_scale_mel_count, 1)

    def test_streaming_training_is_deterministic_on_small_normal_fixture(self) -> None:
        reviewed = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        spec = replace(reviewed, fixed_epochs=1, batch_size=6)
        rng = np.random.default_rng(23082026)
        cache = rng.normal(size=(18, 198, 64)).astype(np.float32)
        indices = np.arange(18, dtype=np.int64)
        labels = np.repeat(np.arange(3, dtype=np.int64), 6)
        for section in range(3):
            cache[labels == section, :, 8 + 16 * section] += 3.0
        standardizer = fit_streaming_standardizer(
            cache, indices, chunk_size=4, mel_bins=64
        )
        first = train_streaming_compact_cnn(
            cache, indices, labels, standardizer, spec
        )
        second = train_streaming_compact_cnn(
            cache, indices, labels, standardizer, spec
        )
        self.assertEqual(first.model_fingerprint_sha256, second.model_fingerprint_sha256)
        self.assertEqual(first.loss_curve_sha256, second.loss_curve_sha256)
        np.testing.assert_array_equal(first.loss_curve, second.loss_curve)
        self.assertEqual(first.parameter_count, 45131)
        self.assertTrue(first.gradient_finite)

    def test_epoch_feature_provider_preserves_the_existing_b5_control_updates(self) -> None:
        reviewed = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        spec = replace(reviewed, fixed_epochs=1, batch_size=6)
        rng = np.random.default_rng(36042026)
        cache = rng.normal(size=(18, 198, 64)).astype(np.float32)
        indices = np.arange(18, dtype=np.int64)
        labels = np.repeat(np.arange(3, dtype=np.int64), 6)
        for section in range(3):
            cache[labels == section, :, 8 + 16 * section] += 3.0
        standardizer = fit_streaming_standardizer(
            cache, indices, chunk_size=4, mel_bins=64
        )
        provider_epochs: list[int] = []

        def clean_epoch_features(epoch: int) -> np.ndarray:
            provider_epochs.append(epoch)
            return np.asarray(cache[indices]).copy()

        control = train_streaming_compact_cnn(
            cache, indices, labels, standardizer, spec
        )
        provider_control = train_streaming_compact_cnn(
            cache,
            indices,
            labels,
            standardizer,
            spec,
            epoch_training_features=clean_epoch_features,
        )
        self.assertEqual(provider_epochs, [0])
        self.assertEqual(
            control.model_fingerprint_sha256,
            provider_control.model_fingerprint_sha256,
        )
        self.assertEqual(control.loss_curve_sha256, provider_control.loss_curve_sha256)

    def test_epoch_feature_provider_rejects_wrong_shape_or_nonfinite_values(self) -> None:
        reviewed = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        spec = replace(reviewed, fixed_epochs=1, batch_size=6)
        cache = np.zeros((18, 198, 64), dtype=np.float32)
        indices = np.arange(18, dtype=np.int64)
        labels = np.repeat(np.arange(3, dtype=np.int64), 6)
        standardizer = fit_streaming_standardizer(
            cache, indices, chunk_size=4, mel_bins=64
        )
        for invalid in (
            np.zeros((17, 198, 64), dtype=np.float32),
            np.full((18, 198, 64), np.nan, dtype=np.float32),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaisesRegex(
                ValueError, "feature provider returned invalid data"
            ):
                train_streaming_compact_cnn(
                    cache,
                    indices,
                    labels,
                    standardizer,
                    spec,
                    epoch_training_features=lambda _epoch, values=invalid: values,
                )

    def test_threshold_fits_only_sixty_calibration_normal_recordings(self) -> None:
        rows = [
            {
                "method_id": METHOD_ID,
                "record_id": f"normal-{index:02d}",
                "section": f"{index % 3:02d}",
                "domain": "source",
                "condition_label": "normal",
                "label": 0,
                "split_role": "threshold_calibration_source",
                "score": float(index),
            }
            for index in range(60)
        ]
        rows.extend(
            {
                "method_id": METHOD_ID,
                "record_id": f"anomaly-{index:02d}",
                "section": f"{index % 3:02d}",
                "domain": "source",
                "condition_label": "anomaly",
                "label": 1,
                "split_role": "threshold_calibration_source",
                "score": -1000.0,
            }
            for index in range(60)
        )
        threshold = fit_threshold(rows, 0.1)
        self.assertEqual(threshold["calibration_record_count"], 60)
        self.assertEqual(threshold["allowed_false_positive_count"], 6)
        self.assertEqual(threshold["input_condition_counts"], {"normal": 60})
        self.assertFalse(threshold["final_test_accessed"])


if __name__ == "__main__":
    unittest.main()
