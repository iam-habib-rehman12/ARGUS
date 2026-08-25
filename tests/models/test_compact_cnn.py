"""Tests for the frozen B5 compact CNN software gate."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from argus.models.compact_cnn import (
    CompactSectionEncoder,
    EXPECTED_VERSIONS,
    extract_embeddings,
    fit_section_references,
    fit_spectral_standardizer,
    generate_synthetic_spectrograms,
    load_compact_cnn_smoke_spec,
    load_compact_cnn_spec,
    score_known_sections,
    train_compact_cnn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
SMOKE_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day22_compact_cnn_smoke_v1.toml"
)


class CompactCnnTest(unittest.TestCase):
    def test_reviewed_configs_runtime_and_scope_are_exact(self) -> None:
        model = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        self.assertEqual((model.time_frames, model.mel_bins), (198, 64))
        self.assertEqual(model.block_output_channels, (24, 32, 48, 64, 96, 128))
        self.assertEqual(model.embedding_dimension, 128)
        self.assertEqual(model.class_count, 3)
        self.assertEqual(model.fixed_epochs, 12)
        self.assertEqual(smoke.model_config_path, MODEL_CONFIG.resolve())
        self.assertEqual(
            EXPECTED_VERSIONS,
            {
                "numpy": "2.3.5",
                "scikit_learn": "1.9.0",
                "torch": "2.7.1+cpu",
            },
        )

        model_text = MODEL_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("embedding_dimension = 128", "embedding_dimension = 256"),
            ("fixed_epochs = 12", "fixed_epochs = 20"),
            ("architecture_search = false", "architecture_search = true"),
            ("apply_noise_augmentation = false", "apply_noise_augmentation = true"),
            ("allow_final_in_training = false", "allow_final_in_training = true"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "model.toml"
                altered.write_text(model_text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_compact_cnn_spec(altered, PROJECT_ROOT)

        smoke_text = SMOKE_CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("load_logmel_cache = false", "load_logmel_cache = true"),
            ("calculate_mimii_metrics = false", "calculate_mimii_metrics = true"),
            ("select_hyperparameters = false", "select_hyperparameters = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "smoke.toml"
                altered.write_text(smoke_text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_compact_cnn_smoke_spec(altered, PROJECT_ROOT)

    def test_per_mel_standardizer_has_known_values_and_zero_scale_fallback(self) -> None:
        values = np.asarray(
            [
                [[1.0, 5.0], [3.0, 5.0]],
                [[5.0, 5.0], [7.0, 5.0]],
            ],
            dtype=np.float64,
        )
        standardizer = fit_spectral_standardizer(values, 2, 2)
        np.testing.assert_array_equal(standardizer.mean, [4.0, 5.0])
        np.testing.assert_array_equal(
            standardizer.scale, [np.sqrt(5.0), 1.0]
        )
        self.assertEqual(standardizer.zero_scale_mel_count, 1)
        transformed = standardizer.transform(values, 2, 2)
        self.assertEqual(transformed.shape, (2, 1, 2, 2))
        self.assertTrue(np.all(np.isfinite(transformed)))

    def test_model_shape_parameter_limit_and_invalid_input_guard(self) -> None:
        spec = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        torch.manual_seed(3)
        model = CompactSectionEncoder(spec)
        model.eval()
        with torch.no_grad():
            logits, embeddings = model(torch.zeros((2, 1, 198, 64)))
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        parameter_count = sum(value.numel() for value in model.parameters())
        self.assertGreater(parameter_count, 0)
        self.assertLessEqual(parameter_count, 5_000_000)
        with self.assertRaises(ValueError):
            model(torch.zeros((2, 1, 197, 64)))

    def test_fixed_seed_training_reproduces_model_embeddings_and_losses(self) -> None:
        reviewed = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        small = replace(reviewed, fixed_epochs=2, batch_size=12)
        smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        data = generate_synthetic_spectrograms(smoke, reviewed)
        selected = np.r_[0:6, 24:30, 48:54]
        values = data.train_normal[selected]
        labels = data.train_labels[selected]
        first = train_compact_cnn(values, labels, small)
        second = train_compact_cnn(values, labels, small)
        self.assertEqual(first.model_fingerprint_sha256, second.model_fingerprint_sha256)
        self.assertEqual(first.loss_curve_sha256, second.loss_curve_sha256)
        np.testing.assert_array_equal(first.loss_curve, second.loss_curve)
        np.testing.assert_array_equal(
            extract_embeddings(first, values, small),
            extract_embeddings(second, values, small),
        )
        self.assertTrue(first.gradient_finite)
        self.assertEqual(first.loss_curve.size, 2)

    def test_section_references_and_known_section_scores_are_finite(self) -> None:
        rng = np.random.default_rng(17)
        labels = np.repeat(np.arange(3, dtype=np.int64), 8)
        embeddings = rng.normal(size=(24, 4)) + labels[:, None] * 3.0
        references = fit_section_references(embeddings, labels, 4)
        scores = score_known_sections(embeddings, labels, references, 4)
        self.assertEqual(len(references), 3)
        self.assertEqual(scores.shape, (24,))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(scores >= 0.0))
        section_zero_scores = score_known_sections(
            embeddings[:3], labels[:3], references, 4
        )
        self.assertEqual(section_zero_scores.shape, (3,))
        with self.assertRaises(ValueError):
            score_known_sections(embeddings[:, :3], labels, references, 4)

    def test_synthetic_fixture_is_deterministic_and_exactly_sized(self) -> None:
        model = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        first = generate_synthetic_spectrograms(smoke, model)
        second = generate_synthetic_spectrograms(smoke, model)
        np.testing.assert_array_equal(first.train_normal, second.train_normal)
        np.testing.assert_array_equal(
            first.diagnostic_shifted, second.diagnostic_shifted
        )
        self.assertEqual(first.train_normal.shape, (72, 198, 64))
        self.assertEqual(first.diagnostic_normal.shape, (24, 198, 64))
        self.assertEqual(first.diagnostic_shifted.shape, (24, 198, 64))
        self.assertEqual(
            np.bincount(first.train_labels, minlength=3).tolist(), [24, 24, 24]
        )


if __name__ == "__main__":
    unittest.main()
