"""Tests for the Day 25 deterministic noise-augmentation software gate."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.audio.noise_augmentation import (
    draw_uniform_snr_db,
    generate_synthetic_waveforms,
    load_noise_augmentation_spec,
    mix_waveforms_at_snr,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT_ROOT / "configs/augmentation/day25_additive_noise_smoke_v1.toml"


class NoiseAugmentationTest(unittest.TestCase):
    def test_reviewed_configuration_and_scope_are_exact(self) -> None:
        spec = load_noise_augmentation_spec(CONFIG, PROJECT_ROOT)
        self.assertEqual(spec.candidate_snr_db, (-6.0, 0.0, 6.0, 12.0))
        self.assertEqual(spec.sample_rate_hz, 16000)
        self.assertEqual(spec.duration_seconds, 2.0)
        text = CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("dataset_noise_augmentation_authorized = false", "dataset_noise_augmentation_authorized = true"),
            ("load_dataset_audio = false", "load_dataset_audio = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
            ("claim_noise_robustness = false", "claim_noise_robustness = true"),
            ("peak_limit = 0.99", "peak_limit = 1.0"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory(
                dir=PROJECT_ROOT
            ) as temp:
                altered = Path(temp) / "altered.toml"
                altered.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_noise_augmentation_spec(altered, PROJECT_ROOT)

    def test_zero_db_known_answer_and_shared_gain_preserve_snr(self) -> None:
        clean = np.asarray([0.5, -0.5, 0.5, -0.5], dtype=np.float32)
        noise = np.asarray([0.5, 0.5, -0.5, -0.5], dtype=np.float32)
        result = mix_waveforms_at_snr(clean, noise, 0.0, peak_limit=0.5)
        self.assertAlmostEqual(result.achieved_snr_db, 0.0, places=6)
        self.assertLess(result.shared_post_mix_gain, 1.0)
        self.assertLessEqual(result.peak_after_shared_gain, 0.5)
        np.testing.assert_array_equal(
            result.mixture,
            result.clean_component + result.noise_component,
        )

    def test_all_candidate_snr_levels_are_achieved(self) -> None:
        spec = load_noise_augmentation_spec(CONFIG, PROJECT_ROOT)
        clean, noise = generate_synthetic_waveforms(spec)
        for snr in spec.candidate_snr_db:
            with self.subTest(snr=snr):
                result = mix_waveforms_at_snr(clean, noise, snr)
                self.assertLessEqual(
                    result.absolute_snr_error_db,
                    spec.maximum_absolute_snr_error_db,
                )
                self.assertLessEqual(result.peak_after_shared_gain, spec.peak_limit)
                self.assertTrue(np.all(np.isfinite(result.mixture)))

    def test_fixture_mixes_and_random_draws_are_exactly_repeatable(self) -> None:
        spec = load_noise_augmentation_spec(CONFIG, PROJECT_ROOT)
        clean_a, noise_a = generate_synthetic_waveforms(spec)
        clean_b, noise_b = generate_synthetic_waveforms(spec)
        np.testing.assert_array_equal(clean_a, clean_b)
        np.testing.assert_array_equal(noise_a, noise_b)
        first = mix_waveforms_at_snr(clean_a, noise_a, -6.0)
        second = mix_waveforms_at_snr(clean_b, noise_b, -6.0)
        np.testing.assert_array_equal(first.mixture, second.mixture)
        draws_a = draw_uniform_snr_db(25082027, -6.0, 12.0, 16)
        draws_b = draw_uniform_snr_db(25082027, -6.0, 12.0, 16)
        np.testing.assert_array_equal(draws_a, draws_b)
        self.assertTrue(np.all(draws_a >= -6.0))
        self.assertTrue(np.all(draws_a < 12.0))

    def test_invalid_waveforms_and_snr_contracts_fail_closed(self) -> None:
        valid = np.asarray([0.25, -0.25, 0.5, -0.5], dtype=np.float32)
        cases = (
            (np.zeros(4), valid, 0.0),
            (valid, np.zeros(4), 0.0),
            (valid, valid[:3], 0.0),
            (np.asarray([[0.1, -0.1]]), valid[:2], 0.0),
            (np.asarray([0.1, np.nan, 0.2, -0.2]), valid, 0.0),
            (np.asarray([1.1, -0.1, 0.1, -0.1]), valid, 0.0),
            (valid, valid, float("inf")),
        )
        for clean, noise, snr in cases:
            with self.subTest(clean_shape=np.asarray(clean).shape, snr=snr):
                with self.assertRaises(ValueError):
                    mix_waveforms_at_snr(clean, noise, snr)
        with self.assertRaises(ValueError):
            mix_waveforms_at_snr(valid, valid, 0.0, peak_limit=0.0)
        with self.assertRaises(ValueError):
            draw_uniform_snr_db(1, 3.0, 3.0, 1)
        with self.assertRaises(ValueError):
            draw_uniform_snr_db(1, -3.0, 3.0, 0)


if __name__ == "__main__":
    unittest.main()
