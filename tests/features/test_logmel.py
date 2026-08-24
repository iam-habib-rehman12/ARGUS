"""Numerical, determinism, and lineage tests for Day 9 audio features."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.features.logmel import (  # noqa: E402
    NUMPY_VERSION,
    extract_window_features,
    frame_samples,
    load_feature_spec,
    mel_filterbank,
    orthonormal_dct2_basis,
    periodic_hann,
    restore_window_manifest_types,
    serialize_feature_csv,
    validate_feature_lineage,
)


CONFIG_PATH = (
    PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
)
WINDOW_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/mimii_due_pump_waveform_smoke_v1.csv"
)


class LogMelFeatureTest(unittest.TestCase):
    """Prove fixed numerical behavior without using final-test recordings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_feature_spec(CONFIG_PATH, PROJECT_ROOT)

    def _load_changed_config(self, old: str, new: str) -> None:
        changed = CONFIG_PATH.read_text(encoding="utf-8").replace(old, new)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.toml"
            path.write_text(changed, encoding="utf-8")
            load_feature_spec(path, PROJECT_ROOT)

    def _sine(self, frequency_hz: float, amplitude: float = 0.5) -> np.ndarray:
        sample_indices = np.arange(32_000, dtype=np.float64)
        return amplitude * np.sin(
            2.0 * np.pi * frequency_hz * sample_indices / self.spec.sample_rate_hz
        )

    def test_reviewed_configuration_and_runtime_are_exact(self) -> None:
        self.assertEqual(np.__version__, NUMPY_VERSION)
        self.assertEqual(self.spec.sample_rate_hz, 16_000)
        self.assertEqual(self.spec.n_fft, 1_024)
        self.assertEqual(self.spec.window_length_samples, 400)
        self.assertEqual(self.spec.hop_length_samples, 160)
        self.assertEqual(self.spec.mel_band_count, 64)
        self.assertEqual(self.spec.mfcc_coefficient_count, 13)
        self.assertEqual(self.spec.serialization_decimal_places, 9)

    def test_configuration_rejects_unreviewed_or_unsafe_drift(self) -> None:
        changes = (
            ("center = false", "center = true", "STFT convention"),
            ("band_count = 64", "band_count = 80", "mel convention"),
            (
                "fit_dataset_normalization = false",
                "fit_dataset_normalization = true",
                "scope violation",
            ),
            ("train_model = false", "train_model = true", "scope violation"),
            ("access_final_test = false", "access_final_test = true", "scope violation"),
        )
        for old, new, message in changes:
            with self.subTest(change=new):
                with self.assertRaisesRegex(ValueError, message):
                    self._load_changed_config(old, new)

    def test_periodic_hann_and_sample_framing_have_known_values(self) -> None:
        np.testing.assert_allclose(
            periodic_hann(4),
            np.asarray([0.0, 0.5, 1.0, 0.5]),
            rtol=0.0,
            atol=1e-15,
        )
        frames = frame_samples(np.arange(32_000), 400, 160)
        self.assertEqual(frames.shape, (198, 400))
        np.testing.assert_array_equal(frames[0], np.arange(400))
        np.testing.assert_array_equal(frames[-1], np.arange(31_520, 31_920))
        with self.assertRaisesRegex(ValueError, "shorter"):
            frame_samples(np.zeros(399), 400, 160)
        contaminated = np.zeros(400)
        contaminated[0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            frame_samples(contaminated, 400, 160)

    def test_mel_filters_and_dct_basis_are_well_formed(self) -> None:
        filters, centers_hz = mel_filterbank(self.spec)
        self.assertEqual(filters.shape, (64, 513))
        self.assertEqual(centers_hz.shape, (64,))
        self.assertTrue(np.all(filters >= 0.0))
        self.assertTrue(np.all(filters <= 1.0))
        self.assertTrue(np.all(np.diff(centers_hz) > 0.0))
        self.assertTrue(np.all(np.max(filters, axis=1) > 0.0))

        basis = orthonormal_dct2_basis(64, 64)
        np.testing.assert_allclose(
            basis @ basis.T, np.eye(64), rtol=0.0, atol=2e-14
        )

    def test_silence_has_finite_floor_and_zero_transparent_features(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = extract_window_features(np.zeros(32_000), self.spec)
        self.assertEqual(result.power_spectrogram.shape, (198, 513))
        self.assertEqual(result.log_mel_db.shape, (198, 64))
        self.assertEqual(result.mfcc.shape, (198, 13))
        self.assertEqual(result.feature_vector.shape, (166,))
        self.assertTrue(np.all(np.isfinite(result.feature_vector)))
        np.testing.assert_array_equal(result.power_spectrogram, 0.0)
        np.testing.assert_array_equal(result.log_mel_db, -100.0)
        np.testing.assert_allclose(result.mfcc[:, 0], -800.0, atol=1e-12)
        np.testing.assert_allclose(result.mfcc[:, 1:], 0.0, atol=2e-12)
        for values in result.frame_features.values():
            np.testing.assert_array_equal(values, 0.0)

    def test_one_kilohertz_sine_is_located_near_one_kilohertz(self) -> None:
        result = extract_window_features(self._sine(1_000.0), self.spec)
        frequency_bins = np.fft.rfftfreq(
            self.spec.n_fft, d=1.0 / self.spec.sample_rate_hz
        )
        peak_frequency = frequency_bins[
            int(np.argmax(result.power_spectrogram[0]))
        ]
        self.assertAlmostEqual(peak_frequency, 1_000.0, delta=16.0)
        centroid = result.frame_features["spectral_centroid_hz"]
        self.assertTrue(np.all(np.abs(centroid - 1_000.0) < 2.0))
        zcr = result.frame_features["zero_crossing_rate"]
        self.assertTrue(np.all((zcr > 0.11) & (zcr < 0.14)))
        self.assertGreater(float(np.max(result.log_mel_db)), -10.0)

    def test_synthetic_feature_fingerprint_is_stable(self) -> None:
        samples = self._sine(440.0, 0.4) + self._sine(1_000.0, 0.1)
        first = extract_window_features(samples, self.spec)
        second = extract_window_features(samples.copy(), self.spec)
        np.testing.assert_array_equal(first.feature_vector, second.feature_vector)
        serialized = ",".join(f"{value:.9f}" for value in first.feature_vector)
        self.assertEqual(
            hashlib.sha256(serialized.encode("ascii")).hexdigest(),
            "f9810dc7c6148d71d47a88461f5646dc40f289f2b515757f4a142f750df7e6b0",
        )

    def test_feature_csv_serialization_is_deterministic(self) -> None:
        result = extract_window_features(self._sine(1_000.0), self.spec)
        lineage = {
            "artifact_id": "feature-1",
            "artifact_kind": "feature_vector",
            "feature_config_id": self.spec.feature_config_id,
            "parent_window_id": "window-1",
            "parent_file_id": "file-1",
            "parent_file_sha256": "a" * 64,
            "parent_recording_lineage": "unknown",
            "inherited_split_role": "model_train_source_normal",
            "inherited_access_class": "fit",
            "section": "00",
            "domain": "source",
            "condition_label": "normal",
            "window_index": "0",
            "start_sample": "0",
            "end_sample": "32000",
            "sample_rate_hz": "16000",
            "stft_frame_count": "198",
            "mel_band_count": "64",
            "mfcc_coefficient_count": "13",
        }
        row = dict(lineage)
        row.update(
            {
                name: f"{value:.9f}"
                for name, value in zip(
                    result.feature_names, result.feature_vector, strict=True
                )
            }
        )
        first = serialize_feature_csv([row], result.feature_names)
        second = serialize_feature_csv([row], result.feature_names)
        self.assertEqual(first, second)
        self.assertEqual(len(first.splitlines()[0].split(",")), 185)

    def test_feature_lineage_must_inherit_one_unique_day8_window(self) -> None:
        with WINDOW_MANIFEST_PATH.open(encoding="utf-8", newline="") as stream:
            windows = list(csv.DictReader(stream))
        features = []
        inherited_fields = (
            "parent_file_id",
            "parent_file_sha256",
            "parent_recording_lineage",
            "inherited_split_role",
            "inherited_access_class",
            "section",
            "domain",
            "condition_label",
            "window_index",
            "start_sample",
            "end_sample",
            "sample_rate_hz",
        )
        for index, window in enumerate(windows):
            row = {
                "artifact_id": f"feature-{index}",
                "parent_window_id": window["artifact_id"],
            }
            row.update({field: window[field] for field in inherited_fields})
            features.append(row)
        summary = validate_feature_lineage(features, windows)
        self.assertEqual(summary["feature_row_count"], 30)
        self.assertEqual(summary["unique_parent_window_count"], 30)

        wrong_parent = dict(features[0], parent_window_id="unknown")
        with self.assertRaisesRegex(ValueError, "unknown parent"):
            validate_feature_lineage([wrong_parent], windows)
        contaminated = dict(features[0], inherited_split_role="final_source_test")
        with self.assertRaisesRegex(ValueError, "does not inherit"):
            validate_feature_lineage([contaminated], windows)
        duplicated_parent = dict(features[0], artifact_id=features[1]["artifact_id"])
        with self.assertRaisesRegex(ValueError, "same parent"):
            validate_feature_lineage([features[0], duplicated_parent], windows)

    def test_csv_window_bounds_are_restored_for_day7_revalidation(self) -> None:
        with WINDOW_MANIFEST_PATH.open(encoding="utf-8", newline="") as stream:
            source = list(csv.DictReader(stream))
        restored = restore_window_manifest_types(source)
        self.assertEqual(len(restored), 30)
        for field in (
            "window_index",
            "start_sample",
            "end_sample",
            "actual_sample_count",
            "padding_sample_count",
            "sample_rate_hz",
            "window_samples",
            "hop_samples",
        ):
            self.assertTrue(all(isinstance(row[field], int) for row in restored))
        contaminated = [dict(source[0], start_sample="0.0")]
        with self.assertRaisesRegex(ValueError, "integer start_sample"):
            restore_window_manifest_types(contaminated)


if __name__ == "__main__":
    unittest.main()
