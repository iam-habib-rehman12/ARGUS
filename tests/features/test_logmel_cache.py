"""Tests for the governed Day 21 full log-mel cache."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.features.logmel import extract_window_features, load_feature_spec  # noqa: E402
from argus.features.logmel_cache import (  # noqa: E402
    extract_logmel_matrix,
    inspect_local_cache,
    load_logmel_cache_spec,
    make_logmel_kernel,
    select_reference_indices,
    validate_frozen_sources,
)


CONFIG_PATH = PROJECT_ROOT / "configs/preprocessing/day21_logmel_cache_v1.toml"


class LogMelCacheTest(unittest.TestCase):
    def test_reviewed_configuration_sources_and_scope_are_exact(self) -> None:
        spec = load_logmel_cache_spec(CONFIG_PATH, PROJECT_ROOT)
        self.assertEqual(spec.cache_id, "day21-logmel-cache-v1")
        self.assertEqual(
            spec.roles,
            (
                "model_train_source_normal",
                "model_selection_source",
                "threshold_calibration_source",
            ),
        )
        self.assertEqual(spec.cache_shape, (14_700, 198, 64))
        self.assertEqual(spec.expected_npy_file_bytes, 745_113_728)
        self.assertEqual(spec.expected_reference_window_count, 30)
        observed = validate_frozen_sources(spec)
        self.assertEqual(observed, dict(spec.source_hashes))

    def test_configuration_rejects_protected_access_training_and_shape_drift(self) -> None:
        original = CONFIG_PATH.read_text(encoding="utf-8")
        mutations = (
            (
                '  "threshold_calibration_source",\n]',
                '  "threshold_calibration_source",\n  "final_source_test",\n]',
            ),
            ("train_model = false", "train_model = true"),
            ("normalization = \"none\"", "normalization = \"training_zscore\""),
            ("time_frame_count = 198", "time_frame_count = 197"),
            ("storage_dtype = \"little_endian_float32\"", "storage_dtype = \"float16\""),
        )
        for before, after in mutations:
            with self.subTest(after=after):
                self.assertIn(before, original)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "changed.toml"
                    path.write_text(original.replace(before, after, 1), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_logmel_cache_spec(path, PROJECT_ROOT)

    def test_fast_matrix_exactly_matches_complete_day9_path(self) -> None:
        feature_spec = load_feature_spec(
            PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml",
            PROJECT_ROOT,
        )
        kernel = make_logmel_kernel(feature_spec)
        samples = np.arange(32_000, dtype=np.float64) / 32_000.0
        samples = 0.25 * np.sin(2.0 * np.pi * 997.0 * samples)
        fast = extract_logmel_matrix(samples, feature_spec, kernel)
        complete = extract_window_features(samples, feature_spec).log_mel_db
        np.testing.assert_array_equal(fast, complete)
        self.assertEqual(fast.shape, (198, 64))
        stored = fast.astype("<f4")
        self.assertLessEqual(
            float(np.max(np.abs(stored.astype(np.float64) - fast))), 1e-5
        )

    def test_reference_selection_covers_two_recordings_per_available_stratum(self) -> None:
        groups: list[tuple[str, str, str]] = []
        for section in ("00", "01", "02"):
            groups.append(("model_train_source_normal", section, "normal"))
            for role in ("model_selection_source", "threshold_calibration_source"):
                groups.append((role, section, "normal"))
                groups.append((role, section, "anomaly"))
        roles: list[str] = []
        sections: list[str] = []
        conditions: list[str] = []
        windows: list[int] = []
        for role, section, condition in groups:
            for _recording in range(2):
                for window in range(5):
                    roles.append(role)
                    sections.append(section)
                    conditions.append(condition)
                    windows.append(window)
        selected = select_reference_indices(
            roles, sections, conditions, windows, per_stratum=2
        )
        self.assertEqual(len(selected), 30)
        self.assertTrue(all(windows[index] == 0 for index in selected))
        selected_groups = Counter(
            (roles[index], sections[index], conditions[index]) for index in selected
        )
        self.assertEqual(set(selected_groups.values()), {2})
        self.assertEqual(len(selected_groups), 15)

    def test_reference_selection_rejects_incomplete_strata(self) -> None:
        with self.assertRaises(ValueError):
            select_reference_indices(
                ["model_train_source_normal"], ["00"], ["normal"], [0], 2
            )

    def test_memory_mapped_cache_inspection_checks_hash_shape_dtype_and_finiteness(self) -> None:
        base = load_logmel_cache_spec(CONFIG_PATH, PROJECT_ROOT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.npy"
            array = np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=np.dtype("<f4"),
                shape=(3, 2, 2),
                fortran_order=False,
                version=(1, 0),
            )
            array[:] = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
            array.flush()
            del array
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            spec = replace(
                base,
                cache_path=path,
                cache_shape=(3, 2, 2),
                expected_npy_file_bytes=path.stat().st_size,
            )
            inspected = inspect_local_cache(spec, digest)
            self.assertEqual(inspected["shape"], [3, 2, 2])
            self.assertEqual(inspected["dtype"], "<f4")
            self.assertEqual(inspected["minimum_db"], 0.0)
            self.assertEqual(inspected["maximum_db"], 11.0)
            with self.assertRaises(ValueError):
                inspect_local_cache(spec, "0" * 64)


if __name__ == "__main__":
    unittest.main()
