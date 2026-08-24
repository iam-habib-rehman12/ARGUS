"""Scope, lineage, threshold, and configuration tests for Day 19 B3."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.models.autoencoder_development import (
    METHOD_ID,
    _aggregate_recordings,
    fit_threshold,
    load_development_spec,
    training_matrix_for_section,
    validate_frozen_inputs,
)
from argus.models.statistical_sanity import DevelopmentFeatureCache


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day19_autoencoder_development_v1.toml"
)


def _cache(
    *,
    role: str = "model_train_source_normal",
    domain: str = "source",
    condition: str = "normal",
    label: int = 0,
    windows: int = 5,
) -> DevelopmentFeatureCache:
    return DevelopmentFeatureCache(
        features=np.arange(windows * 3, dtype=np.float64).reshape(windows, 3),
        feature_names=("a", "b", "c"),
        file_ids=np.asarray(["record-1"] * windows),
        file_sha256s=np.asarray(["a" * 64] * windows),
        lineages=np.asarray(["lineage-1"] * windows),
        roles=np.asarray([role] * windows),
        access_classes=np.asarray(["development"] * windows),
        sections=np.asarray(["00"] * windows),
        domains=np.asarray([domain] * windows),
        conditions=np.asarray([condition] * windows),
        labels=np.asarray([label] * windows, dtype=np.int64),
        window_indices=np.arange(windows, dtype=np.int64),
    )


class AutoencoderDevelopmentTest(unittest.TestCase):
    def test_reviewed_config_and_all_frozen_inputs_are_exact(self) -> None:
        spec = load_development_spec(EXPERIMENT_CONFIG, PROJECT_ROOT)
        validate_frozen_inputs(spec)
        self.assertEqual(spec.expected_rows, 14_700)
        self.assertEqual(spec.training_windows_per_section, 4_500)
        self.assertEqual(spec.scoring_windows_per_role_per_section, 200)
        self.assertEqual(spec.windows_per_recording, 5)
        self.assertEqual(METHOD_ID, "dense_feature_autoencoder_reconstruction_mse")

    def test_config_rejects_architecture_seed_and_final_selection_permissions(self) -> None:
        text = EXPERIMENT_CONFIG.read_text(encoding="utf-8")
        replacements = (
            ("select_architecture = false", "select_architecture = true"),
            ("select_seed = false", "select_seed = true"),
            ("access_final_test = false", "access_final_test = true"),
            ("matrix_columns = 166", "matrix_columns = 165"),
        )
        for old, new in replacements:
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "experiment.toml"
                path.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_development_spec(path, PROJECT_ROOT)

    def test_training_matrix_allows_only_exact_source_normal_fit_rows(self) -> None:
        training = training_matrix_for_section(_cache(), "00", 5)
        self.assertEqual(training.shape, (5, 3))
        for cache in (
            _cache(role="model_selection_source"),
            _cache(domain="target"),
            _cache(condition="anomaly", label=1),
        ):
            with self.subTest(cache=cache):
                with self.assertRaises(ValueError):
                    training_matrix_for_section(cache, "00", 5)

    def test_recording_aggregation_requires_exactly_five_windows_and_keeps_lineage(self) -> None:
        cache = _cache(role="model_selection_source")
        rows = _aggregate_recordings(
            cache, np.ones(5, dtype=bool), np.arange(5, dtype=np.float64), 5
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["window_count"], 5)
        self.assertEqual(rows[0]["score"], 2.0)
        self.assertEqual(rows[0]["parent_recording_lineage"], "lineage-1")
        with self.assertRaises(ValueError):
            _aggregate_recordings(
                _cache(windows=4),
                np.ones(4, dtype=bool),
                np.arange(4, dtype=np.float64),
                5,
            )

    def test_threshold_uses_only_sixty_calibration_normals(self) -> None:
        rows = []
        for index in range(60):
            rows.append(
                {
                    "record_id": f"normal-{index}",
                    "domain": "source",
                    "section": f"{index % 3:02d}",
                    "condition_label": "normal",
                    "label": 0,
                    "score": float(index),
                    "split_role": "threshold_calibration_source",
                }
            )
        rows.extend(
            {
                "record_id": f"anomaly-{index}",
                "domain": "source",
                "section": "00",
                "condition_label": "anomaly",
                "label": 1,
                "score": -1000.0,
                "split_role": "threshold_calibration_source",
            }
            for index in range(60)
        )
        first = fit_threshold(rows, 0.1)
        for row in rows[60:]:
            row["score"] = 1000.0
        second = fit_threshold(rows, 0.1)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            fit_threshold(rows[1:], 0.1)


if __name__ == "__main__":
    unittest.main()
