"""Scope, alignment, and known-answer tests for Day 20 diagnostics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.evaluation.autoencoder_failure import (
    B3_METHOD,
    METHODS,
    FailureAnalysisSpec,
    FrozenScore,
    align_scores,
    build_distribution_svg,
    build_failure_rows,
    calculate_point_estimates,
    feature_family,
    load_failure_analysis_spec,
    paired_bootstrap,
    validate_sources,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs/evaluation/day20_b3_failure_analysis_v1.toml"


def _records(method: str) -> tuple[FrozenScore, ...]:
    rows: list[FrozenScore] = []
    for role_index, role in enumerate(
        ("model_selection_source", "threshold_calibration_source")
    ):
        for section_index, section in enumerate(("00", "01", "02")):
            for label in (0, 1):
                for item in range(20):
                    rows.append(
                        FrozenScore(
                            method_id=method,
                            record_id=f"{role}-{section}-{label}-{item:02d}",
                            section=section,
                            domain="source",
                            condition_label="normal" if label == 0 else "anomaly",
                            label=label,
                            split_role=role,
                            window_count=5,
                            score=float(
                                label * 2
                                + section_index * 0.1
                                + item * 0.001
                                + role_index * 0.01
                            ),
                        )
                    )
    return tuple(sorted(rows, key=lambda row: row.alignment_key))


class AutoencoderFailureTest(unittest.TestCase):
    def test_reviewed_configuration_sources_and_scope_are_exact(self) -> None:
        spec = load_failure_analysis_spec(CONFIG_PATH, PROJECT_ROOT)
        report = validate_sources(spec)
        self.assertEqual(spec.analysis_id, "day20-b3-failure-analysis-v1")
        self.assertEqual(spec.bootstrap_resamples, 5000)
        self.assertEqual(spec.bootstrap_seed, 20082026)
        self.assertEqual(spec.expected_feature_count, 166)
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")

    def test_config_rejects_model_change_selection_and_protected_access(self) -> None:
        text = CONFIG_PATH.read_text(encoding="utf-8")
        replacements = (
            ("alter_b3_model = false", "alter_b3_model = true"),
            ("select_model = false", "select_model = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
            ("bootstrap_resamples = 5000", "bootstrap_resamples = 100"),
        )
        for old, new in replacements:
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "altered.toml"
                path.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_failure_analysis_spec(path, PROJECT_ROOT)

    def test_alignment_requires_same_recordings_and_metadata(self) -> None:
        by_method = {method: _records(method) for method in METHODS}
        reference, arrays = align_scores(by_method)
        self.assertEqual(len(reference), 240)
        self.assertEqual(tuple(arrays), METHODS)
        altered = list(by_method[B3_METHOD])
        altered[0] = replace(altered[0], record_id="different-parent")
        by_method[B3_METHOD] = tuple(altered)
        with self.assertRaisesRegex(ValueError, "identical recordings"):
            align_scores(by_method)

    def test_frozen_threshold_tie_is_anomalous_and_outcomes_are_known(self) -> None:
        records = (
            FrozenScore("m", "normal", "00", "source", "normal", 0, "model_selection_source", 5, 0.0),
            FrozenScore("m", "anomaly", "00", "source", "anomaly", 1, "model_selection_source", 5, 0.0),
        )
        arrays = {
            METHODS[0]: np.asarray([0.0, 0.0]),
            METHODS[1]: np.asarray([0.0, 0.0]),
            METHODS[2]: np.asarray([1.0, 0.5]),
        }
        rows = build_failure_rows(records, arrays, threshold=1.0)
        self.assertEqual(rows[0]["autoencoder_outcome"], "false_positive")
        self.assertEqual(rows[1]["autoencoder_outcome"], "false_negative")

    def test_feature_family_mapping_covers_all_frozen_names(self) -> None:
        self.assertEqual(feature_family("logmel_mean_band_00_db"), "logmel_mean")
        self.assertEqual(feature_family("logmel_std_band_63_db"), "logmel_std")
        self.assertEqual(feature_family("mfcc_mean_coefficient_01"), "mfcc_mean")
        self.assertEqual(feature_family("mfcc_std_coefficient_12"), "mfcc_std")
        self.assertEqual(feature_family("rms_mean"), "transparent_mean")
        self.assertEqual(feature_family("spectral_flatness_std"), "transparent_std")
        with self.assertRaises(ValueError):
            feature_family("invented_feature")

    def test_identical_methods_have_zero_paired_differences(self) -> None:
        spec: FailureAnalysisSpec = replace(
            load_failure_analysis_spec(CONFIG_PATH, PROJECT_ROOT),
            bootstrap_resamples=20,
        )
        records_by_method = {method: _records(method) for method in METHODS}
        reference, arrays = align_scores(records_by_method)
        points = calculate_point_estimates(reference, arrays, 0.1)
        intervals, differences = paired_bootstrap(reference, arrays, points, spec)
        self.assertEqual(len(intervals), 18)
        self.assertEqual(len(differences), 12)
        for row in differences:
            self.assertAlmostEqual(float(row["candidate_minus_reference"]), 0.0)
            self.assertAlmostEqual(float(row["lower"]), 0.0)
            self.assertAlmostEqual(float(row["upper"]), 0.0)
            self.assertEqual(row["evidence_classification"], "inconclusive")
        svg = build_distribution_svg(reference, arrays)
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("B3 autoencoder", svg)
        self.assertNotIn("final_target_test", svg)


if __name__ == "__main__":
    unittest.main()
