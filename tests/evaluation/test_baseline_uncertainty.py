"""Tests for the Day 17 paired baseline uncertainty audit."""

from __future__ import annotations

from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import numpy as np

from argus.evaluation.baseline_uncertainty import (
    BaselineScore,
    METHOD_ORDER,
    REFERENCE_METHOD,
    ROLES,
    SECTIONS,
    align_method_scores,
    bootstrap_comparison,
    classify_difference,
    draw_stratified_indices,
    load_method_scores,
    load_uncertainty_spec,
    point_estimates,
    validate_method_scores,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = (
    PROJECT_ROOT / "configs/evaluation/day17_baseline_uncertainty_v1.toml"
)


def _balanced_records(method_id: str, score_offset: float = 0.0) -> tuple[BaselineScore, ...]:
    records: list[BaselineScore] = []
    for role_index, role in enumerate(ROLES):
        for section_index, section in enumerate(SECTIONS):
            for label in (0, 1):
                for item in range(20):
                    record_id = f"{role}-{section}-{label}-{item:02d}"
                    score = float(label * 2 + section_index * 0.1 + item * 0.001)
                    records.append(
                        BaselineScore(
                            method_id=method_id,
                            record_id=record_id,
                            section=section,
                            domain="source",
                            condition_label="normal" if label == 0 else "anomaly",
                            label=label,
                            split_role=role,
                            window_count=5,
                            score=score + score_offset + role_index * 0.01,
                        )
                    )
    return tuple(sorted(records, key=lambda record: record.alignment_key))


class BaselineUncertaintyTest(unittest.TestCase):
    def test_reviewed_configuration_and_scope_are_exact(self) -> None:
        spec = load_uncertainty_spec(CONFIG_PATH, PROJECT_ROOT)
        self.assertEqual(spec.comparison_id, "day17-baseline-uncertainty-v1")
        self.assertEqual(spec.bootstrap_resamples, 5000)
        self.assertEqual(spec.random_seed, 17082026)
        self.assertEqual(spec.confidence_level, 0.95)
        self.assertEqual(
            tuple(source.method_id for source in spec.sources), METHOD_ORDER
        )

        text = CONFIG_PATH.read_text(encoding="utf-8")
        for old, new in (
            ("bootstrap_resamples = 5000", "bootstrap_resamples = 100"),
            ("paired_across_methods = true", "paired_across_methods = false"),
            ("select_model = false", "select_model = true"),
            (
                'allowed_roles = ["model_selection_source", "threshold_calibration_source"]',
                'allowed_roles = ["model_selection_source", "final_source_test"]',
            ),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "altered.toml"
                altered.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_uncertainty_spec(altered, PROJECT_ROOT)

    def test_record_validation_rejects_protected_or_pseudoreplicated_rows(self) -> None:
        spec = load_uncertainty_spec(CONFIG_PATH, PROJECT_ROOT)
        records = list(_balanced_records(REFERENCE_METHOD))
        validate_method_scores(records, spec)

        final_row = replace(records[0], split_role="final_source_test")
        with self.assertRaisesRegex(ValueError, "development roles"):
            validate_method_scores([final_row, *records[1:]], spec)

        window_row = replace(records[0], window_count=1)
        with self.assertRaisesRegex(ValueError, "five parent windows"):
            validate_method_scores([window_row, *records[1:]], spec)

        target_row = replace(records[0], domain="target")
        with self.assertRaisesRegex(ValueError, "Target-domain"):
            validate_method_scores([target_row, *records[1:]], spec)

    def test_alignment_rejects_record_or_label_drift(self) -> None:
        records_by_method = {
            method: _balanced_records(method) for method in METHOD_ORDER
        }
        reference, arrays = align_method_scores(records_by_method)
        self.assertEqual(len(reference), 240)
        self.assertEqual(tuple(arrays), METHOD_ORDER)

        altered = list(records_by_method[METHOD_ORDER[-1]])
        altered[0] = replace(altered[0], record_id="different-parent")
        records_by_method[METHOD_ORDER[-1]] = tuple(altered)
        with self.assertRaisesRegex(ValueError, "identical aligned recordings"):
            align_method_scores(records_by_method)

    def test_stratified_draw_is_deterministic_and_preserves_stratum_sizes(self) -> None:
        labels = np.asarray([0, 0, 1, 1] * 3, dtype=np.int64)
        sections = np.repeat(np.asarray(SECTIONS), 4)
        first = draw_stratified_indices(
            labels, sections, np.random.default_rng(12345)
        )
        second = draw_stratified_indices(
            labels, sections, np.random.default_rng(12345)
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.size, labels.size)
        for section in SECTIONS:
            for label in (0, 1):
                self.assertEqual(
                    int(np.sum((sections[first] == section) & (labels[first] == label))),
                    2,
                )

    def test_difference_classification_has_known_boundaries(self) -> None:
        self.assertEqual(classify_difference(0.01, 0.2), "higher")
        self.assertEqual(classify_difference(-0.2, -0.01), "lower")
        self.assertEqual(classify_difference(-0.1, 0.1), "inconclusive")
        self.assertEqual(classify_difference(0.0, 0.2), "inconclusive")
        with self.assertRaises(ValueError):
            classify_difference(0.2, 0.1)

    def test_shared_identical_scores_produce_zero_paired_differences(self) -> None:
        spec = replace(
            load_uncertainty_spec(CONFIG_PATH, PROJECT_ROOT),
            bootstrap_resamples=20,
        )
        records_by_method = {
            method: _balanced_records(method, score_offset=index * 10.0)
            for index, method in enumerate(METHOD_ORDER)
        }
        reference, arrays = align_method_scores(records_by_method)
        points = point_estimates(
            reference,
            arrays,
            spec.sources,
            spec.maximum_false_positive_rate,
        )
        intervals, differences, summary = bootstrap_comparison(
            reference, arrays, points, spec
        )
        self.assertEqual(len(intervals), 24)
        self.assertEqual(len(differences), 18)
        self.assertEqual(summary["stable_primary_advantage_methods"], [])
        for row in differences:
            self.assertAlmostEqual(row["candidate_minus_reference"], 0.0)
            self.assertAlmostEqual(row["lower"], 0.0)
            self.assertAlmostEqual(row["upper"], 0.0)
            self.assertEqual(row["evidence_classification"], "inconclusive")

    def test_frozen_score_hash_drift_fails_before_csv_parsing(self) -> None:
        spec = load_uncertainty_spec(CONFIG_PATH, PROJECT_ROOT)
        source = spec.sources[0]
        with tempfile.TemporaryDirectory() as temp:
            altered_path = Path(temp) / "scores.csv"
            altered_path.write_text("not,the,frozen,file\n", encoding="utf-8")
            altered_source = replace(source, score_csv_path=altered_path)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_method_scores(altered_source, spec)


if __name__ == "__main__":
    unittest.main()
