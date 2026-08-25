"""Tests for the frozen Day 24 B5 uncertainty and failure audit."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.evaluation.compact_cnn_uncertainty import (
    CANDIDATE_METHOD,
    METHOD_ORDER,
    ROLES,
    SECTIONS,
    RecordingScore,
    align_method_scores,
    audit_failures,
    bootstrap_analysis,
    load_analysis_spec,
    load_method_scores,
    point_estimates,
    reconcile_point_estimates,
    validate_frozen_inputs,
    validate_method_scores,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT_ROOT / "configs/evaluation/day24_b5_uncertainty_failure_v1.toml"


def _balanced(method: str, offset: float = 0.0) -> tuple[RecordingScore, ...]:
    records: list[RecordingScore] = []
    for role_index, role in enumerate(ROLES):
        for section_index, section in enumerate(SECTIONS):
            for label in (0, 1):
                for item in range(20):
                    records.append(
                        RecordingScore(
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
                                + offset
                            ),
                        )
                    )
    return tuple(sorted(records, key=lambda record: record.alignment_key))


class CompactCnnUncertaintyTest(unittest.TestCase):
    def test_reviewed_config_hashes_and_scope_are_exact(self) -> None:
        spec = load_analysis_spec(CONFIG, PROJECT_ROOT)
        validate_frozen_inputs(spec)
        self.assertEqual(spec.bootstrap_resamples, 5000)
        self.assertEqual(spec.random_seed, 24082026)
        self.assertEqual(tuple(source.method_id for source in spec.sources), METHOD_ORDER)
        self.assertEqual(spec.threshold, 120.02521644045348)

        text = CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("bootstrap_resamples = 5000", "bootstrap_resamples = 100"),
            ("paired_across_methods = true", "paired_across_methods = false"),
            ("retrain_model = false", "retrain_model = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
            ("threshold = 120.02521644045348", "threshold = 100.0"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory() as temp:
                altered = Path(temp) / "analysis.toml"
                altered.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_analysis_spec(altered, PROJECT_ROOT)

    def test_frozen_scores_align_and_reconcile_with_published_metrics(self) -> None:
        spec = load_analysis_spec(CONFIG, PROJECT_ROOT)
        records = {
            source.method_id: load_method_scores(source, spec)
            for source in spec.sources
        }
        reference, arrays = align_method_scores(records)
        points = point_estimates(reference, arrays, spec)
        published = reconcile_point_estimates(points, spec)
        self.assertEqual(len(reference), 240)
        self.assertEqual(len(points), 8)
        self.assertEqual(set(published), set(METHOD_ORDER))
        b5_ranking = next(
            row
            for row in points
            if row["method_id"] == CANDIDATE_METHOD
            and row["split_role"] == "model_selection_source"
        )
        self.assertAlmostEqual(b5_ranking["roc_auc"], 0.6291666666666667)

    def test_validation_rejects_protected_roles_windows_and_alignment_drift(self) -> None:
        spec = load_analysis_spec(CONFIG, PROJECT_ROOT)
        records = list(_balanced(METHOD_ORDER[0]))
        validate_method_scores(records, spec)
        with self.assertRaises(ValueError):
            validate_method_scores(
                [replace(records[0], split_role="final_source_test"), *records[1:]],
                spec,
            )
        with self.assertRaises(ValueError):
            validate_method_scores(
                [replace(records[0], window_count=1), *records[1:]], spec
            )
        by_method = {method: _balanced(method) for method in METHOD_ORDER}
        altered = list(by_method[METHOD_ORDER[-1]])
        altered[0] = replace(altered[0], record_id="different-parent")
        by_method[METHOD_ORDER[-1]] = tuple(altered)
        with self.assertRaisesRegex(ValueError, "identical aligned"):
            align_method_scores(by_method)

    def test_paired_identical_rankings_produce_zero_differences(self) -> None:
        spec = replace(load_analysis_spec(CONFIG, PROJECT_ROOT), bootstrap_resamples=20)
        by_method = {
            method: _balanced(method, offset=index * 10.0)
            for index, method in enumerate(METHOD_ORDER)
        }
        reference, arrays = align_method_scores(by_method)
        points = point_estimates(reference, arrays, spec)
        intervals, differences, section_differences, summary = bootstrap_analysis(
            reference, arrays, points, spec
        )
        self.assertEqual(len(intervals), 24)
        self.assertEqual(len(differences), 18)
        self.assertEqual(len(section_differences), 18)
        self.assertEqual(summary["stable_primary_advantage_against"], [])
        for row in [*differences, *section_differences]:
            self.assertAlmostEqual(row["candidate_minus_reference"], 0.0)
            self.assertAlmostEqual(row["lower"], 0.0)
            self.assertAlmostEqual(row["upper"], 0.0)
            self.assertEqual(row["evidence_classification"], "inconclusive")

    def test_failure_audit_uses_greater_than_or_equal_and_retains_only_errors(self) -> None:
        records = (
            RecordingScore(CANDIDATE_METHOD, "tn", "00", "source", "normal", 0, ROLES[0], 5, 0.0),
            RecordingScore(CANDIDATE_METHOD, "fp", "00", "source", "normal", 0, ROLES[0], 5, 1.0),
            RecordingScore(CANDIDATE_METHOD, "fn", "00", "source", "anomaly", 1, ROLES[0], 5, 0.5),
            RecordingScore(CANDIDATE_METHOD, "tp", "00", "source", "anomaly", 1, ROLES[0], 5, 1.5),
        )
        rows, summary = audit_failures(records, 1.0, 1, 1)
        self.assertEqual([row["record_id"] for row in rows], ["fp", "fn"])
        self.assertEqual([row["outcome"] for row in rows], ["false_positive", "false_negative"])
        self.assertEqual(rows[0]["score_minus_threshold"], 0.0)
        self.assertEqual(summary["outcome_counts"]["true_positive"], 1)


if __name__ == "__main__":
    unittest.main()
