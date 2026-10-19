"""Unit tests for the read-only diagnostic analysis module."""

from __future__ import annotations

import unittest

from argus.evaluation.diagnostic_analysis import (
    DiagnosticScoreRecord,
    analyze_per_section_distributions,
    apply_section_standardization,
    evaluate_threshold_by_section,
    fit_section_standardizers,
    validate_diagnostic_records,
)


class DiagnosticAnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_records = (
            DiagnosticScoreRecord("rec1", "00", "normal", 0, "model_selection_source", 80.0),
            DiagnosticScoreRecord("rec2", "00", "normal", 0, "model_selection_source", 90.0),
            DiagnosticScoreRecord("rec3", "00", "anomaly", 1, "model_selection_source", 140.0),
            DiagnosticScoreRecord("rec4", "01", "normal", 0, "model_selection_source", 50.0),
            DiagnosticScoreRecord("rec5", "01", "normal", 0, "model_selection_source", 60.0),
            DiagnosticScoreRecord("rec6", "01", "anomaly", 1, "model_selection_source", 90.0),
        )

    def test_forbidden_roles_are_strictly_rejected(self) -> None:
        forbidden = [
            DiagnosticScoreRecord("f1", "00", "normal", 0, "normal_validation_source", 80.0),
            DiagnosticScoreRecord("f2", "00", "normal", 0, "reserved_target_adaptation_normal", 80.0),
            DiagnosticScoreRecord("f3", "00", "normal", 0, "final_source_test", 80.0),
            DiagnosticScoreRecord("f4", "00", "normal", 0, "final_target_test", 80.0),
        ]
        for bad_record in forbidden:
            with self.assertRaisesRegex(ValueError, "strictly forbidden"):
                validate_diagnostic_records([bad_record])

    def test_unallowed_roles_are_rejected(self) -> None:
        unknown = DiagnosticScoreRecord("u1", "00", "normal", 0, "custom_unverified_role", 80.0)
        with self.assertRaisesRegex(ValueError, "not an allowed diagnostic role"):
            validate_diagnostic_records([unknown])

    def test_non_finite_scores_are_rejected(self) -> None:
        bad_score = DiagnosticScoreRecord("b1", "00", "normal", 0, "model_selection_source", float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite score"):
            validate_diagnostic_records([bad_score])

    def test_per_section_distribution_statistics(self) -> None:
        stats = analyze_per_section_distributions(self.valid_records)
        self.assertIn("00", stats)
        self.assertIn("01", stats)

        sec00_norm = stats["00"]["normal"]
        self.assertEqual(sec00_norm.count, 2)
        self.assertEqual(sec00_norm.minimum, 80.0)
        self.assertEqual(sec00_norm.maximum, 90.0)
        self.assertEqual(sec00_norm.mean, 85.0)
        self.assertEqual(sec00_norm.standard_deviation, 5.0)

    def test_global_threshold_causes_scale_dependent_blindness(self) -> None:
        # A global threshold of 100 detects the anomaly in section 00 (score 140)
        # but misses the anomaly in section 01 (score 90), blinding section 01.
        impacts = evaluate_threshold_by_section(self.valid_records, threshold=100.0)
        sec00 = next(imp for imp in impacts if imp.section == "00")
        sec01 = next(imp for imp in impacts if imp.section == "01")

        self.assertEqual(sec00.recall, 1.0)
        self.assertEqual(sec01.recall, 0.0)  # Blinded!

    def test_per_section_standardization_recovers_normalized_scale(self) -> None:
        normals = [r for r in self.valid_records if r.label == 0]
        params = fit_section_standardizers(normals, method="zscore")
        std_records = apply_section_standardization(self.valid_records, params)

        # Standardized threshold at z = 2.0
        # In section 00: anomaly score 140 -> (140 - 85) / 5 = +11.0 > 2.0 -> detected
        # In section 01: anomaly score 90 -> (90 - 55) / 5 = +7.0 > 2.0 -> detected!
        impacts = evaluate_threshold_by_section(std_records, threshold=2.0)
        sec00 = next(imp for imp in impacts if imp.section == "00")
        sec01 = next(imp for imp in impacts if imp.section == "01")

        self.assertEqual(sec00.recall, 1.0)
        self.assertEqual(sec01.recall, 1.0)  # Recovered!


if __name__ == "__main__":
    unittest.main()
