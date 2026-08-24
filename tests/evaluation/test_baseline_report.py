"""Acceptance tests for the Day 13 frozen-baseline evaluation report."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.evaluation.baseline_report import (  # noqa: E402
    build_baseline_evaluation,
    load_baseline_evaluation_spec,
    load_development_scores,
)


CONFIG_PATH = PROJECT_ROOT / "configs/evaluation/day13_ocsvm_baseline_report_v1.toml"


class BaselineReportTest(unittest.TestCase):
    """Prove reconciliation, development-only scope, and deterministic output."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_baseline_evaluation_spec(CONFIG_PATH, PROJECT_ROOT)

    def test_configuration_rejects_scope_metric_and_role_drift(self) -> None:
        original = CONFIG_PATH.read_text(encoding="utf-8")
        changes = (
            ("access_final_source_test = false", "access_final_source_test = true", "scope"),
            ("maximum_false_positive_rate = 0.1", "maximum_false_positive_rate = 0.2", "maximum FPR"),
            (
                'allowed_roles = ["model_selection_source", "threshold_calibration_source"]',
                'allowed_roles = ["model_selection_source", "final_source_test"]',
                "allowed roles",
            ),
        )
        for old, new, message in changes:
            with self.subTest(change=new), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "changed.toml"
                path.write_text(original.replace(old, new), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_baseline_evaluation_spec(path, PROJECT_ROOT)

    def test_scores_are_exactly_the_two_source_development_roles(self) -> None:
        rows = load_development_scores(self.spec)
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({row.record_id for row in rows}), 240)
        self.assertEqual({row.domain for row in rows}, {"source"})
        self.assertEqual(
            {row.split_role for row in rows},
            {"model_selection_source", "threshold_calibration_source"},
        )
        self.assertEqual({row.window_count for row in rows}, {5})

    def test_score_hash_and_protected_role_tampering_are_rejected(self) -> None:
        original = self.spec.score_csv_path.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scores.csv"
            path.write_text(original.replace(",source,normal,", ",source,normal,", 1) + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_development_scores(replace(self.spec, score_csv_path=path))

            protected = original.replace(
                "model_selection_source", "final_source_test", 1
            )
            path.write_text(protected, encoding="utf-8", newline="")
            changed_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "protected or unexpected role"):
                load_development_scores(
                    replace(
                        self.spec,
                        score_csv_path=path,
                        score_csv_sha256=changed_hash,
                    )
                )

    def test_clean_run_reconciles_metrics_threshold_and_errors(self) -> None:
        artifacts = build_baseline_evaluation(self.spec)
        report = artifacts.report
        self.assertEqual(report["reconciliation"]["status"], "pass")
        self.assertGreater(report["reconciliation"]["independent_values_checked"], 50)
        self.assertAlmostEqual(
            report["development_results"]["model_selection"]["macro_section_roc_auc"],
            0.5925,
        )
        self.assertAlmostEqual(
            report["development_results"]["threshold_calibration"]["overall"]["roc_auc"],
            0.5505555555555556,
        )
        self.assertEqual(report["error_analysis"]["total_false_positive"], 6)
        self.assertEqual(report["error_analysis"]["total_false_negative"], 48)
        self.assertEqual(
            report["conclusion"]["result_classification"],
            "weak_development_baseline_not_effectiveness_evidence",
        )
        self.assertFalse(report["conclusion"]["candidate_grid_expanded_after_results"])

    def test_report_is_deterministic_and_scope_limited(self) -> None:
        first = build_baseline_evaluation(self.spec)
        second = build_baseline_evaluation(self.spec)
        first_text = json.dumps(first.report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        second_text = json.dumps(second.report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(first_text, second_text)
        self.assertEqual(first.metrics_csv, second.metrics_csv)
        self.assertEqual(first.distributions_csv, second.distributions_csv)
        self.assertEqual(first.representative_errors_csv, second.representative_errors_csv)
        self.assertEqual(first.distribution_svg, second.distribution_svg)
        self.assertIn("section 02", first.distribution_svg)
        scope = first.report["scope_guard"]
        self.assertTrue(scope["score_table_only"])
        self.assertFalse(scope["audio_loaded"])
        self.assertFalse(scope["feature_cache_loaded"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])


if __name__ == "__main__":
    unittest.main()
