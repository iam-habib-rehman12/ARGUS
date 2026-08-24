"""Known-answer and provenance tests for Day 11 binary evaluation."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.evaluation.metrics import (  # noqa: E402
    ScoreRecord,
    build_synthetic_evaluation,
    evaluate_records,
    fit_conservative_normal_threshold,
    load_evaluation_spec,
    load_score_fixture,
    partial_roc_auc_binary,
    roc_auc_binary,
    roc_curve_binary,
    threshold_metrics_binary,
)


CONFIG_PATH = PROJECT_ROOT / "configs/evaluation/synthetic_metrics_v1.toml"


class EvaluationMetricsTest(unittest.TestCase):
    """Prove metric values independently of any anomaly model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_evaluation_spec(CONFIG_PATH, PROJECT_ROOT)
        cls.fixture = load_score_fixture(cls.spec.fixture_csv_path)

    def _changed_config(self, old: str, new: str) -> None:
        payload = CONFIG_PATH.read_text(encoding="utf-8").replace(old, new)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.toml"
            path.write_text(payload, encoding="utf-8")
            load_evaluation_spec(path, PROJECT_ROOT)

    def _calibration_record(
        self,
        index: int,
        score: float,
        **changes: object,
    ) -> ScoreRecord:
        record = ScoreRecord(
            record_id=f"cal-{index}",
            fixture_partition="threshold_calibration",
            domain="source",
            section="00",
            condition_label="normal",
            label=0,
            score=score,
            data_role="threshold_calibration_source",
        )
        return replace(record, **changes)

    def test_configuration_rejects_metric_direction_and_scope_drift(self) -> None:
        changes = (
            (
                'direction = "higher_is_more_anomalous"',
                'direction = "lower_is_more_anomalous"',
                "score convention",
            ),
            (
                "maximum_false_positive_rate = 0.1",
                "maximum_false_positive_rate = 0.2",
                "partial-AUC convention",
            ),
            (
                'threshold_comparison = "score_greater_than_or_equal"',
                'threshold_comparison = "score_greater_than"',
                "score convention",
            ),
            ("train_model = false", "train_model = true", "scope violation"),
            (
                "access_final_test = false",
                "access_final_test = true",
                "scope violation",
            ),
        )
        for old, new, message in changes:
            with self.subTest(change=new):
                with self.assertRaisesRegex(ValueError, message):
                    self._changed_config(old, new)

    def test_roc_auc_has_known_perfect_reversed_tied_and_overlap_values(self) -> None:
        labels = [0, 0, 1, 1]
        self.assertEqual(roc_auc_binary(labels, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc_binary(labels, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(roc_auc_binary([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(roc_auc_binary(labels, [0.1, 0.4, 0.35, 0.8]), 0.75)

        tied_curve = roc_curve_binary([0, 1], [0.5, 0.5])
        self.assertEqual(tied_curve.false_positive_rates, (0.0, 1.0))
        self.assertEqual(tied_curve.true_positive_rates, (0.0, 1.0))

    def test_partial_auc_raw_and_standardized_values_are_known(self) -> None:
        result = partial_roc_auc_binary(
            [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.5
        )
        self.assertEqual(result["raw_area"], 0.25)
        self.assertAlmostEqual(result["standardized_area"], 2.0 / 3.0)

        perfect = partial_roc_auc_binary(
            [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.1
        )
        self.assertAlmostEqual(perfect["raw_area"], 0.1)
        self.assertAlmostEqual(perfect["standardized_area"], 1.0)

    def test_metrics_reject_single_class_nonbinary_nonfinite_and_wrong_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "both normal and anomaly"):
            roc_auc_binary([0, 0], [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "integer 0 and 1"):
            roc_auc_binary([0, 2], [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "finite"):
            roc_auc_binary([0, 1], [0.1, np.nan])
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            roc_auc_binary([[0, 1]], [[0.1, 0.2]])
        with self.assertRaisesRegex(ValueError, "equally sized"):
            roc_auc_binary([0, 1], [0.1])

    def test_threshold_confusion_precision_recall_f1_and_fpr_are_known(self) -> None:
        result = threshold_metrics_binary(
            [0, 0, 1, 1], [0.1, 0.7, 0.6, 0.9], 0.65
        )
        self.assertEqual(
            result["confusion_matrix"],
            {
                "true_negative": 1,
                "false_positive": 1,
                "false_negative": 1,
                "true_positive": 1,
            },
        )
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["false_positive_rate"], 0.5)
        self.assertEqual(result["accuracy_non_headline"], 0.5)
        self.assertEqual(result["undefined_metrics"], [])

    def test_undefined_threshold_metrics_are_null_not_fabricated_zero(self) -> None:
        result = threshold_metrics_binary([0, 0], [0.1, 0.2], 0.5)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])
        self.assertEqual(
            result["undefined_metrics"], ["f1", "precision", "recall"]
        )

    def test_normal_threshold_is_conservative_and_tie_safe(self) -> None:
        records = [
            self._calibration_record(index, (index + 1) / 10)
            for index in range(10)
        ]
        result = fit_conservative_normal_threshold(records, 0.1)
        self.assertEqual(result["threshold"], 1.0)
        self.assertEqual(result["allowed_false_positive_count"], 1)
        self.assertEqual(result["observed_false_positive_count"], 1)

        tied = records[:-2] + [
            self._calibration_record(8, 1.0),
            self._calibration_record(9, 1.0),
        ]
        tied_result = fit_conservative_normal_threshold(tied, 0.1)
        self.assertGreater(tied_result["threshold"], 1.0)
        self.assertEqual(tied_result["observed_false_positive_count"], 0)

    def test_threshold_fit_rejects_wrong_role_partition_domain_anomaly_and_final(self) -> None:
        valid = self._calibration_record(0, 0.1)
        contaminated = (
            (replace(valid, fixture_partition="evaluation"), "non-calibration"),
            (replace(valid, data_role="final_source_test"), "forbidden data role"),
            (replace(valid, domain="target"), "source-domain"),
            (
                replace(valid, condition_label="anomaly", label=1),
                "contains an anomaly",
            ),
        )
        for row, message in contaminated:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    fit_conservative_normal_threshold([row], 0.1)

    def test_fixture_reports_source_target_and_section_cells_separately(self) -> None:
        calibration = [
            row for row in self.fixture if row.fixture_partition == "threshold_calibration"
        ]
        evaluation = [
            row for row in self.fixture if row.fixture_partition == "evaluation"
        ]
        threshold = fit_conservative_normal_threshold(calibration, 0.1)
        report = evaluate_records(
            evaluation,
            threshold=float(threshold["threshold"]),
            maximum_false_positive_rate=0.1,
            required_domains=("source", "target"),
            required_sections=("00", "01", "02"),
            quantiles=(0.0, 0.25, 0.5, 0.75, 1.0),
            histogram_edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        )
        self.assertEqual(set(report["domains"]), {"source", "target"})
        self.assertEqual(len(report["section_domain_cells"]), 6)
        self.assertEqual(report["domains"]["source"]["roc_auc"], 1.0)
        self.assertAlmostEqual(report["domains"]["target"]["roc_auc"], 5.0 / 6.0)
        self.assertAlmostEqual(report["macro_domain_roc_auc"], 11.0 / 12.0)
        self.assertEqual(
            report["domains"]["source"]["thresholded"]["confusion_matrix"],
            {
                "true_negative": 6,
                "false_positive": 0,
                "false_negative": 3,
                "true_positive": 3,
            },
        )
        self.assertEqual(
            report["domains"]["target"]["thresholded"]["confusion_matrix"],
            {
                "true_negative": 4,
                "false_positive": 2,
                "false_negative": 2,
                "true_positive": 4,
            },
        )

    def test_synthetic_evidence_build_is_deterministic_and_scope_limited(self) -> None:
        first = build_synthetic_evaluation(self.spec, CONFIG_PATH)
        second = build_synthetic_evaluation(self.spec, CONFIG_PATH)
        first_text = json.dumps(first, indent=2, sort_keys=True, allow_nan=False) + "\n"
        second_text = json.dumps(second, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(first_text, second_text)
        self.assertEqual(
            hashlib.sha256(first_text.encode("utf-8")).hexdigest(),
            hashlib.sha256(second_text.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(first["source"]["real_dataset_files_loaded"], 0)
        self.assertEqual(first["source"]["real_model_score_files_loaded"], 0)
        self.assertTrue(first["scope_guard"]["synthetic_fixture_only"])
        self.assertFalse(first["scope_guard"]["model_trained"])
        self.assertFalse(first["scope_guard"]["final_test_accessed"])


if __name__ == "__main__":
    unittest.main()
