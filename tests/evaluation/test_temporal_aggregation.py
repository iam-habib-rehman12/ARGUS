"""Unit tests for recording-level temporal window aggregation and Group D/E ablation."""

from __future__ import annotations

import unittest

import numpy as np

from argus.evaluation.score_standardization import ScoreStandardizationLeakageError
from argus.evaluation.temporal_aggregation import (
    SUPPORTED_AGGREGATION_METHODS,
    aggregate_windows_to_recordings,
    build_recording_window_score_rows,
    evaluate_scoring_and_aggregation_grid,
    reduce_window_scores,
)


def _build_synthetic_lineage() -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic 5-window-per-recording dataset with transient impulsive anomalies."""
    rng = np.random.default_rng(20261020)
    lineage_rows: list[dict[str, str]] = []
    train_indices: list[int] = []
    train_scores: list[float] = []
    eval_indices: list[int] = []
    eval_scores: list[float] = []

    section_scales = {"00": (100.0, 20.0), "01": (10.0, 2.0), "02": (30.0, 5.0)}
    row_cursor = 0

    for sec, (loc, scale) in section_scales.items():
        # 20 training normal recordings per section (5 windows each)
        for rec_idx in range(20):
            rec_id = f"train_{sec}_{rec_idx:03d}"
            file_hash = f"{hash(rec_id) & ((1 << 64) - 1):064x}"
            for win_idx in range(5):
                lineage_rows.append(
                    {
                        "row_index": str(row_cursor),
                        "parent_file_id": rec_id,
                        "parent_file_sha256": file_hash,
                        "parent_recording_lineage": f"lin_{rec_id}",
                        "inherited_split_role": "model_train_source_normal",
                        "inherited_access_class": "development",
                        "section": sec,
                        "domain": "source",
                        "condition_label": "normal",
                        "label": "0",
                        "window_index": str(win_idx),
                    }
                )
                train_indices.append(row_cursor)
                train_scores.append(float(loc + rng.normal(0.0, scale)))
                row_cursor += 1

        # 10 calibration normal + 10 calibration anomaly recordings per section
        # Anomalies have 4 normal windows and 1 strong impulsive spike window!
        for role in ("threshold_calibration_source", "model_selection_source"):
            for is_anom in (0, 1):
                cond = "anomaly" if is_anom else "normal"
                for rec_idx in range(10):
                    rec_id = f"{role}_{sec}_{cond}_{rec_idx:03d}"
                    file_hash = f"{hash(rec_id) & ((1 << 64) - 1):064x}"
                    for win_idx in range(5):
                        lineage_rows.append(
                            {
                                "row_index": str(row_cursor),
                                "parent_file_id": rec_id,
                                "parent_file_sha256": file_hash,
                                "parent_recording_lineage": f"lin_{rec_id}",
                                "inherited_split_role": role,
                                "inherited_access_class": "development",
                                "section": sec,
                                "domain": "source",
                                "condition_label": cond,
                                "label": str(is_anom),
                                "window_index": str(win_idx),
                            }
                        )
                        eval_indices.append(row_cursor)
                        base = float(loc + rng.normal(0.0, scale * 0.6))
                        if is_anom == 1 and win_idx == 2:
                            # Single impulsive fault window (+5 sigma spike)
                            base += 5.5 * scale
                        eval_scores.append(base)
                        row_cursor += 1

    return (
        lineage_rows,
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(train_scores, dtype=np.float64),
        np.asarray(eval_indices, dtype=np.int64),
        np.asarray(eval_scores, dtype=np.float64),
    )


class TemporalAggregationTest(unittest.TestCase):
    def test_reduce_window_scores_exact_values(self) -> None:
        scores = [10.0, 20.0, 30.0, 40.0, 100.0]
        self.assertAlmostEqual(reduce_window_scores(scores, "mean"), 40.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "max"), 100.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "top_2_mean"), 70.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "top_3_mean"), 170.0 / 3.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "percentile_80"), 52.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "percentile_90"), 76.0)
        self.assertAlmostEqual(reduce_window_scores(scores, "trimmed_mean"), 30.0)

    def test_reduce_window_scores_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            reduce_window_scores([], "mean")
        with self.assertRaises(ValueError):
            reduce_window_scores([1.0, float("nan")], "mean")
        with self.assertRaises(ValueError):
            reduce_window_scores([1.0, 2.0], "unsupported_rule")

    def test_protected_roles_rejected_during_window_aggregation(self) -> None:
        for forbidden_role in (
            "normal_validation_source",
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ):
            rows = [
                {
                    "row_index": "0",
                    "parent_file_id": "rec_0",
                    "parent_file_sha256": "a" * 64,
                    "parent_recording_lineage": "lin_0",
                    "inherited_split_role": forbidden_role,
                    "inherited_access_class": "protected",
                    "section": "00",
                    "domain": "source",
                    "condition_label": "normal",
                    "label": "0",
                    "window_index": "0",
                }
            ]
            with self.assertRaises(ScoreStandardizationLeakageError):
                aggregate_windows_to_recordings(
                    rows,
                    np.asarray([0], dtype=np.int64),
                    np.asarray([1.5], dtype=np.float64),
                    expected_windows_per_recording=1,
                )

    def test_Incomplete_window_sequence_raises_value_error(self) -> None:
        rows = [
            {
                "row_index": "0",
                "parent_file_id": "rec_0",
                "parent_file_sha256": "a" * 64,
                "parent_recording_lineage": "lin_0",
                "inherited_split_role": "model_selection_source",
                "inherited_access_class": "development",
                "section": "00",
                "domain": "source",
                "condition_label": "normal",
                "label": "0",
                "window_index": "0",
            }
        ]
        with self.assertRaises(ValueError):
            aggregate_windows_to_recordings(
                rows,
                np.asarray([0], dtype=np.int64),
                np.asarray([1.5], dtype=np.float64),
                expected_windows_per_recording=5,
            )

    def test_max_and_top_k_outperform_mean_on_impulsive_single_window_anomalies(self) -> None:
        lineage_rows, train_idx, train_scores, eval_idx, eval_scores = (
            _build_synthetic_lineage()
        )
        cells = evaluate_scoring_and_aggregation_grid(
            lineage_rows,
            train_idx,
            train_scores,
            eval_idx,
            eval_scores,
            aggregation_methods=SUPPORTED_AGGREGATION_METHODS,
            standardization_modes=("none", "zscore", "iqr"),
        )
        lookup = {
            (c.aggregation_method, c.standardization_mode, c.split_role, c.section): c
            for c in cells
        }
        mean_none = lookup[("mean", "none", "model_selection_source", "overall")]
        max_iqr = lookup[("max", "iqr", "model_selection_source", "overall")]
        top2_zscore = lookup[("top_2_mean", "zscore", "model_selection_source", "overall")]

        # Max/Top-2 with standardization must strongly outperform unstandardized mean
        # when anomalies are transient 1-window spikes across heterogeneous section scales
        self.assertGreater(max_iqr.roc_auc, mean_none.roc_auc)
        self.assertGreater(top2_zscore.roc_auc, mean_none.roc_auc)
        self.assertGreater(max_iqr.recall, mean_none.recall)

    def test_build_recording_window_score_rows_and_calibration_fit_role(self) -> None:
        lineage_rows, train_idx, train_scores, eval_idx, eval_scores = (
            _build_synthetic_lineage()
        )
        win_rows = build_recording_window_score_rows(
            lineage_rows,
            eval_idx,
            eval_scores,
            method_id="test_b5",
            expected_windows_per_recording=5,
        )
        self.assertEqual(len(win_rows), 120)
        first = win_rows[0]
        for w in range(5):
            self.assertIn(f"window_{w}_score", first)
        expected_mean = np.mean([float(first[f"window_{w}_score"]) for w in range(5)])
        self.assertAlmostEqual(float(first["score"]), float(expected_mean), places=12)

        cal_cells = evaluate_scoring_and_aggregation_grid(
            lineage_rows,
            train_idx,
            train_scores,
            eval_idx,
            eval_scores,
            aggregation_methods=("mean", "max", "percentile_90"),
            standardization_modes=("none", "zscore", "iqr"),
            standardizer_fit_role="threshold_calibration_source",
        )
        self.assertTrue(
            any(
                c.standardizer_fit_role == "threshold_calibration_source"
                for c in cal_cells
                if c.standardization_mode != "none"
            )
        )


if __name__ == "__main__":
    unittest.main()
