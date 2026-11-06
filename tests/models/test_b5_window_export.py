"""Tests for the B5 K=5 window-score export (WP-1.2 / BLK-001/BLK-002)."""

from __future__ import annotations

import unittest

import numpy as np

from argus.models.compact_cnn_development import DevelopmentLineage
from argus.models.due_demand_b5 import (
    CONTROL_ID,
    METHOD_ID,
    WINDOW_SCORE_COLUMNS,
    _condition_window_rows,
    _train_window_rows,
)


def _row(
    record_id: str,
    window_index: int,
    *,
    section: str = "00",
    label: int = 0,
    role: str = "model_selection_source",
) -> dict[str, str]:
    return {
        "parent_file_id": record_id,
        "window_index": str(window_index),
        "section": section,
        "domain": "source",
        "condition_label": "normal" if label == 0 else "anomaly",
        "label": str(label),
        "inherited_split_role": role,
        "parent_file_sha256": f"sha_{record_id}",
        "parent_recording_lineage": "unknown",
        "inherited_access_class": "development",
    }


def _lineage(rows: list[dict[str, str]]) -> DevelopmentLineage:
    return DevelopmentLineage(
        rows=tuple(rows),
        training_indices=np.asarray([], dtype=np.int64),
        training_labels=np.asarray([], dtype=np.int64),
        scoring_indices=np.arange(len(rows), dtype=np.int64),
        scoring_labels=np.asarray([int(r["label"]) for r in rows], dtype=np.int64),
    )


class B5WindowExportTest(unittest.TestCase):
    def test_export_columns_include_all_five_windows(self) -> None:
        for index in range(5):
            self.assertIn(f"window_{index}_score", WINDOW_SCORE_COLUMNS)
        self.assertIn("score", WINDOW_SCORE_COLUMNS)
        self.assertIn("method_id", WINDOW_SCORE_COLUMNS)

    def test_window_rows_preserve_order_and_metadata(self) -> None:
        rows = [_row("rec_a", i) for i in range(5)] + [_row("rec_b", i, label=1) for i in range(5)]
        lineage = _lineage(rows)
        window_scores = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        record_rows = [
            {"record_id": "rec_a", "score": 3.0},
            {"record_id": "rec_b", "score": 30.0},
        ]

        merged = _condition_window_rows(
            lineage,
            window_scores,
            record_rows,
            seed=22082026,
            arm_id=CONTROL_ID,
            condition="unaugmented_control",
            evaluation_condition="clean",
            snr_db="none",
        )

        self.assertEqual(len(merged), 2)
        by_id = {row["record_id"]: row for row in merged}
        self.assertEqual(by_id["rec_a"]["window_0_score"], 1.0)
        self.assertEqual(by_id["rec_a"]["window_4_score"], 5.0)
        self.assertEqual(by_id["rec_a"]["score"], 3.0)
        self.assertEqual(by_id["rec_b"]["window_0_score"], 10.0)
        self.assertEqual(by_id["rec_b"]["score"], 30.0)
        for row in merged:
            self.assertEqual(row["method_id"], METHOD_ID)
            self.assertEqual(row["seed"], 22082026)
            self.assertEqual(row["arm_id"], CONTROL_ID)
            self.assertEqual(row["evaluation_condition"], "clean")
            self.assertEqual(row["snr_db"], "none")
            self.assertEqual(row["window_count"], 5)

    def test_window_mean_mismatch_is_rejected(self) -> None:
        rows = [_row("rec_a", i) for i in range(5)]
        lineage = _lineage(rows)
        with self.assertRaises(ValueError):
            _condition_window_rows(
                lineage,
                np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]),
                [{"record_id": "rec_a", "score": 3.5}],
                seed=22082026,
                arm_id=CONTROL_ID,
                condition="unaugmented_control",
                evaluation_condition="clean",
                snr_db="none",
            )

    def test_train_window_rows_are_fit_role_only(self) -> None:
        rows = [
            _row(f"train_{i}", window_index, role="model_train_source_normal")
            for i in range(2700)
            for window_index in range(5)
        ]
        lineage = DevelopmentLineage(
            rows=tuple(rows),
            training_indices=np.arange(len(rows), dtype=np.int64),
            training_labels=np.zeros(len(rows), dtype=np.int64),
            scoring_indices=np.asarray([], dtype=np.int64),
            scoring_labels=np.asarray([], dtype=np.int64),
        )
        scores = np.arange(len(rows), dtype=np.float64)
        merged = _train_window_rows(
            lineage,
            scores,
            seed=22082026,
            arm_id=CONTROL_ID,
            condition="unaugmented_control",
        )

        self.assertEqual(len(merged), 2700)
        for row in merged:
            self.assertEqual(row["split_role"], "model_train_source_normal")
            self.assertEqual(row["evaluation_condition"], "train_normal")
            self.assertEqual(row["seed"], 22082026)
            self.assertEqual(row["arm_id"], CONTROL_ID)
            self.assertEqual(row["window_count"], 5)

    def test_train_window_rows_reject_non_fit_role(self) -> None:
        rows = [
            _row(f"train_{i}", window_index, role="model_selection_source")
            for i in range(2700)
            for window_index in range(5)
        ]
        lineage = DevelopmentLineage(
            rows=tuple(rows),
            training_indices=np.arange(len(rows), dtype=np.int64),
            training_labels=np.zeros(len(rows), dtype=np.int64),
            scoring_indices=np.asarray([], dtype=np.int64),
            scoring_labels=np.asarray([], dtype=np.int64),
        )
        with self.assertRaises(ValueError):
            _train_window_rows(
                lineage,
                np.arange(len(rows), dtype=np.float64),
                seed=22082026,
                arm_id=CONTROL_ID,
                condition="unaugmented_control",
            )

    def test_protected_role_is_rejected(self) -> None:
        rows = [
            _row("rec_a", i, role="final_source_test")
            for i in range(5)
        ]
        lineage = _lineage(rows)
        with self.assertRaises(ValueError):
            _condition_window_rows(
                lineage,
                np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]),
                [{"record_id": "rec_a", "score": 3.0}],
                seed=22082026,
                arm_id=CONTROL_ID,
                condition="unaugmented_control",
                evaluation_condition="clean",
                snr_db="none",
            )


if __name__ == "__main__":
    unittest.main()
