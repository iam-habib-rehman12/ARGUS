"""Tests for the B5 K=5 window-score export (WP-1.2 / BLK-001/BLK-002)."""

from __future__ import annotations

import importlib.util
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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


class B5WindowExportVerifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.script = Path(__file__).resolve().parents[2] / "scripts/verify_b5_window_export.py"
        spec = importlib.util.spec_from_file_location("b5_window_export_verifier_test", self.script)
        self.verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.verifier)

    @staticmethod
    def _synthetic_rows() -> tuple[tuple[dict[str, str], ...], tuple[dict[str, str], ...]]:
        seeds = ("22082026", "22082027", "22082028")
        arms = ("due-b5-unaugmented-v1", "due-b5-demand-augmented-v1")
        conditions = (
            "clean", "demand_snr_+12db", "demand_snr_+6db",
            "demand_snr_+0db", "demand_snr_-6db",
        )
        roles = ("model_selection_source", "threshold_calibration_source")

        def row(seed: str, arm: str, condition: str, role: str, index: int) -> dict[str, str]:
            label = int(role != "model_train_source_normal" and index >= 60)
            score = "9.0" if label else "1.0"
            return {
                "seed": seed,
                "arm_id": arm,
                "evaluation_condition": condition,
                "record_id": f"synthetic-{role}-{index}",
                "split_role": role,
                "label": str(label),
                "section": f"{index % 3:02d}",
                "score": score,
                "window_count": "5",
                **{f"window_{window}_score": score for window in range(5)},
            }

        windows = tuple(
            row(seed, arm, condition, role, index)
            for seed in seeds for arm in arms for condition in conditions
            for role in roles for index in range(120)
        )
        training = tuple(
            row(seed, arm, "train_normal", "model_train_source_normal", index)
            for seed in seeds for arm in arms for index in range(2700)
        )
        return windows, training

    def _assert_rows_rejected(self, windows, scores, training, *, message=None) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "verification_receipt.json"
            with patch.object(self.verifier, "_load", side_effect=(windows, scores, training)):
                if message is None:
                    with self.assertRaises(ValueError):
                        self.verifier.verify(
                            root / "windows.csv", root / "scores.csv", root / "train.csv", output
                        )
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        self.verifier.verify(
                            root / "windows.csv", root / "scores.csv", root / "train.csv", output
                        )
            self.assertFalse(output.exists())

    def test_non_finite_window_quantities_are_rejected_before_arithmetic(self) -> None:
        windows, training = self._synthetic_rows()
        scores = tuple(dict(row) for row in windows)
        for column in (*self.verifier.WINDOW_COLUMNS, "score"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(column=column, value=value):
                    invalid = ({**windows[0], column: value}, *windows[1:])
                    with patch.object(
                        self.verifier.np, "mean", side_effect=AssertionError("Non-finite inputs must be rejected before arithmetic")
                    ):
                        self._assert_rows_rejected(invalid, scores, training, message="Non-finite")

    def test_non_finite_recording_reference_scores_are_rejected_before_arithmetic(self) -> None:
        windows, training = self._synthetic_rows()
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                scores = ({**windows[0], "score": value}, *windows[1:])
                with patch.object(
                    self.verifier.np, "mean", side_effect=AssertionError("Non-finite inputs must be rejected before arithmetic")
                ):
                    self._assert_rows_rejected(windows, scores, training, message="Non-finite")

    def test_non_finite_train_quantities_are_rejected_before_arithmetic(self) -> None:
        _, training = self._synthetic_rows()
        for column in (*self.verifier.WINDOW_COLUMNS, "score"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(column=column, value=value):
                    invalid = ({**training[0], column: value}, *training[1:])
                    with patch.object(
                        self.verifier.np, "mean", side_effect=AssertionError("Non-finite inputs must be rejected before arithmetic")
                    ), self.assertRaisesRegex(ValueError, "Non-finite"):
                        self.verifier._verify_train_rows(invalid)

    def test_window_recording_metadata_mismatch_is_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        for column, value in (("split_role", "threshold_calibration_source"), ("label", "1"), ("section", "01")):
            with self.subTest(column=column):
                scores = ({**windows[0], column: value}, *windows[1:])
                self._assert_rows_rejected(windows, scores, training, message="metadata mismatch")

    def test_missing_metadata_is_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        for column in ("split_role", "label", "section", "record_id"):
            for source in ("window", "recording"):
                with self.subTest(column=column, source=source):
                    incomplete = dict(windows[0])
                    incomplete.pop(column)
                    changed = (incomplete, *windows[1:])
                    self._assert_rows_rejected(
                        changed if source == "window" else windows,
                        changed if source == "recording" else windows,
                        training,
                        message="Missing metadata",
                    )

    def test_empty_metadata_is_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        for column in ("split_role", "label", "section", "record_id"):
            with self.subTest(column=column):
                changed = ({**windows[0], column: ""}, *windows[1:])
                self._assert_rows_rejected(changed, windows, training, message="Missing metadata")

    def test_recording_role_is_validated_independently(self) -> None:
        windows, training = self._synthetic_rows()
        scores = ({**windows[0], "split_role": "final_source_test"}, *windows[1:])
        self._assert_rows_rejected(windows, scores, training, message="Prohibited split role")

    def test_duplicate_window_or_recording_key_is_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        changed = (windows[0], windows[0], *windows[2:])
        for source in ("window", "recording"):
            with self.subTest(source=source):
                self._assert_rows_rejected(
                    changed if source == "window" else windows,
                    changed if source == "recording" else windows,
                    training,
                    message="Duplicate",
                )

    def test_missing_recording_identity_is_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        scores = ({**windows[0], "record_id": "synthetic-other-recording"}, *windows[1:])
        self._assert_rows_rejected(windows, scores, training, message="missing from recording scores")

    def test_window_and_recording_counts_are_required(self) -> None:
        windows, training = self._synthetic_rows()
        for source in ("window", "recording"):
            with self.subTest(source=source):
                self._assert_rows_rejected(
                    windows[:-1] if source == "window" else windows,
                    windows[:-1] if source == "recording" else windows,
                    training,
                    message="Expected 7,200",
                )

    def test_window_count_is_required(self) -> None:
        windows, training = self._synthetic_rows()
        changed = ({**windows[0], "window_count": "4"}, *windows[1:])
        self._assert_rows_rejected(changed, windows, training, message="Unexpected window_count")

    def test_train_key_and_counts_are_required(self) -> None:
        windows, training = self._synthetic_rows()
        for changed in (training[:-1], (training[0], training[0], *training[2:])):
            with self.subTest(rows=len(changed)):
                self._assert_rows_rejected(windows, windows, changed)

    def test_finite_window_and_recording_parity_mismatches_are_rejected(self) -> None:
        windows, training = self._synthetic_rows()
        changed = ({**windows[0], "window_0_score": "2.0"}, *windows[1:])
        self._assert_rows_rejected(changed, windows, training, message="Window-mean mismatch")
        scores = ({**windows[0], "score": "2.0"}, *windows[1:])
        self._assert_rows_rejected(windows, scores, training, message="Recording score mismatch")

    def test_cli_requires_explicit_output_before_input_access(self) -> None:
        with patch.object(
            self.verifier, "_load", side_effect=AssertionError("Must not read input scores")
        ) as load, patch("sys.argv", [str(self.script)]), patch(
            "sys.stderr", new_callable=StringIO
        ) as stderr, self.assertRaises(SystemExit) as result:
            self.verifier.main()
        self.assertEqual(result.exception.code, 2)
        self.assertIn("--output", stderr.getvalue())
        load.assert_not_called()

    def test_existing_receipt_is_preserved_before_input_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "existing_receipt.json"
            payload = b"synthetic existing receipt\n"
            output.write_bytes(payload)
            with patch.object(
                self.verifier, "_load", side_effect=AssertionError("Must not read input scores")
            ) as load, self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                self.verifier.verify(
                    root / "windows.csv", root / "scores.csv", root / "train.csv", output
                )
            self.assertEqual(output.read_bytes(), payload)
            load.assert_not_called()

    def test_cli_refuses_existing_receipt_before_input_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing_receipt.json"
            payload = b"synthetic existing receipt\n"
            output.write_bytes(payload)
            with patch.object(
                self.verifier, "_load", side_effect=AssertionError("Must not read input scores")
            ) as load, patch("sys.argv", [
                str(self.script), "--output", str(output)
            ]), self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                self.verifier.main()
            self.assertEqual(output.read_bytes(), payload)
            load.assert_not_called()

    def test_fresh_receipt_uses_canonical_lf_bytes(self) -> None:
        windows, training = self._synthetic_rows()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "new_run/verification_receipt.json"
            with patch.object(self.verifier, "_load", side_effect=(
                windows, windows, training,
            )) as load:
                receipt = self.verifier.verify(
                    root / "windows.csv", root / "scores.csv", root / "train.csv", output
                )
            self.assertEqual(load.call_count, 3)
            payload = output.read_bytes()
            self.assertEqual(
                payload, (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            self.assertNotIn(b"\r\n", payload)
            self.assertEqual(receipt["window_rows"], 7200)
            self.assertEqual(receipt["train_window_rows"], 16200)
            self.assertEqual(receipt["max_abs_parity_diff"], 0.0)
            self.assertEqual(receipt["train_max_abs_parity_diff"], 0.0)
            self.assertEqual(receipt["role_counts"], {
                "model_selection_source": 3600, "threshold_calibration_source": 3600,
            })

    def test_concurrently_created_receipt_is_not_overwritten(self) -> None:
        windows, training = self._synthetic_rows()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "verification_receipt.json"
            payload = b"synthetic concurrently created receipt\n"
            sources = {
                root / "windows.csv": windows,
                root / "scores.csv": windows,
                root / "train.csv": training,
            }

            def load(path: Path) -> tuple[dict[str, str], ...]:
                if not output.exists():
                    output.write_bytes(payload)
                return sources[path]

            with patch.object(self.verifier, "_load", side_effect=load), self.assertRaises(
                FileExistsError
            ):
                self.verifier.verify(
                    root / "windows.csv", root / "scores.csv", root / "train.csv", output
                )
            self.assertEqual(output.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
