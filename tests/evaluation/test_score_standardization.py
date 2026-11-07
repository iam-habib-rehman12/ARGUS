"""Unit tests for production per-section anomaly score standardization."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from argus.evaluation.diagnostic_analysis import DiagnosticScoreRecord
from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.evaluation.score_standardization import (
    FIT_SCORE_ROLE,
    FORBIDDEN_FIT_ROLES,
    PERMITTED_STANDARDIZER_FIT_ROLES,
    PROTECTED_HOLD_OUT_ROLES,
    ScoreStandardizationLeakageError,
    aggregate_training_recording_scores,
    fit_section_score_standardizer,
    standardize_scores,
)


def _make_score_record(
    record_id: str,
    section: str,
    score: float,
    *,
    role: str = FIT_SCORE_ROLE,
    label: int = 0,
    condition_label: str = "normal",
) -> ScoreRecord:
    partition = "threshold_calibration" if role == "threshold_calibration_source" else "dev"
    return ScoreRecord(
        record_id=record_id,
        fixture_partition=partition,
        domain="source",
        section=section,
        condition_label=condition_label,
        label=label,
        score=score,
        data_role=role,
    )


class ScoreStandardizationTest(unittest.TestCase):
    def setUp(self) -> None:
        # Simulate Section 00 with wide scale (center ~100, std ~20)
        # and Section 01/02 with tight scales (center ~40, std ~2; center ~25, std ~1.5)
        self.train_normals: list[ScoreRecord] = []
        rng = np.random.Generator(np.random.PCG64(20261019))
        sec_params = {
            "00": (100.0, 20.0),
            "01": (40.0, 2.0),
            "02": (25.0, 1.5),
        }
        for sec, (mu, sigma) in sec_params.items():
            samples = mu + sigma * rng.standard_normal(50)
            for idx, val in enumerate(samples):
                self.train_normals.append(
                    _make_score_record(f"train:{sec}:{idx:03d}", sec, float(val))
                )

    def test_zero_leakage_rejects_non_fit_roles_and_anomalies(self) -> None:
        for bad_role in FORBIDDEN_FIT_ROLES:
            contaminated = [
                *self.train_normals,
                _make_score_record("bad:role", "00", 50.0, role=bad_role),
            ]
            with self.subTest(role=bad_role), self.assertRaises(ScoreStandardizationLeakageError):
                fit_section_score_standardizer(contaminated, method="zscore")

        # Reject anomalous label in fit data
        anomalous_fit = [
            *self.train_normals,
            _make_score_record("bad:anom", "00", 150.0, role=FIT_SCORE_ROLE, label=1, condition_label="anomaly"),
        ]
        with self.assertRaises(ScoreStandardizationLeakageError):
            fit_section_score_standardizer(anomalous_fit, method="zscore")

        # Reject protected hold-out roles during transform unless explicitly authorized
        standardizer = fit_section_score_standardizer(self.train_normals, method="zscore")
        for protected_role in PROTECTED_HOLD_OUT_ROLES:
            holdout_rec = [_make_score_record("holdout:0", "00", 95.0, role=protected_role)]
            with self.subTest(protected_role=protected_role), self.assertRaises(ScoreStandardizationLeakageError):
                standardize_scores(holdout_rec, standardizer)

    def test_monotonic_ranking_preservation_within_each_section(self) -> None:
        rng = np.random.Generator(np.random.PCG64(991122))
        eval_records: list[ScoreRecord] = []
        for sec, (mu, sigma) in (("00", (100.0, 20.0)), ("01", (40.0, 2.0)), ("02", (25.0, 1.5))):
            for i in range(30):
                s_norm = float(mu + sigma * rng.standard_normal())
                eval_records.append(
                    _make_score_record(f"sel:{sec}:norm:{i}", sec, s_norm, role="model_selection_source")
                )
                s_anom = float(mu + 1.8 * sigma + sigma * rng.standard_normal())
                eval_records.append(
                    _make_score_record(
                        f"sel:{sec}:anom:{i}",
                        sec,
                        s_anom,
                        role="model_selection_source",
                        label=1,
                        condition_label="anomaly",
                    )
                )

        for method in ("zscore", "iqr"):
            standardizer = fit_section_score_standardizer(self.train_normals, method=method)
            std_records = standardize_scores(eval_records, standardizer)
            for sec in ("00", "01", "02"):
                raw_sec = [r for r in eval_records if r.section == sec]
                std_sec = [r for r in std_records if r.section == sec]

                raw_labels = [r.label for r in raw_sec]
                raw_scores = [r.score for r in raw_sec]
                std_scores = [r.score for r in std_sec]

                # Check pairwise ordering is strictly preserved
                for i in range(len(raw_scores)):
                    for j in range(i + 1, len(raw_scores)):
                        if raw_scores[i] < raw_scores[j]:
                            self.assertLess(std_scores[i], std_scores[j])
                        elif raw_scores[i] > raw_scores[j]:
                            self.assertGreater(std_scores[i], std_scores[j])

                # Within-section ROC-AUC and pAUC must be identical to floating-point precision
                self.assertAlmostEqual(
                    roc_auc_binary(raw_labels, raw_scores),
                    roc_auc_binary(raw_labels, std_scores),
                    places=12,
                )
                self.assertAlmostEqual(
                    partial_roc_auc_binary(raw_labels, raw_scores, 0.1)["standardized_area"],
                    partial_roc_auc_binary(raw_labels, std_scores, 0.1)["standardized_area"],
                    places=12,
                )

    def test_elimination_of_inter_section_threshold_scale_skew(self) -> None:
        # Construct calibration normals across sections 00, 01, 02
        cal_records: list[ScoreRecord] = []
        sel_records: list[ScoreRecord] = []
        rng = np.random.Generator(np.random.PCG64(424242))

        sec_params = {"00": (100.0, 20.0), "01": (40.0, 2.0), "02": (25.0, 1.5)}
        for sec, (mu, sigma) in sec_params.items():
            for i in range(20):
                c_score = float(mu + sigma * rng.standard_normal())
                cal_records.append(
                    _make_score_record(f"cal:{sec}:{i}", sec, c_score, role="threshold_calibration_source")
                )
            for i in range(20):
                n_score = float(mu + sigma * rng.standard_normal())
                sel_records.append(
                    _make_score_record(f"sel:{sec}:n:{i}", sec, n_score, role="model_selection_source")
                )
                # True anomalies in Section 02 are 4 standard deviations above Section 02 mean (~31.0),
                # which is still far below Section 00 normal mean (100.0)!
                a_score = float(mu + 4.0 * sigma + 0.5 * sigma * rng.standard_normal())
                sel_records.append(
                    _make_score_record(
                        f"sel:{sec}:a:{i}",
                        sec,
                        a_score,
                        role="model_selection_source",
                        label=1,
                        condition_label="anomaly",
                    )
                )

        # Unstandardized global threshold is dominated by Section 00 (~105+), blinding Section 02 (scores ~31)
        raw_threshold = float(fit_conservative_normal_threshold(cal_records, 0.1)["threshold"])
        sec02_raw = [r for r in sel_records if r.section == "02"]
        raw_sec02_metrics = threshold_metrics_binary(
            [r.label for r in sec02_raw],
            [r.score for r in sec02_raw],
            raw_threshold,
        )
        self.assertEqual(raw_sec02_metrics["recall"], 0.0)

        # After fitting standardizer on train_normals, Section 02 recall is restored
        for method in ("zscore", "iqr"):
            standardizer = fit_section_score_standardizer(self.train_normals, method=method)
            std_cal = standardize_scores(cal_records, standardizer)
            std_sel = standardize_scores(sel_records, standardizer)

            std_threshold = float(fit_conservative_normal_threshold(std_cal, 0.1)["threshold"])
            sec02_std = [r for r in std_sel if r.section == "02"]
            std_sec02_metrics = threshold_metrics_binary(
                [r.label for r in sec02_std],
                [r.score for r in sec02_std],
                std_threshold,
            )
            self.assertGreater(std_sec02_metrics["recall"], 0.85)

            # Pooled ROC-AUC also improves substantially once inter-section offset is removed
            pooled_raw_auc = roc_auc_binary([r.label for r in sel_records], [r.score for r in sel_records])
            pooled_std_auc = roc_auc_binary([r.label for r in std_sel], [r.score for r in std_sel])
            self.assertGreater(pooled_std_auc, pooled_raw_auc + 0.25)

    def test_numerical_stability_under_near_zero_variance(self) -> None:
        constant_train = [
            _make_score_record(f"const:00:{i}", "00", 42.0) for i in range(10)
        ] + [
            _make_score_record(f"const:01:{i}", "01", 10.0 + 1e-13 * i) for i in range(10)
        ]
        for method in ("zscore", "iqr"):
            standardizer = fit_section_score_standardizer(constant_train, method=method, epsilon=1e-8)
            self.assertTrue(standardizer.moments_by_section["00"].near_zero_scale)
            self.assertTrue(standardizer.moments_by_section["01"].near_zero_scale)

            # Score equal to center maps to 0.0 without NaN/Inf
            val0 = standardizer.transform_value("00", 42.0)
            self.assertEqual(val0, 0.0)
            self.assertTrue(math.isfinite(val0))

            # Score above center maps to finite positive value
            val_pos = standardizer.transform_value("00", 42.001)
            self.assertGreater(val_pos, 0.0)
            self.assertTrue(math.isfinite(val_pos))

    def test_supports_diagnostic_records_and_dict_rows(self) -> None:
        standardizer = fit_section_score_standardizer(self.train_normals, method="zscore")
        diag = [
            DiagnosticScoreRecord(
                record_id="d1",
                section="02",
                condition_label="normal",
                label=0,
                split_role="model_selection_source",
                score=25.0,
            )
        ]
        std_diag = standardize_scores(diag, standardizer)
        self.assertIsInstance(std_diag[0], DiagnosticScoreRecord)
        self.assertTrue(math.isfinite(std_diag[0].score))

        mapping_rows = [
            {
                "record_id": "m1",
                "section": "02",
                "condition_label": "normal",
                "label": 0,
                "split_role": "model_selection_source",
                "score": 25.0,
            }
        ]
        std_rows = standardize_scores(mapping_rows, standardizer)
        self.assertEqual(std_rows[0]["raw_score"], 25.0)
        self.assertAlmostEqual(std_rows[0]["score"], std_diag[0].score, places=12)

    def test_aggregate_training_recording_scores_and_leakage_guard(self) -> None:
        rows = [
            {
                "parent_file_id": f"rec:{sec}:{r}",
                "section": sec,
                "domain": "source",
                "condition_label": "normal",
                "label": 0,
                "inherited_split_role": FIT_SCORE_ROLE,
                "window_index": w,
            }
            for sec in ("00", "01", "02")
            for r in range(3)
            for w in range(5)
        ]
        indices = list(range(len(rows)))
        window_scores = [float(i + 1) for i in range(len(rows))]
        agg = aggregate_training_recording_scores(rows, indices, window_scores, expected_windows=5)
        self.assertEqual(len(agg), 9)
        self.assertTrue(all(r.data_role == FIT_SCORE_ROLE for r in agg))

        # Contaminating one row with selection role must raise ScoreStandardizationLeakageError
        bad_rows = [dict(row) for row in rows]
        bad_rows[0]["inherited_split_role"] = "model_selection_source"
        with self.assertRaises(ScoreStandardizationLeakageError):
            aggregate_training_recording_scores(bad_rows, indices, window_scores, expected_windows=5)

    def test_adr009_calibration_fit_role_rejected_even_when_explicit(self) -> None:
        cal_normals = [
            _make_score_record(
                f"cal:{sec}:{i}",
                sec,
                float(50.0 + i),
                role="threshold_calibration_source",
                label=0,
                condition_label="normal",
            )
            for sec in ("00", "01", "02")
            for i in range(10)
        ]
        for method in ("zscore", "iqr"):
            with self.subTest(method=method), self.assertRaises(ScoreStandardizationLeakageError):
                fit_section_score_standardizer(cal_normals, method=method)
            for illegal_role in FORBIDDEN_FIT_ROLES:
                with self.subTest(method=method, fit_role=illegal_role), self.assertRaises(
                    ScoreStandardizationLeakageError
                ):
                    fit_section_score_standardizer(
                        cal_normals, method=method, fit_role=illegal_role
                    )

    def test_adr009_fit_role_permission_sets_are_disjoint(self) -> None:
        self.assertEqual(PERMITTED_STANDARDIZER_FIT_ROLES, ("model_train_source_normal",))
        self.assertIn("threshold_calibration_source", FORBIDDEN_FIT_ROLES)
        self.assertTrue(set(PERMITTED_STANDARDIZER_FIT_ROLES).isdisjoint(FORBIDDEN_FIT_ROLES))

    def test_adr009_records_authorised_approval_and_scoring_freeze(self) -> None:
        adr = (
            Path(__file__).resolve().parents[2]
            / "docs/decisions/ADR-009-score-standardisation-fit-role.md"
        ).read_text(encoding="utf-8")
        self.assertIn("**Status:** Approved", adr)
        self.assertIn("**Approved decision: Option A.**", adr)
        self.assertIn("2026-11-06 | Academic Supervisor & Team Leads | Approved", adr)
        self.assertIn("**`mean + none`**", adr)
        self.assertIn("**Option B is not permitted for new execution**", adr)


if __name__ == "__main__":
    unittest.main()
