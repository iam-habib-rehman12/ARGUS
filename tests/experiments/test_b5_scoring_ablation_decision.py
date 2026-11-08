from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


SEEDS = ("22082026", "22082027", "22082028")
CANDIDATE = "median:none:none"


class B5ScoringAblationDecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        script = Path(__file__).resolve().parents[2] / "scripts/run_b5_scoring_ablation.py"
        spec = importlib.util.spec_from_file_location("b5_scoring_ablation_decision_test", script)
        self.ablation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ablation)
        for name in ("_load_csv", "_write", "fit_section_score_standardizer"):
            guard = patch.object(
                self.ablation, name, side_effect=AssertionError("Decision tests must not access data, write artifacts or fit models")
            )
            guard.start()
            self.addCleanup(guard.stop)

    @staticmethod
    def _evidence(
        *,
        arm: str = "synthetic-control",
        deltas: tuple[float, ...] = (0.1, 0.1, 0.1),
        candidate: str = CANDIDATE,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        aggregation, mode, fit_role = candidate.split(":")
        metrics: list[dict[str, object]] = []
        intervals: list[dict[str, object]] = []
        for seed, delta in zip(SEEDS, deltas):
            common = {
                "seed": seed,
                "arm_id": arm,
                "evaluation_condition": "clean",
                "split_role": "model_selection_source",
                "section": "overall",
                "false_positive_rate": 0.05,
            }
            metrics.extend((
                {**common, "aggregation_method": "mean", "standardization_mode": "none", "standardizer_fit_role": "none", "roc_auc": 0.8},
                {**common, "aggregation_method": aggregation, "standardization_mode": mode, "standardizer_fit_role": fit_role, "roc_auc": 0.8 + delta},
            ))
            intervals.append({
                "seed": seed,
                "arm_id": arm,
                "evaluation_condition": "clean",
                "candidate": candidate,
                "candidate_selection_roc_auc": 0.8 + delta,
                "baseline_selection_roc_auc": 0.8,
                "candidate_selection_fpr": 0.05,
                "roc_auc_ci_lower": delta - 0.02,
                "roc_auc_ci_upper": delta + 0.02,
            })
        return metrics, intervals

    def _decision(self, metrics, intervals):
        return self.ablation._decision(metrics, intervals)

    def _assert_rejected(self, metrics, intervals) -> None:
        decision = self._decision(metrics, intervals)
        self.assertEqual(decision["selected_rule"], "mean:none")
        self.assertEqual(decision["passing_candidates"], [])
        self.assertEqual(decision["passing_candidate_groups"], [])

    def test_valid_complete_same_arm_evidence_does_not_change_retained_rule(self) -> None:
        metrics, intervals = self._evidence()
        decision = self._decision(metrics, intervals)
        self.assertEqual(decision["selected_rule"], "mean:none")
        self.assertEqual(decision["baseline_rule"], "mean:none")
        self.assertEqual(decision["passing_candidates"], [CANDIDATE])
        group, = decision["passing_candidate_groups"]
        self.assertEqual(group["arm_id"], "synthetic-control")
        self.assertEqual(group["candidate"], CANDIDATE)
        self.assertEqual(group["standardizer_fit_role"], "none")
        self.assertEqual(group["seeds"], list(SEEDS))
        self.assertAlmostEqual(group["mean_delta"], 0.1)

    def test_one_seed_two_arms_cannot_count_as_two_independent_seeds(self) -> None:
        metrics, intervals = self._evidence()
        other_metrics, other_intervals = self._evidence(arm="synthetic-augmented")
        self._assert_rejected(metrics + other_metrics, intervals[:1] + other_intervals[:1])

    def test_negative_full_three_seed_mean_is_rejected(self) -> None:
        metrics, intervals = self._evidence(deltas=(0.1, 0.1, -0.8))
        self.assertAlmostEqual(sum((0.1, 0.1, -0.8)) / 3, -0.2)
        self._assert_rejected(metrics, intervals)

    def test_zero_full_three_seed_mean_is_rejected(self) -> None:
        metrics, intervals = self._evidence(deltas=(0.125, 0.125, -0.25))
        self._assert_rejected(metrics, intervals)

    def test_incomplete_bootstrap_seed_evidence_is_rejected(self) -> None:
        metrics, intervals = self._evidence()
        self._assert_rejected(metrics, intervals[:2])

    def test_duplicate_bootstrap_seed_evidence_is_rejected(self) -> None:
        metrics, intervals = self._evidence()
        for rows in (intervals + [dict(intervals[0])], intervals[:2] + [dict(intervals[0])]):
            with self.subTest(rows=len(rows)):
                self._assert_rejected(metrics, rows)

    def test_missing_candidate_or_baseline_full_grid_seed_is_rejected(self) -> None:
        metrics, intervals = self._evidence()
        for index in (4, 5):
            with self.subTest(index=index):
                self._assert_rejected(metrics[:index] + metrics[index + 1:], intervals)

    def test_duplicate_candidate_or_baseline_full_grid_seed_is_rejected(self) -> None:
        metrics, intervals = self._evidence()
        for index in (0, 1):
            with self.subTest(index=index):
                self._assert_rejected(metrics + [dict(metrics[index])], intervals)

    def test_absent_full_grid_cannot_be_replaced_by_shortlisted_rows(self) -> None:
        _, intervals = self._evidence()
        self._assert_rejected([], intervals)

    def test_unregistered_seed_identities_are_rejected(self) -> None:
        metrics, intervals = self._evidence()
        for row in metrics + intervals:
            if row["seed"] == SEEDS[-1]:
                row["seed"] = "synthetic-unregistered-seed"
        self._assert_rejected(metrics, intervals)

    def test_fit_roles_are_not_pooled(self) -> None:
        metrics, intervals = self._evidence(candidate="median:zscore:model_train_source_normal")
        other_metrics, other_intervals = self._evidence(candidate="median:zscore:threshold_calibration_source")
        self._assert_rejected(metrics + other_metrics, intervals[:1] + other_intervals[1:])

    def test_condition_identities_are_not_pooled(self) -> None:
        metrics, intervals = self._evidence()
        intervals[-1]["evaluation_condition"] = "synthetic-other-condition"
        self._assert_rejected(metrics, intervals)

    def test_candidate_identity_mismatch_is_rejected(self) -> None:
        metrics, intervals = self._evidence()
        intervals[-1]["candidate"] = "max:none:none"
        self._assert_rejected(metrics, intervals)

    def test_section_and_calibration_rows_cannot_replace_selection_overall_grid(self) -> None:
        for field, value in (("section", "02"), ("split_role", "threshold_calibration_source")):
            with self.subTest(field=field):
                metrics, intervals = self._evidence()
                metrics[-1][field] = value
                self._assert_rejected(metrics, intervals)

    def test_non_finite_full_grid_quantities_are_rejected(self) -> None:
        for index, field in ((0, "roc_auc"), (1, "roc_auc"), (1, "false_positive_rate")):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(index=index, field=field, value=value):
                    metrics, intervals = self._evidence()
                    metrics[index][field] = value
                    self._assert_rejected(metrics, intervals)

    def test_non_finite_bootstrap_quantities_are_rejected(self) -> None:
        for field in (
            "candidate_selection_roc_auc", "baseline_selection_roc_auc", "candidate_selection_fpr",
            "roc_auc_ci_lower", "roc_auc_ci_upper",
        ):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(field=field, value=value):
                    metrics, intervals = self._evidence()
                    intervals[0][field] = value
                    self._assert_rejected(metrics, intervals)

    def test_one_seed_fpr_above_limit_rejects_candidate(self) -> None:
        metrics, intervals = self._evidence()
        metrics[-1]["false_positive_rate"] = 0.100001
        intervals[-1]["candidate_selection_fpr"] = 0.100001
        self._assert_rejected(metrics, intervals)

    def test_fpr_exactly_at_limit_is_allowed(self) -> None:
        metrics, intervals = self._evidence()
        for row in metrics:
            row["false_positive_rate"] = 0.1
        for row in intervals:
            row["candidate_selection_fpr"] = 0.1
        self.assertEqual(self._decision(metrics, intervals)["passing_candidates"], [CANDIDATE])

    def test_ci_evidence_requires_two_distinct_positive_lower_bounds(self) -> None:
        metrics, intervals = self._evidence()
        intervals[1]["roc_auc_ci_lower"] = 0.0
        intervals[2]["roc_auc_ci_lower"] = -0.01
        self._assert_rejected(metrics, intervals)

    def test_two_positive_ci_lower_bounds_are_sufficient_with_complete_evidence(self) -> None:
        metrics, intervals = self._evidence()
        intervals[-1]["roc_auc_ci_lower"] = 0.0
        self.assertEqual(self._decision(metrics, intervals)["passing_candidates"], [CANDIDATE])

    def test_reversed_ci_bounds_are_rejected(self) -> None:
        metrics, intervals = self._evidence()
        intervals[0]["roc_auc_ci_lower"] = 0.2
        intervals[0]["roc_auc_ci_upper"] = 0.1
        self._assert_rejected(metrics, intervals)

    def test_bootstrap_values_must_match_full_grid_for_the_same_identity(self) -> None:
        for field in ("candidate_selection_roc_auc", "baseline_selection_roc_auc", "candidate_selection_fpr"):
            with self.subTest(field=field):
                metrics, intervals = self._evidence()
                intervals[0][field] = 0.075
                self._assert_rejected(metrics, intervals)

    def test_passing_and_failing_arms_remain_separate(self) -> None:
        metrics, intervals = self._evidence()
        other_metrics, other_intervals = self._evidence(arm="synthetic-augmented", deltas=(0.1, 0.1, -0.8))
        decision = self._decision(metrics + other_metrics, intervals + other_intervals)
        self.assertEqual(decision["passing_candidates"], [CANDIDATE])
        self.assertEqual([group["arm_id"] for group in decision["passing_candidate_groups"]], ["synthetic-control"])
        self.assertEqual(decision["selected_rule"], "mean:none")


if __name__ == "__main__":
    unittest.main()
