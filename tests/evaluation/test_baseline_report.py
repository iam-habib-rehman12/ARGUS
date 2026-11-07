"""Acceptance tests for frozen baseline reports and Day 37 documentation integrity."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from statistics import mean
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


class Day37EvidenceDocumentationTest(unittest.TestCase):
    def setUp(self) -> None:
        path = PROJECT_ROOT / "results/checkpoints/day37_due_demand_b5_v1/snr_degradation_metrics.csv"
        data = path.read_bytes()
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "f0fd77ff9732b6df3307a13d298afe01dfd83d80257209451d678e26c79cc5dd",
        )
        rows = list(csv.DictReader(StringIO(data.decode("utf-8"))))
        self.assertEqual(
            {row["split_role"] for row in rows},
            {"model_selection_source", "threshold_calibration_source"},
        )
        self.metrics = {
            (
                row["seed"], row["arm_id"], row["evaluation_condition"],
                row["split_role"], row["section"],
            ): row
            for row in rows
        }
        self.assertEqual(len(self.metrics), len(rows))
        self.seeds = ("22082026", "22082027", "22082028")
        self.arms = ("due-b5-unaugmented-v1", "due-b5-demand-augmented-v1")
        self.document = (
            PROJECT_ROOT / "docs/roadmap_2026_10_to_2027_03/evidence_audit.md"
        ).read_text(encoding="utf-8")

    def test_day37_noise_table_matches_frozen_three_seed_metrics(self) -> None:
        for condition in (
            "clean", "demand_snr_+12db", "demand_snr_+6db",
            "demand_snr_+0db", "demand_snr_-6db",
        ):
            with self.subTest(condition=condition):
                groups = [
                    [self.metrics[(seed, arm, condition, "model_selection_source", "overall")]
                     for seed in self.seeds]
                    for arm in self.arms
                ]
                auc = [mean(float(row["roc_auc"]) for row in group) for group in groups]
                fpr = [mean(float(row["false_positive_rate"]) for row in group) for group in groups]
                delta = mean(
                    float(treatment["roc_auc"]) - float(control["roc_auc"])
                    for control, treatment in zip(*groups, strict=True)
                )
                lines = [
                    line for line in self.document.splitlines()
                    if line.startswith(f"| `{condition}` |")
                ]
                self.assertEqual(len(lines), 1)
                cells = [cell.strip().strip("`") for cell in lines[0].split("|")[1:-1]]
                self.assertEqual(
                    cells,
                    [condition, f"{auc[0]:.4f}", f"{auc[1]:.4f}", f"{delta:+.4f}",
                     f"{fpr[0]:.4f}", f"{fpr[1]:.4f}"],
                )

    def test_day37_clean_baseline_row_keeps_selection_and_calibration_separate(self) -> None:
        lines = [
            line for line in self.document.splitlines()
            if line.startswith("| **B5 (3-seed)** |")
        ]
        self.assertEqual(len(lines), 1)
        cells = [cell.strip().replace("`", "") for cell in lines[0].split("|")[1:-1]]
        for column, metric, role in (
            (3, "roc_auc", "model_selection_source"),
            (4, "standardized_pauc_at_0_1", "model_selection_source"),
            (5, "roc_auc", "threshold_calibration_source"),
        ):
            with self.subTest(metric=metric, role=role):
                values = [
                    mean(float(self.metrics[(seed, arm, "clean", role, "overall")][metric])
                         for seed in self.seeds)
                    for arm in self.arms
                ]
                self.assertEqual(cells[column], f"{values[0]:.4f} vs {values[1]:.4f} (clean)")

    def test_day37_seed_deltas_and_interpretation_limits_are_preserved(self) -> None:
        for condition, prefix in (
            ("clean", "Per-seed clean deltas: "),
            ("demand_snr_+0db", "Per-seed 0 dB deltas: "),
        ):
            deltas = [
                float(self.metrics[(seed, self.arms[1], condition, "model_selection_source", "overall")]["roc_auc"])
                - float(self.metrics[(seed, self.arms[0], condition, "model_selection_source", "overall")]["roc_auc"])
                for seed in self.seeds
            ]
            self.assertIn(prefix + ", ".join(f"`{delta:+.4f}`" for delta in deltas), self.document)
        self.assertIn("not proof of a causal augmentation benefit", self.document)
        self.assertIn("covariance-reference asymmetry (DEF-004)", self.document)
        self.assertIn("does not resolve DEF-004", self.document)
        self.assertIn("not a model replay", self.document)
        self.assertIn("No Day 37 model was retrained", self.document)
        self.assertIn("other sections and evidence-state labels remain the historical audit", self.document)


if __name__ == "__main__":
    unittest.main()
