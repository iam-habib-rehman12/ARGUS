"""Day 31 checks for synthetic-only SNR-to-B5 integration."""

from __future__ import annotations

import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from argus.audio.augmented_b5_smoke import run_augmented_b5_smoke


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/day31_synthetic_augmented_b5_smoke_v1.toml"


class AugmentedB5SmokeTest(unittest.TestCase):
    def test_issue_record_does_not_claim_committed_acceptance(self) -> None:
        tracker = json.loads((ROOT / "project/issues.json").read_text(encoding="utf-8"))
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        issue = issues["ARGUS-037"]
        self.assertEqual(issue["status"], "in_progress_precommit_integration_replay_pending")
        self.assertIn("An unchanged replay from the committed builder reproduces report and provenance identities", issue["acceptance"])

    def test_scope_mutation_that_enables_benchmark_metrics_fails_closed(self) -> None:
        original = CONFIG.read_text(encoding="utf-8")
        mutated = original.replace("calculate_roc_auc = false", "calculate_roc_auc = true")
        self.assertNotEqual(original, mutated)
        with tempfile.TemporaryDirectory(dir=CONFIG.parent) as temporary:
            candidate = Path(temporary) / "mutated.toml"
            candidate.write_text(mutated, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prohibited data-access or claim permission"):
                run_augmented_b5_smoke(candidate, ROOT)

    def test_end_to_end_synthetic_pair_uses_frozen_b5_and_keeps_roles_clean(self) -> None:
        report, provenance_bytes, report_bytes = run_augmented_b5_smoke(CONFIG, ROOT)
        self.assertEqual(report["evidence_type"], "synthetic_pipeline_integration_only")
        self.assertEqual(report["paired_training"]["parent_count"], 72)
        self.assertTrue(report["paired_training"]["same_parent_sequence"])
        self.assertFalse(report["paired_training"]["model_architecture_changed"])
        self.assertFalse(report["paired_training"]["feature_configuration_changed"])
        self.assertFalse(report["paired_training"]["training_seed_changed"])
        self.assertEqual(len(report["paired_training"]["conditions"]), 2)
        for condition in report["paired_training"]["conditions"]:
            self.assertEqual(condition["parameter_count"], 45_131)
            self.assertEqual(condition["epochs_completed"], 12)
            self.assertTrue(condition["all_gradients_finite"])
            self.assertTrue(condition["finite_training_loss"])
            self.assertTrue(condition["clean_validation"]["all_scores_finite"])
            self.assertTrue(all(item["all_scores_finite"] for item in condition["derived_noisy_development"]))

        guard = report["scope_guard"]
        self.assertTrue(guard["synthetic_waveforms_only"])
        self.assertTrue(guard["validation_clean_and_deterministic"])
        self.assertFalse(guard["dataset_audio_loaded"])
        self.assertFalse(guard["demand_read"])
        self.assertFalse(guard["primary_final_test_accessed"])
        self.assertFalse(guard["dataset_roc_auc_or_pauc_calculated"])
        self.assertFalse(guard["augmentation_superiority_claim_made"])
        self.assertFalse(guard["real_data_experiment_authorized"])

        rows = list(csv.DictReader(StringIO(provenance_bytes.decode("utf-8"))))
        self.assertEqual(len(rows), report["augmentation_provenance"]["row_count"])
        self.assertEqual(report["augmentation_provenance"]["validation"]["parent_role_crossings"], 0)
        self.assertFalse(any(row["split_role"] in {"final_source_test", "final_target_test"} for row in rows))
        self.assertTrue((ROOT / "results/checkpoints/day31_synthetic_augmented_b5_v1/report.json").is_file())
        on_disk = json.loads((ROOT / "results/checkpoints/day31_synthetic_augmented_b5_v1/report.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, report)
        self.assertTrue(report_bytes.endswith(b"\n"))


if __name__ == "__main__":
    unittest.main()
