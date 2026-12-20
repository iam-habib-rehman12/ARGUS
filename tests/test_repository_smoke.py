"""Cross-day governance and evidence-contract smoke tests."""

from __future__ import annotations

import hashlib
import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import argus  # noqa: E402  (src path is established above)
from argus.data.leakage import (  # noqa: E402
    build_leakage_report,
    load_leakage_spec,
    serialize_report,
)
from argus.data.manifest import sha256_text_lf  # noqa: E402


CHARTER_SHA256 = "dc9dd2af39497f4e5351d68f696afbaee8a1c75915b2b63fc0f356caceee437f"
DAY7_REPORT_SHA256 = "a96547812ccf4d35dbabed3a05643bc6352234f32c54d8f78c7db48a6677d0e5"
DAY7_PRODUCING_COMMIT = "9bf8ba592282da682cee970e99aff6ea0a7bc527"
DAY7_V2_REPORT_SHA256 = "903d1da1634bc6da8a689fe26984c928af7f83910d1766d0d7365c320eae7907"
DAY8_WINDOW_SHA256 = "d0c2f8eba52d6d5b3affc2734f1558f81ccb09f5d3dfe2781a76b7639a69c716"
DAY8_METADATA_SHA256 = "a16bcf5bed617c2b38f6cd96bad0b171c752fdcd2338a57c03a46d15cea00072"
DAY8_PRODUCING_COMMIT = "9d06514965c4734dc1d3ccc189703f94ba33fea0"
DAY8_CURRENT_WAVEFORM_MODULE_SHA256 = "f4060683965e2250ce1c0dc83d027b7ce89a49c3218f7055bf266d34658308e1"
DAY9_FEATURE_SHA256 = "2f97fba99681a53ed6429e772b7d65219300ee338bd9a373ca2dabfd2762b163"
DAY9_METADATA_SHA256 = "654f2e9a75843cef62558ebc38bf0255a54775eb95c637ef01c74cd874f0386a"
DAY10_METADATA_SHA256 = "1d2996c6fe725bf6f887519ae9cb0f19ebbeb17d30db8eed19379af133088599"
DAY11_REPORT_SHA256 = "70575d5cb2269f6469a6d1c62f90f036a5dc2567ab7b9d2ffe2c44c3f04eef7c"
DAY12_REPORT_SHA256 = "e2044cc300e756567b1a1cee6e18a803dac2c38580ea7ebb7421e2bfa1f23f71"
DAY12_SCORE_SHA256 = "4ebb1675db626ea872d3bd410286bfbcd50d98780b6066a90885b94b97a340e0"
DAY12_CURRENT_OCSVM_MODULE_SHA256 = "5b5417f6034a68d4cde9878c28370e90548d3c9b598a66ef9f0f51bf81a6853e"
DAY13_REPORT_SHA256 = "2c31976c28387fe8344f20c78f85db21c0c5d50ff1160161b3ecc31573d318f8"
DAY14_REPORT_SHA256 = "c25fb5c54a702ea67d66d00e2250c8c331fd6879a9facca8e2e7785c7ddad484"
DAY15_REPORT_SHA256 = "6cdac94b5f0534decd7ab67b9cc0ed669e8f8f8f22b6aba223123260df11ec50"
DAY16_REPORT_SHA256 = "2259e560bd8f75c6ec2b1dba4cd1f9b6f1f0ebca4589ac32c9f477165da8a115"
DAY17_REPORT_SHA256 = "f0a4bbb22b607fe00fa15e71a87b5f7f82518f1d7a294850f052347ebce983eb"
DAY18_REPORT_SHA256 = "c4cfc721d26c97d89a31a3ca8f9facafa7228be1191769844d4205de1d636447"
DAY19_SCORE_SHA256 = "8fd4033b2992ac63a1f9a1da116de475c290722524ddb5ecc9111d33c44519c8"
DAY19_METRIC_SHA256 = "3f2ea3410225ec6ac3ec0f32ae3dacc4bdc86cb3b8ca4691e8431ebf6bd51f64"
DAY19_COMPARISON_SHA256 = "533e582e73da9982c951116d59bb06ac5dff406b93e60e5d8956285af2178e8d"
DAY19_REPORT_SHA256 = "e66aec3726ff911670e88669a8f6c1740310f07991d8b68eba373bca05bc3eec"
DAY20_FAILURE_SHA256 = "c48f58140e56d146c7ddb1a56209c3bfb138b8dcffe36192ff6d3108bf35bd1b"
DAY20_DISTRIBUTION_SHA256 = "6fef9380c18332bf0fc7f40e32b1bd545c2a9383eaa7cde6dfa1ad5e39dc5a14"
DAY20_RESIDUAL_SHA256 = "3d8ebad4912b0b5323dee4d1de2534ccc0ddd60c58a219ed4bcbfd2d02c659e1"
DAY20_INTERVAL_SHA256 = "559e572763769fa4ced196e415e57d71c5e4423199921adf9004a21a45032ed0"
DAY20_DIFFERENCE_SHA256 = "74b14e72fa8be7c9c100efb5d49ecf8dcdb627513b3f54beb452164c9e0c7557"
DAY20_SVG_SHA256 = "d3967fcc024c89e7e6bb17dd9be070875074f4d97959e11a4018e67d6771b683"
DAY20_REPORT_SHA256 = "6a2152e2ee62506d40eec0a930705957644325bdf6220c48094e9c78cee00daf"
DAY21_REPORT_SHA256 = "acd9ac50e54a93db54f250200094ca209067b0fc4f95d5c7830d4502740d6069"
DAY22_REPORT_SHA256 = "11337d742ce0567dd3976d62c0477084e9206c4ce79077127a287e340a45a40d"
DAY23_SCORE_SHA256 = "1c2ba5faf8b35b80b17f0a6dd5f64cb9b6716b7449e01573c804d366b069ebd9"
DAY23_METRIC_SHA256 = "be1216400742ef423cee6a77a3da953c9c651b7b002402ac186ae7c5a9b50ddb"
DAY23_COMPARISON_SHA256 = "89ae9db469e0a04e0049919deba90386c0830c1cd1ca04dc11345043a5e41d66"
DAY23_REPORT_SHA256 = "18d9690a36dd382a29be8a8e03cd5633737ee060da770c4d30a5fd73753a1a0c"
DAY24_POINT_SHA256 = "2032dbac6bd69fb78a4015ee2997ff5697a86393a99fbccf776ce3f2cd6bc126"
DAY24_INTERVAL_SHA256 = "e405d41d0980cdc3d77a84638816ccb3668ec07b6948c874fccfb239024d565c"
DAY24_DIFFERENCE_SHA256 = "f280d736571b7489af68be5223d4c0b98aad8e570b2c10db9f7bc071d6d9dc43"
DAY24_SECTION_SHA256 = "6542c7200e4b50bda8e3214eeaf8033d60229bd8ea8a277cd3bf353a36982f8a"
DAY24_FAILURE_SHA256 = "2f570456839b1d8508ad515f13ade35d270045506114a71340a7b68fc6af55b2"
DAY24_DISTRIBUTION_SHA256 = "f144762575a70126c4094f59da1e3cfafd1efd55189cf20b3470cb8ccc83baa8"
DAY24_REPORT_SHA256 = "9f6a1ca2dc3047b44cf645bcd9cc11f4cbdef10c36d12cb5a38a9710f8e0b3f7"
DAY25_MEASUREMENT_SHA256 = "d883fa9793be71b729d0300ad39347a4da13724f6f83059afedf8ed9317320f6"
DAY25_REPORT_SHA256 = "c9aff8c6e0904ef088cd0226b412542e57db5bfdda2a9c1c3f26bab2e7466564"
DAY26_REPORT_SHA256 = "42b99cc1529cbcf5b3b96b13a1cd4039b76dbb8379168ffd3592261ed3f3f3e8"
DAY27_REPORT_SHA256 = "3265757c0d1c88cadaf737d1ec9d529a4516103cd762b5b241ce12f0e5514d75"


class RepositorySmokeTest(unittest.TestCase):
    """Verify that completed daily gates retain their evidence contracts."""

    @staticmethod
    def _git_blob_sha256_lf(commit: str, relative_path: str) -> str:
        raw = subprocess.run(
            ["git", "show", f"{commit}:{relative_path}"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
        ).stdout
        lf, cr = bytes([10]), bytes([13])
        normalized = raw.replace(cr + lf, lf).replace(cr, lf)
        return hashlib.sha256(normalized).hexdigest()

    def test_package_imports(self) -> None:
        self.assertEqual(argus.__version__, "0.1.0")

    def test_required_day_one_files_exist(self) -> None:
        required_paths = (
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "requirements-day22-cnn-lock.txt",
            "docs/charter/Argus_Project_Charter_v1.0.pdf",
            "docs/project_charter.md",
            "docs/decision_log.md",
            "docs/definition_of_done.md",
            "docs/day1_manual_actions.md",
            "docs/submissions/proposal_proforma_submission_2026-08-20.md",
            "docs/issue_tracker.md",
            "docs/manifest_protocol.md",
            "docs/audio_audit_protocol.md",
            "docs/day5_review.md",
            "docs/split_protocol.md",
            "docs/day6_review.md",
            "docs/leakage_policy.md",
            "docs/day7_review.md",
            "docs/waveform_protocol.md",
            "docs/day8_review.md",
            "docs/feature_protocol.md",
            "docs/day9_review.md",
            "docs/visual_sanity_protocol.md",
            "docs/day10_review.md",
            "docs/day11_review.md",
            "docs/ocsvm_baseline_protocol.md",
            "docs/day12_review.md",
            "docs/day13_review.md",
            "docs/day14_review.md",
            "docs/statistical_sanity_protocol.md",
            "docs/day15_review.md",
            "docs/mahalanobis_baseline_protocol.md",
            "docs/day16_review.md",
            "docs/baseline_uncertainty_protocol.md",
            "docs/day17_review.md",
            "docs/autoencoder_development_protocol.md",
            "docs/day19_review.md",
            "docs/autoencoder_failure_analysis_protocol.md",
            "docs/day20_review.md",
            "docs/logmel_cache_protocol.md",
            "docs/day21_review.md",
            "docs/compact_cnn_protocol.md",
            "docs/day22_review.md",
            "docs/noise_augmentation_protocol.md",
            "docs/noise_source_registry.md",
            "docs/day25_review.md",
            "docs/noise_source_governance_protocol.md",
            "docs/day26_review.md",
            "docs/noise_acquisition_protocol.md",
            "docs/day27_review.md",
            "docs/autoencoder_protocol.md",
            "docs/day18_review.md",
            "docs/reproducibility_protocol.md",
            "docs/decisions/ADR-004-solo-execution.md",
            "docs/decisions/ADR-007-psd-v2-team-and-title-alignment.md",
            "docs/decisions/ADR-008-mimii-due-primary.md",
            "docs/due_demand_experiment_plan.md",
            "src/argus/audio/due_demand_augmentation.py",
            "tests/audio/test_due_demand_augmentation.py",
            "data/manifests/mimii_due_pump_recordings_v1.csv",
            "data/manifests/mimii_due_pump_recordings_v1.meta.json",
            "configs/splits/mimii_due_pump_primary_v1.toml",
            "configs/data/demand_archive_roles_v1.toml",
            "configs/experiments/due_demand_b5_augmentation_v1.toml",
            "data/splits/mimii_due_pump_primary_v1.csv",
            "data/splits/mimii_due_pump_primary_v1.meta.json",
            "configs/leakage/mimii_due_pump_primary_v1.toml",
            "data/splits/mimii_due_pump_primary_v1.leakage.json",
            "configs/preprocessing/mimii_due_pump_waveform_v1.toml",
            "data/manifests/mimii_due_pump_waveform_smoke_v1.csv",
            "data/manifests/mimii_due_pump_waveform_smoke_v1.meta.json",
            "configs/preprocessing/mimii_due_pump_features_v1.toml",
            "data/manifests/mimii_due_pump_feature_smoke_v1.csv",
            "data/manifests/mimii_due_pump_feature_smoke_v1.meta.json",
            "configs/preprocessing/mimii_due_pump_visual_v1.toml",
            "data/manifests/mimii_due_pump_visual_smoke_v1.meta.json",
            "configs/evaluation/synthetic_metrics_v1.toml",
            "tests/fixtures/evaluation/day11_scores_v1.csv",
            "data/manifests/day11_synthetic_evaluation_v1.json",
            "configs/models/handcrafted_ocsvm_v1.toml",
            "configs/experiments/day12_ocsvm_development_v1.toml",
            "configs/evaluation/day13_ocsvm_baseline_report_v1.toml",
            "configs/reproducibility/day14_checkpoint_v1.toml",
            "configs/models/statistical_sanity_v1.toml",
            "configs/experiments/day15_statistical_sanity_v1.toml",
            "configs/models/shrinkage_mahalanobis_v1.toml",
            "configs/experiments/day16_mahalanobis_development_v1.toml",
            "configs/evaluation/day17_baseline_uncertainty_v1.toml",
            "configs/models/dense_autoencoder_v1.toml",
            "configs/experiments/day18_autoencoder_smoke_v1.toml",
            "configs/evaluation/day20_b3_failure_analysis_v1.toml",
            "configs/preprocessing/day21_logmel_cache_v1.toml",
            "configs/models/compact_cnn_v1.toml",
            "configs/experiments/day22_compact_cnn_smoke_v1.toml",
            "configs/augmentation/day25_additive_noise_smoke_v1.toml",
            "configs/data/demand_noise_source_v1.toml",
            "configs/data/demand_noise_acquisition_v1.toml",
            "results/baselines/day12_ocsvm_development_v1/development_scores.csv",
            "results/baselines/day12_ocsvm_development_v1/report.json",
            "results/baselines/day13_ocsvm_evaluation_v1/report.json",
            "results/baselines/day13_ocsvm_evaluation_v1/section_metrics.csv",
            "results/baselines/day13_ocsvm_evaluation_v1/score_distributions.csv",
            "results/baselines/day13_ocsvm_evaluation_v1/representative_errors.csv",
            "results/baselines/day13_ocsvm_evaluation_v1/score_distributions.svg",
            "results/checkpoints/day14_reproducibility_v1/clean_replay_receipt.json",
            "results/checkpoints/day14_reproducibility_v1/artifact_inventory.csv",
            "results/checkpoints/day14_reproducibility_v1/environment.json",
            "results/checkpoints/day14_reproducibility_v1/report.json",
            "results/baselines/day15_statistical_sanity_v1/development_scores.csv",
            "results/baselines/day15_statistical_sanity_v1/section_metrics.csv",
            "results/baselines/day15_statistical_sanity_v1/ocsvm_comparison.csv",
            "results/baselines/day15_statistical_sanity_v1/report.json",
            "results/baselines/day16_mahalanobis_development_v1/development_scores.csv",
            "results/baselines/day16_mahalanobis_development_v1/section_metrics.csv",
            "results/baselines/day16_mahalanobis_development_v1/frozen_baseline_comparison.csv",
            "results/baselines/day16_mahalanobis_development_v1/report.json",
            "results/baselines/day17_baseline_uncertainty_v1/point_estimates.csv",
            "results/baselines/day17_baseline_uncertainty_v1/method_intervals.csv",
            "results/baselines/day17_baseline_uncertainty_v1/paired_differences.csv",
            "results/baselines/day17_baseline_uncertainty_v1/report.json",
            "results/checkpoints/day18_autoencoder_smoke_v1/report.json",
            "results/diagnostics/day20_b3_failure_analysis_v1/failure_records.csv",
            "results/diagnostics/day20_b3_failure_analysis_v1/score_distributions.csv",
            "results/diagnostics/day20_b3_failure_analysis_v1/feature_residuals.csv",
            "results/diagnostics/day20_b3_failure_analysis_v1/method_intervals.csv",
            "results/diagnostics/day20_b3_failure_analysis_v1/paired_differences.csv",
            "results/diagnostics/day20_b3_failure_analysis_v1/score_distributions.svg",
            "results/diagnostics/day20_b3_failure_analysis_v1/report.json",
            "results/checkpoints/day21_logmel_cache_v1/report.json",
            "results/checkpoints/day22_compact_cnn_smoke_v1/report.json",
            "results/checkpoints/day25_noise_augmentation_smoke_v1/mix_measurements.csv",
            "results/checkpoints/day25_noise_augmentation_smoke_v1/report.json",
            "data/manifests/demand_noise_source_verification_v1.json",
            "data/manifests/demand_noise_acquisition_v1.json",
            "scripts/extract_features.py",
            "scripts/generate_visual_sanity.py",
            "scripts/evaluate_synthetic.py",
            "scripts/run_ocsvm_baseline.py",
            "scripts/report_ocsvm_baseline.py",
            "scripts/run_reproducibility_checkpoint.py",
            "scripts/run_statistical_sanity.py",
            "scripts/run_mahalanobis_baseline.py",
            "scripts/compare_baseline_uncertainty.py",
            "scripts/validate_autoencoder.py",
            "scripts/analyze_autoencoder_failures.py",
            "scripts/build_logmel_cache.py",
            "scripts/validate_noise_augmentation.py",
            "scripts/verify_noise_source.py",
            "scripts/acquire_noise_archives.py",
            "src/argus/data/noise_source.py",
            "src/argus/data/noise_acquisition.py",
            "tests/data/test_noise_source.py",
            "tests/data/test_noise_acquisition.py",
            "src/argus/features/logmel.py",
            "src/argus/audio/visualization.py",
            "src/argus/evaluation/metrics.py",
            "src/argus/evaluation/baseline_report.py",
            "src/argus/evaluation/baseline_uncertainty.py",
            "src/argus/governance/reproducibility.py",
            "src/argus/models/ocsvm.py",
            "src/argus/models/statistical_sanity.py",
            "src/argus/models/mahalanobis.py",
            "src/argus/models/autoencoder.py",
            "src/argus/evaluation/autoencoder_failure.py",
            "src/argus/features/logmel_cache.py",
            "src/argus/audio/noise_augmentation.py",
            "tests/features/test_logmel.py",
            "tests/audio/test_visualization.py",
            "tests/evaluation/test_metrics.py",
            "tests/evaluation/test_baseline_report.py",
            "tests/evaluation/test_baseline_uncertainty.py",
            "tests/governance/test_reproducibility.py",
            "tests/models/test_ocsvm.py",
            "tests/models/test_statistical_sanity.py",
            "tests/models/test_mahalanobis.py",
            "tests/models/test_autoencoder.py",
            "tests/evaluation/test_autoencoder_failure.py",
            "tests/features/test_logmel_cache.py",
            "tests/audio/test_noise_augmentation.py",
            "project/issues.json",
        )
        missing = [
            path for path in required_paths if not (PROJECT_ROOT / path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing Day 1 files: {missing}")

    def test_committed_charter_matches_frozen_hash(self) -> None:
        charter = (
            PROJECT_ROOT / "docs/charter/Argus_Project_Charter_v1.0.pdf"
        ).read_bytes()
        self.assertEqual(hashlib.sha256(charter).hexdigest(), CHARTER_SHA256)

    def test_issue_tracker_has_scope_labels_official_title_and_team_model(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            set(tracker["labels"]), {"essential", "research", "product", "stretch"}
        )
        self.assertEqual(tracker["owner"], "Habib")
        self.assertEqual(tracker["technical_lead"], "Habib")
        self.assertEqual(
            tracker["official_title"],
            "Argus: Noise-Robust and Domain-Generalised Acoustic Anomaly "
            "Detection for Low-Cost Edge Machine Monitoring",
        )
        self.assertEqual(
            tracker["execution_model"],
            "registered_three_student_team_habib_primary_implementer",
        )

    def test_day_one_issue_remains_complete(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-001"]["status"], "done")

    def test_days_two_through_twenty_one_are_complete(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        issues = {issue["id"]: issue for issue in tracker["issues"]}
        self.assertEqual(issues["ARGUS-006"]["status"], "done")
        self.assertEqual(issues["ARGUS-007"]["status"], "done")
        self.assertEqual(issues["ARGUS-008"]["status"], "done")
        self.assertEqual(issues["ARGUS-009"]["status"], "done")
        self.assertEqual(issues["ARGUS-012"]["status"], "done")
        self.assertEqual(issues["ARGUS-013"]["status"], "done")
        self.assertEqual(issues["ARGUS-014"]["status"], "done")
        self.assertEqual(issues["ARGUS-015"]["status"], "done")
        self.assertEqual(issues["ARGUS-016"]["status"], "done")
        self.assertEqual(issues["ARGUS-017"]["status"], "done")
        self.assertEqual(issues["ARGUS-018"]["status"], "done")
        self.assertEqual(issues["ARGUS-019"]["status"], "done")
        self.assertEqual(issues["ARGUS-020"]["status"], "done")
        self.assertEqual(issues["ARGUS-021"]["status"], "done")
        self.assertEqual(issues["ARGUS-022"]["status"], "done")
        self.assertEqual(issues["ARGUS-023"]["status"], "done")
        self.assertEqual(issues["ARGUS-024"]["status"], "done")
        self.assertEqual(issues["ARGUS-025"]["status"], "done")
        self.assertEqual(issues["ARGUS-026"]["status"], "done")
        self.assertEqual(issues["ARGUS-027"]["status"], "done")

    def test_every_completed_issue_evidence_path_exists(self) -> None:
        tracker = json.loads(
            (PROJECT_ROOT / "project/issues.json").read_text(encoding="utf-8")
        )
        missing = [
            path
            for issue in tracker["issues"]
            if issue["status"] == "done"
            for path in issue["evidence"]
            if not (PROJECT_ROOT / path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing completed-issue evidence: {missing}")

    def test_day_three_receipt_is_portable_and_scope_limited(self) -> None:
        receipt_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_acquisition.json"
        )
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(receipt["schema_version"], 1)
        self.assertEqual(receipt["evidence_type"], "dataset_acquisition_receipt")
        self.assertEqual(receipt["config_id"], "mimii-due-pump-development-v1")
        self.assertEqual(receipt["archive"]["size_bytes"], 1_077_021_452)
        self.assertEqual(
            receipt["archive"]["md5"],
            "8c7090f0974336404070315a1e1445f4",
        )
        self.assertEqual(
            receipt["archive"]["sha256"],
            "2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177",
        )
        self.assertEqual(receipt["extraction"]["archive_member_count"], 4_213)
        self.assertEqual(receipt["extraction"]["archive_file_count"], 4_209)
        self.assertEqual(receipt["extraction"]["extracted_file_count"], 4_209)
        self.assertEqual(
            receipt["extraction"]["extracted_total_bytes"], 1_347_065_196
        )
        self.assertEqual(receipt["extraction"]["suffix_counts"], {".wav": 4_209})
        self.assertEqual(
            receipt["scope_guard"],
            {
                "audio_metadata_audited": False,
                "model_trained": False,
                "recording_manifest_created": False,
                "split_created": False,
            },
        )

        serialized = receipt_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\\\Users\\\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_four_b5_uncertainty_is_paired_and_scope_limited(self) -> None:
        output = PROJECT_ROOT / "results/diagnostics/day24_b5_uncertainty_failure_v1"
        paths = {
            "point": output / "point_estimates.csv",
            "interval": output / "method_intervals.csv",
            "difference": output / "paired_differences.csv",
            "section": output / "section_differences.csv",
            "failure": output / "failure_records.csv",
            "distribution": output / "score_distributions.csv",
        }
        expected_hashes = {
            "point": DAY24_POINT_SHA256,
            "interval": DAY24_INTERVAL_SHA256,
            "difference": DAY24_DIFFERENCE_SHA256,
            "section": DAY24_SECTION_SHA256,
            "failure": DAY24_FAILURE_SHA256,
            "distribution": DAY24_DISTRIBUTION_SHA256,
        }
        for name, path in paths.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_hashes[name])
        report_path = output / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY24_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "development_b5_paired_uncertainty_and_failure_audit",
        )
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(report["builder"]["git_commit_contains_all_day24_builders"])
        self.assertTrue(report["builder"]["day24_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "29a760655e78ed80fba46d24007a4ad9955ca4c0",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"])
        validation = report["input_validation"]
        self.assertEqual(validation["recordings_per_method"], 240)
        self.assertEqual(validation["recordings_per_role_section_label"], 20)
        self.assertTrue(validation["identical_recording_alignment"])
        self.assertTrue(validation["published_metrics_reconciled"])
        self.assertTrue(validation["accepted_day23_threshold_reconciled"])
        design = report["resampling_design"]
        self.assertEqual(design["unit"], "recording")
        self.assertEqual(design["bootstrap_resamples"], 5000)
        self.assertEqual(design["random_seed"], 24082026)
        self.assertTrue(design["paired_across_methods"])
        summary = report["comparison_summary"]
        self.assertEqual(summary["stable_primary_advantage_against"], [])
        self.assertEqual(summary["classification_counts"], {"inconclusive": 18})
        self.assertEqual(
            summary["section_classification_counts"],
            {"higher": 1, "inconclusive": 16, "lower": 1},
        )
        self.assertEqual(len(report["primary_paired_differences"]), 6)
        self.assertEqual(
            {row["evidence_classification"] for row in report["primary_paired_differences"]},
            {"inconclusive"},
        )
        failure = report["failure_audit"]
        self.assertEqual(failure["threshold"], 120.02521644045348)
        self.assertEqual(failure["failure_count"], 107)
        self.assertEqual(
            failure["outcome_counts"],
            {
                "false_negative": 97,
                "false_positive": 10,
                "true_negative": 110,
                "true_positive": 23,
            },
        )
        expected_rows = {
            "point": 8,
            "interval": 24,
            "difference": 18,
            "section": 18,
            "failure": 107,
            "distribution": 16,
        }
        loaded = {}
        for name, path in paths.items():
            with path.open("r", encoding="utf-8", newline="") as stream:
                loaded[name] = tuple(csv.DictReader(stream))
            self.assertEqual(len(loaded[name]), expected_rows[name])
        nonzero_sections = [
            row
            for row in loaded["section"]
            if row["evidence_classification"] != "inconclusive"
        ]
        self.assertEqual(
            [(row["section"], row["evidence_classification"]) for row in nonzero_sections],
            [("00", "higher"), ("01", "lower")],
        )
        self.assertEqual({row["window_count"] for row in loaded["failure"]}, {"5"})
        self.assertEqual({row["domain"] for row in loaded["failure"]}, {"source"})
        scope = report["scope_guard"]
        for prohibited in (
            "model_trained",
            "model_retrained",
            "hyperparameters_fitted",
            "threshold_fitted",
            "model_selected",
            "score_selected",
            "raw_audio_accessed",
            "feature_cache_accessed",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "independent_test_claimed",
            "publication_quality_superiority_claimed",
            "fault_type_inferred",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_five_noise_augmentation_is_synthetic_and_scope_limited(self) -> None:
        output = PROJECT_ROOT / "results/checkpoints/day25_noise_augmentation_smoke_v1"
        measurement_path = output / "mix_measurements.csv"
        report_path = output / "report.json"
        self.assertEqual(
            hashlib.sha256(measurement_path.read_bytes()).hexdigest(),
            DAY25_MEASUREMENT_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY25_REPORT_SHA256,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["evidence_type"],
            "synthetic_augmentation_software_verification_only",
        )
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(
            report["builder"]["git_commit_contains_all_day25_builders"]
        )
        self.assertTrue(report["builder"]["day25_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "96dcf13cd73a8c1b9ac01e157a89e3f2df5c93d3",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        self.assertEqual(
            report["mixing_contract"]["candidate_snr_db"],
            [-6.0, 0.0, 6.0, 12.0],
        )
        self.assertEqual(
            report["mixing_contract"]["candidate_status"],
            "software_gate_values_not_final_h1_policy",
        )
        self.assertEqual(
            report["mixing_contract"]["future_training_input_role"],
            "model_train_source_normal",
        )
        self.assertEqual(
            report["mixing_contract"]["future_permitted_noise_source_roles"],
            ["augmentation_noise_train_only"],
        )
        measurements = report["measurements"]
        self.assertEqual(measurements["sha256"], DAY25_MEASUREMENT_SHA256)
        self.assertEqual(measurements["row_count"], 4)
        self.assertLessEqual(
            measurements["maximum_absolute_snr_error_db"], 0.00001
        )
        self.assertEqual(measurements["shared_gain_exercised_count"], 4)
        with measurement_path.open("r", encoding="utf-8", newline="") as stream:
            rows = tuple(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [float(row["requested_snr_db"]) for row in rows],
            [-6.0, 0.0, 6.0, 12.0],
        )
        self.assertTrue(
            all(float(row["absolute_snr_error_db"]) <= 0.00001 for row in rows)
        )
        self.assertTrue(
            all(float(row["peak_after_shared_gain"]) <= 0.99 for row in rows)
        )
        governance = report["noise_source_governance"]
        self.assertEqual(governance["environmental_noise_source_status"], "not_selected")
        self.assertEqual(governance["official_source"], "unknown")
        self.assertEqual(governance["licence"], "unknown")
        self.assertFalse(governance["dataset_noise_augmentation_authorized"])
        self.assertTrue(report["acceptance"]["all_checks_passed"])
        self.assertTrue(all(report["acceptance"]["checks"].values()))
        scope = report["scope_guard"]
        self.assertTrue(scope["synthetic_waveforms_generated"])
        self.assertTrue(scope["augmentation_software_exercised"])
        for prohibited in (
            "dataset_manifest_loaded",
            "dataset_audio_loaded",
            "logmel_cache_loaded",
            "environmental_noise_source_selected",
            "real_training_data_augmented",
            "dataset_normalization_fitted",
            "model_trained",
            "threshold_fitted",
            "mimii_metrics_calculated",
            "snr_policy_selected",
            "model_selected",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "noise_robustness_claimed",
            "domain_generalisation_claimed",
            "fault_type_claimed",
            "edge_readiness_claimed",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_six_noise_source_metadata_is_complete_and_scope_limited(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "data/manifests/demand_noise_source_verification_v1.json"
        )
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY26_REPORT_SHA256,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["evidence_type"],
            "official_noise_source_metadata_verification",
        )
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(
            report["builder"]["git_commit_contains_all_day26_builders"]
        )
        self.assertTrue(report["builder"]["day26_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "24215949b10ebcb63ab8b327ecf287349bb02ff7",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        source = report["official_source"]
        self.assertEqual(source["version"], "1.0")
        self.assertEqual(source["doi"], "10.5281/zenodo.1227121")
        self.assertEqual(
            source["canonical_verified_metadata_sha256"],
            "0cb4bccfeeea9596dd22f66a87e2a170670e7e2468fa36878b5bd20c073d4b43",
        )
        selection = report["selection"]
        self.assertEqual(selection["selected_archive_count"], 17)
        self.assertEqual(selection["selected_archive_total_bytes"], 1_767_129_401)
        self.assertEqual(
            selection["actual_audio_properties"],
            "unknown_until_acquisition_audit",
        )
        self.assertEqual(
            selection["channel_policy"], "unselected_until_acquisition_audit"
        )
        discrepancy = report["official_evidence_discrepancies"]
        self.assertEqual(discrepancy["description_recording_count"], 15)
        self.assertEqual(
            discrepancy["current_api_16k_archive_object_count"], 17
        )
        self.assertFalse(discrepancy["recording_count_reconciled"])
        self.assertEqual(discrepancy["record_prose_license"], "CC-BY-SA-3.0")
        self.assertEqual(discrepancy["api_metadata_license_id"], "cc-by-4.0")
        self.assertFalse(discrepancy["license_fields_agree"])
        self.assertFalse(discrepancy["redistribution_authorized"])
        self.assertTrue(report["acceptance"]["all_checks_passed"])
        self.assertTrue(all(report["acceptance"].values()))
        scope = report["scope_guard"]
        self.assertTrue(scope["official_metadata_queried"])
        for prohibited in (
            "documentation_downloaded",
            "noise_archives_downloaded",
            "archives_extracted",
            "audio_decoded",
            "audio_channel_selected",
            "noise_manifest_created",
            "real_audio_augmented",
            "model_trained",
            "threshold_fitted",
            "mimii_metrics_calculated",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "noise_robustness_claimed",
            "domain_generalisation_claimed",
            "redistribution_authorized",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_seven_demand_acquisition_is_complete_and_scope_limited(self) -> None:
        report_path = (
            PROJECT_ROOT / "data/manifests/demand_noise_acquisition_v1.json"
        )
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY27_REPORT_SHA256,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["evidence_type"], "environmental_noise_archive_acquisition"
        )
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["acceptance"]["all_checks_passed"])
        self.assertTrue(all(report["acceptance"].values()))
        builder = report["builder"]
        self.assertTrue(builder["accepted_committed_builder_rerun"])
        self.assertTrue(builder["git_commit_contains_all_day27_builders"])
        self.assertTrue(builder["day27_builders_match_git_commit"])
        self.assertEqual(
            builder["git_commit_at_run"],
            "1d355d79733d9b740186ce25cedb4688a83137ad",
        )
        self.assertEqual(builder["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(builder["preserved_unrelated_dirty_paths"], ["LICENSE"])
        frozen = report["frozen_source"]
        self.assertEqual(
            frozen["governance_receipt_sha256"],
            DAY26_REPORT_SHA256,
        )
        self.assertEqual(
            frozen["canonical_verified_metadata_sha256"],
            "0cb4bccfeeea9596dd22f66a87e2a170670e7e2468fa36878b5bd20c073d4b43",
        )
        acquisition = report["acquisition"]
        self.assertEqual(acquisition["archive_count"], 17)
        self.assertEqual(acquisition["expected_compressed_bytes"], 1_767_129_401)
        self.assertEqual(acquisition["observed_compressed_bytes"], 1_767_129_401)
        self.assertEqual(acquisition["reused_archive_count"], 17)
        extraction = report["extraction"]
        self.assertEqual(extraction["archive_count"], 17)
        self.assertEqual(extraction["archive_member_count"], 289)
        self.assertEqual(extraction["file_count"], 272)
        self.assertEqual(extraction["total_uncompressed_bytes"], 2_611_246_784)
        self.assertEqual(extraction["reused_extraction_count"], 17)
        self.assertEqual(extraction["suffix_counts"], {".wav": 272})
        self.assertEqual(
            extraction["aggregate_tree_sha256"],
            "0d1413ecd7da94aeee8c70a7bc9c2689a66fe23317d20342814e5481dfa6af5b",
        )
        archives = report["archives"]
        self.assertEqual(len(archives), 17)
        self.assertTrue(
            all(row["expected_md5"] == row["observed_md5"] for row in archives)
        )
        self.assertTrue(
            all(len(row["observed_sha256"]) == 64 for row in archives)
        )
        self.assertTrue(
            all(row["inventory"]["archive_file_count"] == 16 for row in archives)
        )
        self.assertTrue(
            all(row["extracted_tree"]["file_count"] == 16 for row in archives)
        )
        scope = report["scope_guard"]
        for verified in (
            "noise_archives_acquired",
            "archives_extracted",
            "archive_checksums_verified",
            "extracted_tree_bytes_verified",
        ):
            self.assertTrue(scope[verified], verified)
        for prohibited in (
            "documentation_downloaded",
            "audio_decoded",
            "audio_properties_audited",
            "audio_channel_selected",
            "admitted_noise_manifest_created",
            "augmentation_role_assigned",
            "real_audio_augmented",
            "model_trained",
            "threshold_fitted",
            "mimii_metrics_calculated",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "noise_robustness_claimed",
            "domain_generalisation_claimed",
            "redistribution_authorized",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_four_manifest_identity_and_scope_are_frozen(self) -> None:
        import csv

        manifest_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_recordings_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_recordings_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest_bytes = manifest_path.read_bytes()
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(metadata["evidence_type"], "recording_manifest_metadata")
        self.assertEqual(metadata["manifest"]["row_count"], 4_209)
        self.assertEqual(metadata["manifest"]["total_file_bytes"], 1_347_065_196)
        self.assertEqual(
            hashlib.sha256(manifest_bytes).hexdigest(),
            metadata["manifest"]["sha256"],
        )
        self.assertEqual(len(rows), 4_209)
        self.assertEqual(len({row["relative_path"] for row in rows}), 4_209)
        self.assertEqual(len({row["file_id"] for row in rows}), 4_209)
        self.assertEqual(
            metadata["scope_guard"],
            {
                "audio_decoded": False,
                "audio_metadata_audited": False,
                "duplicate_groups_assigned": False,
                "model_trained": False,
                "preprocessing_performed": False,
                "split_created": False,
            },
        )
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\\\Users\\\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_five_audio_audit_identity_and_scope_are_frozen(self) -> None:
        audit_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_audio_audit_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_audio_audit_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        self.assertEqual(metadata["evidence_type"], "decoded_audio_audit_metadata")
        self.assertEqual(metadata["overall_status"], "pass")
        self.assertEqual(metadata["audit"]["row_count"], 4_209)
        self.assertEqual(
            hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            metadata["audit"]["csv_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(
                PROJECT_ROOT / metadata["source"]["manifest_metadata_path"]
            ),
            metadata["source"]["manifest_metadata_sha256"],
        )
        self.assertEqual(
            metadata["observed_summary"]["integrity_status_counts"],
            {"verified": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["decode_status_counts"],
            {"ok": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["sample_rate_hz_counts"],
            {"16000": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["channel_count_counts"],
            {"1": 4_209},
        )
        self.assertEqual(
            metadata["observed_summary"]["pcm_subtype_counts"],
            {"PCM_S16LE": 4_209},
        )
        self.assertEqual(
            metadata["exact_duplicate_summary"]["exact_duplicate_group_count"],
            0,
        )
        self.assertEqual(metadata["scope_guard"]["audio_decoded"], True)
        self.assertEqual(
            metadata["scope_guard"]["experimental_split_created"], False
        )
        self.assertEqual(
            metadata["scope_guard"]["preprocessing_performed"], False
        )
        self.assertEqual(metadata["scope_guard"]["model_trained"], False)
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_six_split_identity_permissions_and_scope_are_frozen(self) -> None:
        import csv

        split_path = PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.csv"
        metadata_path = (
            PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with split_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(
            metadata["evidence_type"], "recording_level_split_metadata"
        )
        self.assertEqual(metadata["split_id"], "mimii-due-pump-primary-v1")
        self.assertEqual(metadata["protocol_family"], "source_only_domain_generalisation")
        self.assertEqual(metadata["split"]["row_count"], 4_209)
        self.assertEqual(len(rows), 4_209)
        self.assertEqual(len({row["file_id"] for row in rows}), 4_209)
        self.assertEqual(len({row["file_sha256"] for row in rows}), 4_209)
        self.assertEqual(
            hashlib.sha256(split_path.read_bytes()).hexdigest(),
            metadata["split"]["csv_sha256"],
        )
        self.assertEqual(
            metadata["role_counts"],
            {
                "final_source_test": 360,
                "final_target_test": 600,
                "model_selection_source": 120,
                "model_train_source_normal": 2_700,
                "normal_validation_source": 300,
                "reserved_target_adaptation_normal": 9,
                "threshold_calibration_source": 120,
            },
        )
        split_readme = (PROJECT_ROOT / "data/splits/README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("mimii_due_pump_primary_v1.csv", split_readme)
        self.assertNotIn("No split file exists yet", split_readme)
        self.assertIn("Parent-recording and session lineage", split_readme)
        self.assertIn("remain unknown for every row", split_readme)
        self.assertEqual(metadata["final_test"]["file_count"], 960)
        for permission in (
            "may_fit_model",
            "may_fit_normalization",
            "may_source_augmentation",
            "may_select_hyperparameters",
            "may_fit_threshold",
        ):
            self.assertIs(metadata["final_test"][permission], False)
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        for source_name in (
            "manifest_csv",
            "manifest_metadata",
            "audio_audit_csv",
            "audio_audit_metadata",
        ):
            self.assertEqual(
                sha256_text_lf(PROJECT_ROOT / metadata["source"][f"{source_name}_path"]),
                metadata["source"][f"{source_name}_sha256"],
            )
        self.assertEqual(
            metadata["scope_guard"],
            {
                "audio_windowed": False,
                "augmentation_performed": False,
                "features_extracted": False,
                "final_test_used_for_development": False,
                "model_scores_calculated": False,
                "model_trained": False,
                "normalization_fitted": False,
                "recording_level_roles_created": True,
                "threshold_fitted": False,
            },
        )
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_seven_leakage_report_and_scope_are_frozen(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "data/splits/mimii_due_pump_primary_v1.leakage.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY7_REPORT_SHA256,
        )
        self.assertEqual(report["evidence_type"], "leakage_guard_report")
        self.assertEqual(report["guard_id"], "argus-leakage-guard-v1")
        self.assertEqual(report["split_id"], "mimii-due-pump-primary-v1")
        self.assertEqual(
            report["overall_status"], "pass_with_known_lineage_limitation"
        )
        self.assertEqual(report["recording_checks"]["row_count"], 4_209)
        self.assertEqual(
            report["recording_checks"]["unique_file_id_count"], 4_209
        )
        self.assertEqual(
            report["recording_checks"]["unique_file_sha256_count"], 4_209
        )
        self.assertEqual(
            report["recording_checks"]["final_test_recording_count"], 960
        )
        self.assertEqual(
            report["recording_checks"]["known_lineage"][
                "known_lineage_group_count"
            ],
            0,
        )
        self.assertEqual(report["operation_policy"]["operation_count"], 18)
        self.assertEqual(
            report["operation_policy"]["final_access_operations"],
            [
                "frozen_source_metric_reporting",
                "frozen_target_metric_reporting",
            ],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["config_path"]),
            report["builder"]["config_sha256"],
        )
        self.assertEqual(
            self._git_blob_sha256_lf(
                DAY7_PRODUCING_COMMIT, report["builder"]["module_path"]
            ),
            report["builder"]["module_sha256"],
        )
        v2_config_path = (
            PROJECT_ROOT / "configs/leakage/mimii_due_pump_development_v2.toml"
        )
        v2_report_path = (
            PROJECT_ROOT / "data/splits/mimii_due_pump_development_v2.leakage.json"
        )
        self.assertTrue(v2_report_path.is_file())
        self.assertEqual(
            sha256_text_lf(v2_report_path),
            DAY7_V2_REPORT_SHA256,
        )
        v2_spec = load_leakage_spec(v2_config_path, PROJECT_ROOT)
        rebuilt_v2 = serialize_report(build_leakage_report(v2_spec, v2_config_path))
        self.assertEqual(
            hashlib.sha256(rebuilt_v2.encode("utf-8")).hexdigest(),
            DAY7_V2_REPORT_SHA256,
        )
        split_path = PROJECT_ROOT / report["source"]["split_csv_path"]
        self.assertEqual(
            hashlib.sha256(split_path.read_bytes()).hexdigest(),
            report["source"]["split_csv_sha256"],
        )
        self.assertEqual(
            report["future_artifact_state"]["real_derivative_rows_checked"],
            0,
        )
        self.assertEqual(
            report["future_artifact_state"]["real_experiment_records_checked"],
            0,
        )
        self.assertIs(report["scope_guard"]["audio_windowed"], False)
        self.assertIs(report["scope_guard"]["model_trained"], False)
        self.assertIs(report["scope_guard"]["final_test_accessed"], False)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_eight_waveform_smoke_identity_and_scope_are_frozen(self) -> None:
        import csv

        window_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_waveform_smoke_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_waveform_smoke_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with window_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual(
            hashlib.sha256(window_path.read_bytes()).hexdigest(),
            DAY8_WINDOW_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            DAY8_METADATA_SHA256,
        )
        self.assertEqual(
            metadata["evidence_type"],
            "waveform_preprocessing_smoke_metadata",
        )
        self.assertEqual(
            metadata["preprocessing_id"], "mimii-due-pump-waveform-v1"
        )
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({row["artifact_id"] for row in rows}), 30)
        self.assertEqual(len({row["parent_file_id"] for row in rows}), 6)
        self.assertEqual(
            {row["inherited_split_role"] for row in rows},
            {"model_train_source_normal"},
        )
        self.assertEqual({row["sample_rate_hz"] for row in rows}, {"16000"})
        self.assertEqual({row["window_samples"] for row in rows}, {"32000"})
        self.assertEqual({row["hop_samples"] for row in rows}, {"32000"})
        self.assertEqual({row["padding_sample_count"] for row in rows}, {"0"})
        self.assertEqual(metadata["selection"]["recording_count"], 6)
        self.assertEqual(
            metadata["selection"]["section_counts"],
            {"00": 2, "01": 2, "02": 2},
        )
        self.assertEqual(metadata["selection"]["final_test_recording_count"], 0)
        self.assertEqual(metadata["observed_summary"]["window_count"], 30)
        self.assertEqual(
            metadata["leakage_guard"]["derivative_row_count"], 30
        )
        self.assertEqual(
            metadata["leakage_guard"]["operation_authorization"]["role_counts"],
            {"model_train_source_normal": 6},
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            self._git_blob_sha256_lf(
                DAY8_PRODUCING_COMMIT, metadata["builder"]["module_path"]
            ),
            metadata["builder"]["module_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            DAY8_CURRENT_WAVEFORM_MODULE_SHA256,
        )
        self.assertEqual(
            metadata["builder"]["third_party_runtime_dependencies"], []
        )
        self.assertIs(metadata["scope_guard"]["features_extracted"], False)
        self.assertIs(metadata["scope_guard"]["model_trained"], False)
        self.assertIs(metadata["scope_guard"]["final_test_accessed"], False)
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_nine_feature_smoke_identity_and_scope_are_frozen(self) -> None:
        import csv
        import math

        feature_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_feature_smoke_v1.csv"
        )
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_feature_smoke_v1.meta.json"
        )
        window_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_waveform_smoke_v1.csv"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with feature_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = tuple(reader.fieldnames or ())
            rows = list(reader)
        with window_path.open(encoding="utf-8", newline="") as stream:
            windows = {
                row["artifact_id"]: row for row in csv.DictReader(stream)
            }

        self.assertEqual(
            hashlib.sha256(feature_path.read_bytes()).hexdigest(),
            DAY9_FEATURE_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            DAY9_METADATA_SHA256,
        )
        self.assertEqual(metadata["evidence_type"], "audio_feature_smoke_metadata")
        self.assertEqual(metadata["feature_config_id"], "mimii-due-pump-features-v1")
        self.assertEqual(len(rows), 30)
        self.assertEqual(len(headers), 185)
        self.assertEqual(metadata["feature_schema"]["numeric_feature_count"], 166)
        self.assertEqual(len({row["artifact_id"] for row in rows}), 30)
        self.assertEqual(len({row["parent_window_id"] for row in rows}), 30)
        self.assertEqual(len({row["parent_file_id"] for row in rows}), 6)
        self.assertEqual({row["inherited_split_role"] for row in rows}, {"model_train_source_normal"})
        self.assertEqual({row["domain"] for row in rows}, {"source"})
        self.assertEqual({row["condition_label"] for row in rows}, {"normal"})
        self.assertEqual({row["stft_frame_count"] for row in rows}, {"198"})
        self.assertEqual({row["mel_band_count"] for row in rows}, {"64"})
        self.assertEqual({row["mfcc_coefficient_count"] for row in rows}, {"13"})
        for row in rows:
            parent = windows[row["parent_window_id"]]
            self.assertEqual(row["parent_file_id"], parent["parent_file_id"])
            self.assertEqual(row["start_sample"], parent["start_sample"])
            self.assertEqual(row["end_sample"], parent["end_sample"])
        numeric_names = metadata["feature_schema"]["numeric_feature_names"]
        numeric_values = [float(row[name]) for row in rows for name in numeric_names]
        self.assertEqual(len(numeric_values), 4_980)
        self.assertTrue(all(math.isfinite(value) for value in numeric_values))
        self.assertEqual(metadata["observed_summary"]["log_mel_shape_counts"], {"198x64": 30})
        self.assertEqual(metadata["observed_summary"]["mfcc_shape_counts"], {"198x13": 30})
        self.assertEqual(metadata["observed_summary"]["non_finite_value_count"], 0)
        self.assertEqual(metadata["builder"]["runtime_dependencies"], ["numpy==2.3.5"])
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        self.assertTrue(metadata["scope_guard"]["real_window_features_extracted"])
        self.assertFalse(metadata["scope_guard"]["dataset_normalization_fitted"])
        self.assertFalse(metadata["scope_guard"]["anomaly_scores_calculated"])
        self.assertFalse(metadata["scope_guard"]["model_trained"])
        self.assertFalse(metadata["scope_guard"]["plots_created"])
        self.assertFalse(metadata["scope_guard"]["final_test_accessed"])
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_ten_visual_metadata_identity_and_scope_are_frozen(self) -> None:
        metadata_path = (
            PROJECT_ROOT
            / "data/manifests/mimii_due_pump_visual_smoke_v1.meta.json"
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        self.assertEqual(
            hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            DAY10_METADATA_SHA256,
        )
        self.assertEqual(metadata["evidence_type"], "audio_visual_sanity_metadata")
        self.assertEqual(metadata["visual_config_id"], "mimii-due-pump-visual-v1")
        self.assertEqual(
            metadata["builder"]["runtime_dependencies"],
            ["numpy==2.3.5", "Pillow==12.3.0"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["config_path"]),
            metadata["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / metadata["builder"]["module_path"]),
            metadata["builder"]["module_sha256"],
        )
        records = metadata["selection"]["records"]
        self.assertEqual(metadata["selection"]["eligible_feature_row_count"], 30)
        self.assertEqual(metadata["selection"]["selected_real_window_count"], 3)
        self.assertEqual({record["section"] for record in records}, {"00", "01", "02"})
        self.assertEqual(len({record["parent_window_id"] for record in records}), 3)
        self.assertEqual(len({record["parent_file_id"] for record in records}), 3)
        self.assertEqual(
            {record["inherited_split_role"] for record in records},
            {"model_train_source_normal"},
        )
        self.assertEqual({record["domain"] for record in records}, {"source"})
        self.assertEqual({record["condition_label"] for record in records}, {"normal"})
        self.assertEqual(metadata["day7_derivative_guard"]["derivative_row_count"], 3)
        artifacts = metadata["artifacts"]
        self.assertEqual(len(artifacts), 4)
        self.assertEqual(
            {artifact["section"] for artifact in artifacts},
            {"00", "01", "02", "synthetic"},
        )
        for artifact in artifacts:
            self.assertTrue(artifact["path"].startswith("outputs/figures/day10/"))
            self.assertEqual(len(artifact["sha256"]), 64)
            self.assertEqual(artifact["width_pixels"], 1_600)
            self.assertEqual(artifact["height_pixels"], 1_200)
            self.assertEqual(artifact["metrics"]["log_mel_above_scale_fraction"], 0.0)
            self.assertEqual(artifact["metrics"]["log_mel_below_scale_fraction"], 0.0)
        synthetic = next(
            artifact for artifact in artifacts if artifact["section"] == "synthetic"
        )
        self.assertEqual(
            synthetic["metrics"]["dominant_mean_spectrum_frequency_hz"],
            1_000.0,
        )
        self.assertAlmostEqual(
            synthetic["metrics"]["waveform_rms"], 0.353553391, places=9
        )
        self.assertTrue(metadata["scope_guard"]["approved_training_smoke_only"])
        self.assertFalse(metadata["scope_guard"]["dataset_normalization_fitted"])
        self.assertFalse(metadata["scope_guard"]["anomaly_scores_calculated"])
        self.assertFalse(metadata["scope_guard"]["model_trained"])
        self.assertFalse(metadata["scope_guard"]["target_adaptation_accessed"])
        self.assertFalse(metadata["scope_guard"]["final_test_accessed"])
        review = (PROJECT_ROOT / "docs/day10_review.md").read_text(encoding="utf-8")
        self.assertIn("All four images were opened", review)
        self.assertIn("not a fault or", review)
        serialized = metadata_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_eleven_evaluation_known_answers_and_scope_are_frozen(self) -> None:
        report_path = (
            PROJECT_ROOT / "data/manifests/day11_synthetic_evaluation_v1.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY11_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "synthetic_binary_evaluation_known_answer",
        )
        self.assertEqual(
            report["evaluation_config_id"],
            "argus-synthetic-evaluation-v1",
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["config_path"]),
            report["builder"]["config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["module_path"]),
            report["builder"]["module_sha256"],
        )
        fixture_path = PROJECT_ROOT / report["source"]["fixture_csv_path"]
        self.assertEqual(
            hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
            report["source"]["fixture_csv_sha256"],
        )
        self.assertEqual(report["source"]["fixture_row_count"], 34)
        self.assertEqual(
            report["source"]["fixture_partition_counts"],
            {"evaluation": 24, "threshold_calibration": 10},
        )
        self.assertEqual(report["source"]["real_dataset_files_loaded"], 0)
        self.assertEqual(report["source"]["real_model_score_files_loaded"], 0)

        threshold = report["threshold_fit"]
        self.assertEqual(threshold["threshold"], 0.5)
        self.assertEqual(
            threshold["input_role_counts"],
            {"threshold_calibration_source": 10},
        )
        self.assertEqual(threshold["input_condition_counts"], {"normal": 10})
        self.assertEqual(threshold["input_domain_counts"], {"source": 10})
        self.assertEqual(threshold["allowed_false_positive_count"], 1)
        self.assertEqual(threshold["observed_false_positive_count"], 1)
        self.assertFalse(threshold["final_test_accessed"])

        evaluation = report["evaluation"]
        self.assertEqual(set(evaluation["domains"]), {"source", "target"})
        self.assertEqual(len(evaluation["section_domain_cells"]), 6)
        source = evaluation["domains"]["source"]
        target = evaluation["domains"]["target"]
        self.assertEqual(source["roc_auc"], 1.0)
        self.assertAlmostEqual(target["roc_auc"], 5.0 / 6.0)
        self.assertEqual(target["partial_auc"]["raw_area"], 0.05)
        self.assertAlmostEqual(
            target["partial_auc"]["standardized_area"],
            0.7368421052631579,
        )
        self.assertEqual(
            source["thresholded"]["confusion_matrix"],
            {
                "false_negative": 3,
                "false_positive": 0,
                "true_negative": 6,
                "true_positive": 3,
            },
        )
        self.assertEqual(
            target["thresholded"]["confusion_matrix"],
            {
                "false_negative": 2,
                "false_positive": 2,
                "true_negative": 4,
                "true_positive": 4,
            },
        )
        for domain in (source, target):
            for condition in ("normal", "anomaly"):
                distribution = domain["score_distributions"][condition]
                self.assertEqual(
                    sum(distribution["histogram"]["counts"]),
                    distribution["count"],
                )

        self.assertEqual(
            report["scope_guard"],
            {
                "benchmark_audio_loaded": False,
                "benchmark_features_loaded": False,
                "final_test_accessed": False,
                "model_scores_calculated": False,
                "model_trained": False,
                "synthetic_fixture_only": True,
                "target_adaptation_accessed": False,
                "threshold_fitted_on_final_scores": False,
            },
        )
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twelve_ocsvm_development_result_and_scope_are_frozen(self) -> None:
        import csv

        report_path = (
            PROJECT_ROOT
            / "results/baselines/day12_ocsvm_development_v1/report.json"
        )
        score_path = (
            PROJECT_ROOT
            / "results/baselines/day12_ocsvm_development_v1/development_scores.csv"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with score_path.open(encoding="utf-8", newline="") as stream:
            scores = list(csv.DictReader(stream))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY12_REPORT_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(score_path.read_bytes()).hexdigest(),
            DAY12_SCORE_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "development_only_handcrafted_ocsvm_baseline",
        )
        self.assertEqual(report["experiment_id"], "day12-ocsvm-development-v1")
        self.assertEqual(
            report["run_status"],
            "clean_development_result",
        )
        self.assertTrue(report["builder"]["working_tree_clean"])
        self.assertEqual(
            report["builder"]["git_commit"],
            "b70546b151264cb933da93cd817724ff1f6e8e11",
        )
        self.assertEqual(
            self._git_blob_sha256_lf(
                report["builder"]["git_commit"], report["builder"]["module_path"]
            ),
            report["builder"]["module_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(PROJECT_ROOT / report["builder"]["module_path"]),
            DAY12_CURRENT_OCSVM_MODULE_SHA256,
        )
        self.assertEqual(
            sha256_text_lf(
                PROJECT_ROOT / report["builder"]["experiment_config_path"]
            ),
            report["builder"]["experiment_config_sha256"],
        )
        self.assertEqual(
            sha256_text_lf(
                PROJECT_ROOT / report["builder"]["model_config_path"]
            ),
            report["builder"]["model_config_sha256"],
        )
        self.assertEqual(report["data"]["feature_matrix_shape"], [14_700, 166])
        self.assertEqual(
            report["data"]["recording_role_counts"],
            {
                "model_selection_source": 120,
                "model_train_source_normal": 2_700,
                "threshold_calibration_source": 120,
            },
        )
        self.assertEqual(
            report["data"]["window_role_counts"],
            {
                "model_selection_source": 600,
                "model_train_source_normal": 13_500,
                "threshold_calibration_source": 600,
            },
        )
        self.assertEqual(report["data"]["score_row_count"], 240)
        self.assertEqual(report["data"]["score_csv_sha256"], DAY12_SCORE_SHA256)
        self.assertEqual(len(scores), 240)
        self.assertEqual(
            {role: sum(row["split_role"] == role for row in scores) for role in {
                "model_selection_source", "threshold_calibration_source"
            }},
            {"model_selection_source": 120, "threshold_calibration_source": 120},
        )
        self.assertEqual(sum(row["domain"] == "target" for row in scores), 0)
        self.assertEqual(
            sum(row["split_role"].startswith("final_") for row in scores), 0
        )

        selected = report["method"]["selected"]
        self.assertEqual(selected["nu"], 0.1)
        self.assertEqual(selected["gamma_multiplier"], 2.0)
        self.assertAlmostEqual(selected["macro_section_roc_auc"], 0.5925)
        self.assertAlmostEqual(
            selected["macro_section_standardized_pauc"], 0.583333333333333
        )
        self.assertEqual(set(selected["section_metrics"]), {"00", "01", "02"})
        for artifact in report["method"]["model_artifacts_local_ignored"].values():
            self.assertEqual(artifact["training_window_count"], 4_500)
            self.assertEqual(len(artifact["sha256"]), 64)

        calibration = report["development_results"]["threshold_calibration"]
        threshold = calibration["threshold_fit_normal_only"]
        self.assertEqual(threshold["calibration_record_count"], 60)
        self.assertEqual(threshold["input_condition_counts"], {"normal": 60})
        self.assertEqual(threshold["input_domain_counts"], {"source": 60})
        self.assertEqual(
            threshold["input_role_counts"], {"threshold_calibration_source": 60}
        )
        self.assertEqual(threshold["allowed_false_positive_count"], 6)
        self.assertEqual(threshold["observed_false_positive_count"], 6)
        self.assertFalse(threshold["final_test_accessed"])
        self.assertAlmostEqual(
            calibration["metrics"]["overall"]["roc_auc"],
            0.5505555555555557,
        )
        self.assertEqual(
            calibration["metrics"]["overall"]["thresholded"]["confusion_matrix"],
            {
                "false_negative": 48,
                "false_positive": 6,
                "true_negative": 54,
                "true_positive": 12,
            },
        )
        self.assertEqual(
            report["development_results"]["target_domain"],
            {
                "status": "not_calculated",
                "reason": "all strict target evaluation recordings are protected final test",
            },
        )
        self.assertEqual(
            report["scope_guard"],
            {
                "benchmark_development_audio_loaded": True,
                "final_metrics_calculated": False,
                "final_source_test_accessed": False,
                "final_target_test_accessed": False,
                "model_selection_scores_calculated": True,
                "normal_training_features_fitted": True,
                "normal_validation_accessed": False,
                "target_adaptation_accessed": False,
                "threshold_calibration_scores_calculated": True,
                "threshold_fitted_on_normal_calibration_only": True,
            },
        )
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_thirteen_baseline_evaluation_is_frozen_and_development_only(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "results/baselines/day13_ocsvm_evaluation_v1/report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY13_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "independent_development_baseline_evaluation",
        )
        self.assertEqual(report["reconciliation"]["status"], "pass")
        self.assertTrue(report["source"]["clean_run_working_tree_clean"])
        self.assertEqual(report["source"]["score_row_count"], 240)
        self.assertEqual(
            report["conclusion"]["result_classification"],
            "weak_development_baseline_not_effectiveness_evidence",
        )
        self.assertEqual(report["error_analysis"]["total_false_positive"], 6)
        self.assertEqual(report["error_analysis"]["total_false_negative"], 48)
        self.assertFalse(
            report["conclusion"]["candidate_grid_expanded_after_results"]
        )
        scope = report["scope_guard"]
        self.assertTrue(scope["score_table_only"])
        self.assertFalse(scope["model_trained"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        for artifact in report["artifacts"].values():
            path = PROJECT_ROOT / artifact["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), artifact["sha256"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_fourteen_checkpoint_is_frozen_honest_and_scope_limited(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "results/checkpoints/day14_reproducibility_v1/report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY14_REPORT_SHA256,
        )
        self.assertEqual(report["evidence_type"], "day14_reproducibility_checkpoint")
        self.assertEqual(
            report["status"],
            "pass_with_documented_independence_and_final_data_limits",
        )
        self.assertEqual(report["artifact_verification"]["tracked_artifact_count"], 23)
        self.assertEqual(report["artifact_verification"]["local_artifact_count"], 2)
        self.assertGreaterEqual(report["acceptance_commands"]["tests"]["test_count"], 139)
        self.assertFalse(
            report["clean_replay"]["independent_non_author_reproduction"]
        )
        self.assertTrue(report["baseline"]["ancestor_of_origin_main"])
        scope = report["scope_guard"]
        self.assertFalse(scope["train_new_model"])
        self.assertFalse(scope["access_target_adaptation"])
        self.assertFalse(scope["access_final_source_test"])
        self.assertFalse(scope["access_final_target_test"])
        inventory_path = PROJECT_ROOT / report["artifact_verification"]["inventory_path"]
        environment_path = PROJECT_ROOT / report["environment"]["artifact_path"]
        self.assertEqual(
            hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
            report["artifact_verification"]["inventory_sha256"],
        )
        self.assertEqual(
            hashlib.sha256(environment_path.read_bytes()).hexdigest(),
            report["environment"]["artifact_sha256"],
        )
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_fifteen_sanity_result_is_frozen_and_development_only(self) -> None:
        import csv

        root = PROJECT_ROOT / "results/baselines/day15_statistical_sanity_v1"
        report_path = root / "report.json"
        score_path = root / "development_scores.csv"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with score_path.open(encoding="utf-8", newline="") as stream:
            scores = list(csv.DictReader(stream))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY15_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"], "development_statistical_sanity_baseline"
        )
        self.assertEqual(report["run_status"], "complete")
        self.assertTrue(report["builder"]["git_commit_contains_all_day15_builders"])
        self.assertTrue(report["builder"]["day15_builders_match_git_commit"])
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(report["cache_validation"]["feature_matrix_shape"], [14_700, 166])
        self.assertEqual(report["cache_validation"]["recording_count"], 2_940)
        self.assertEqual(report["cache_validation"]["final_or_target_recording_count"], 0)
        self.assertEqual(len(scores), 480)
        self.assertEqual(
            {
                method: sum(row["method_id"] == method for row in scores)
                for method in {
                    "energy_abs_robust_z",
                    "transparent_stats_diagonal_rms_z",
                }
            },
            {
                "energy_abs_robust_z": 240,
                "transparent_stats_diagonal_rms_z": 240,
            },
        )
        self.assertEqual(sum(row["domain"] == "target" for row in scores), 0)
        self.assertEqual(
            sum(row["split_role"].startswith("final_") for row in scores), 0
        )
        self.assertTrue(
            report["method_policy"]["methods_predeclared_before_result_inspection"]
        )
        self.assertFalse(report["method_policy"]["selection_between_methods_performed"])
        self.assertAlmostEqual(
            report["development_results"]["energy_abs_robust_z"]
            ["threshold_calibration_source"]["roc_auc"],
            0.48583333333333334,
        )
        self.assertAlmostEqual(
            report["development_results"]["transparent_stats_diagonal_rms_z"]
            ["model_selection_source"]["roc_auc"],
            0.6377777777777778,
        )
        for name in ("score_csv", "metric_csv", "comparison_csv"):
            path = PROJECT_ROOT / report["artifacts"][f"{name}_path"]
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                report["artifacts"][f"{name}_sha256"],
            )
        scope = report["scope_guard"]
        self.assertFalse(scope["normal_validation_accessed"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        self.assertFalse(scope["final_performance_claimed"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_sixteen_mahalanobis_result_is_frozen_and_development_only(self) -> None:
        import csv

        root = PROJECT_ROOT / "results/baselines/day16_mahalanobis_development_v1"
        report_path = root / "report.json"
        score_path = root / "development_scores.csv"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with score_path.open(encoding="utf-8", newline="") as stream:
            scores = list(csv.DictReader(stream))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY16_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"], "development_shrinkage_mahalanobis_baseline"
        )
        self.assertEqual(report["cache_validation"]["feature_matrix_shape"], [14_700, 166])
        self.assertEqual(report["cache_validation"]["final_or_target_recording_count"], 0)
        self.assertEqual(len(scores), 240)
        self.assertEqual({row["method_id"] for row in scores}, {
            "all_features_ledoit_wolf_mahalanobis_sq"
        })
        self.assertEqual(sum(row["domain"] == "target" for row in scores), 0)
        self.assertEqual(
            sum(row["split_role"].startswith("final_") for row in scores), 0
        )
        policy = report["method_policy"]
        self.assertTrue(policy["all_166_features_used"])
        self.assertFalse(policy["feature_selection_performed"])
        self.assertFalse(policy["hyperparameter_selection_performed"])
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "d7f150fb47236ecd5b7852b7d34d769cd6d2d00d",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        self.assertAlmostEqual(
            report["development_results"]["model_selection_source"]["roc_auc"],
            0.6305555555555555,
        )
        self.assertAlmostEqual(
            report["development_results"]["threshold_calibration_source"]["roc_auc"],
            0.5936111111111111,
        )
        for section in ("00", "01", "02"):
            evidence = report["training_only_reference_evidence"][section]
            self.assertEqual(evidence["training_window_count"], 4_500)
            self.assertEqual(evidence["feature_count"], 166)
            self.assertGreater(evidence["covariance_minimum_eigenvalue"], 0.0)
        for name in ("score_csv", "metric_csv", "comparison_csv"):
            path = PROJECT_ROOT / report["artifacts"][f"{name}_path"]
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                report["artifacts"][f"{name}_sha256"],
            )
        scope = report["scope_guard"]
        self.assertFalse(scope["normal_validation_accessed"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_seventeen_uncertainty_is_paired_and_development_only(self) -> None:
        import csv

        root = PROJECT_ROOT / "results/baselines/day17_baseline_uncertainty_v1"
        report_path = root / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with (root / "point_estimates.csv").open(encoding="utf-8", newline="") as stream:
            points = list(csv.DictReader(stream))
        with (root / "method_intervals.csv").open(encoding="utf-8", newline="") as stream:
            intervals = list(csv.DictReader(stream))
        with (root / "paired_differences.csv").open(encoding="utf-8", newline="") as stream:
            differences = list(csv.DictReader(stream))

        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY17_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "development_baseline_paired_bootstrap_uncertainty",
        )
        self.assertEqual(report["input_validation"]["recordings_per_method"], 240)
        self.assertEqual(report["input_validation"]["recordings_per_role"], 120)
        self.assertTrue(report["input_validation"]["identical_recording_alignment"])
        self.assertTrue(report["input_validation"]["published_metrics_reconciled"])
        design = report["resampling_design"]
        self.assertEqual(design["unit"], "recording")
        self.assertEqual(design["strata"], ["split_role", "section", "label"])
        self.assertTrue(design["paired_across_methods"])
        self.assertEqual(design["bootstrap_resamples"], 5_000)
        self.assertEqual(design["random_seed"], 17_082_026)
        self.assertEqual(len(points), 8)
        self.assertEqual(len(intervals), 24)
        self.assertEqual(len(differences), 18)
        self.assertEqual(
            {row["evidence_classification"] for row in differences},
            {"inconclusive"},
        )
        self.assertEqual(
            report["comparison_summary"]["stable_primary_advantage_methods"], []
        )
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "f49d5455c0d22d917487a3fd88140f366bc090cc",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        for artifact in (
            "point_estimates_csv",
            "method_intervals_csv",
            "paired_differences_csv",
        ):
            path = PROJECT_ROOT / report["artifacts"][f"{artifact}_path"]
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                report["artifacts"][f"{artifact}_sha256"],
            )
        scope = report["scope_guard"]
        self.assertFalse(scope["model_trained"])
        self.assertFalse(scope["model_selected"])
        self.assertFalse(scope["normal_validation_accessed"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_eighteen_autoencoder_is_synthetic_and_reproducible(self) -> None:
        report_path = (
            PROJECT_ROOT / "results/checkpoints/day18_autoencoder_smoke_v1/report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY18_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"], "synthetic_software_verification_only"
        )
        architecture = report["architecture"]
        self.assertEqual(architecture["layer_widths"], [166, 64, 16, 64, 166])
        self.assertEqual(architecture["bottleneck_width"], 16)
        self.assertEqual(architecture["parameter_count"], 23_606)
        self.assertEqual(architecture["fixed_epochs"], 50)
        training = report["training_evidence"]
        self.assertEqual(training["training_role"], "synthetic_normal_only")
        self.assertEqual(training["training_vector_count"], 512)
        self.assertEqual(training["epochs_completed"], 50)
        self.assertLess(
            training["final_half_squared_error_loss"],
            training["initial_half_squared_error_loss"],
        )
        self.assertEqual(len(training["learned_array_sha256"]), 10)
        acceptance = report["acceptance"]
        self.assertTrue(acceptance["all_checks_passed"])
        self.assertTrue(all(acceptance["checks"].values()))
        diagnostic = report["synthetic_diagnostic"]
        self.assertGreaterEqual(diagnostic["shifted_to_normal_mean_score_ratio"], 2.0)
        self.assertGreaterEqual(diagnostic["synthetic_roc_auc"], 0.95)
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "6934e800eab371991233a978dd45c0d3259fd974",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        scope = report["scope_guard"]
        self.assertFalse(scope["dataset_manifest_loaded"])
        self.assertFalse(scope["audio_loaded"])
        self.assertFalse(scope["feature_cache_loaded"])
        self.assertFalse(scope["mimii_metrics_calculated"])
        self.assertFalse(scope["threshold_fitted"])
        self.assertFalse(scope["architecture_selected"])
        self.assertFalse(scope["hyperparameters_selected"])
        self.assertFalse(scope["normal_validation_accessed"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        self.assertFalse(scope["benchmark_performance_claimed"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_nineteen_autoencoder_is_development_only_and_frozen(self) -> None:
        import csv

        root = PROJECT_ROOT / "results/baselines/day19_autoencoder_development_v1"
        score_path = root / "development_scores.csv"
        metric_path = root / "section_metrics.csv"
        comparison_path = root / "frozen_baseline_comparison.csv"
        report_path = root / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY19_REPORT_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(score_path.read_bytes()).hexdigest(), DAY19_SCORE_SHA256
        )
        self.assertEqual(
            hashlib.sha256(metric_path.read_bytes()).hexdigest(), DAY19_METRIC_SHA256
        )
        self.assertEqual(
            hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
            DAY19_COMPARISON_SHA256,
        )
        with score_path.open(encoding="utf-8", newline="") as stream:
            scores = list(csv.DictReader(stream))
        with metric_path.open(encoding="utf-8", newline="") as stream:
            metrics = list(csv.DictReader(stream))
        self.assertEqual(len(scores), 240)
        self.assertEqual(len(metrics), 8)
        self.assertEqual({row["domain"] for row in scores}, {"source"})
        self.assertEqual({row["window_count"] for row in scores}, {"5"})
        self.assertEqual(
            {row["split_role"] for row in scores},
            {"model_selection_source", "threshold_calibration_source"},
        )
        self.assertEqual(
            report["evidence_type"],
            "source_development_dense_autoencoder_baseline",
        )
        self.assertEqual(
            report["run_status"], "accepted_committed_builder_rerun"
        )
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "f203a5c71337c5ef1b9695905e553124a09b1daa",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        self.assertEqual(
            report["development_results"]["model_selection_source"]["roc_auc"],
            0.6186111111111111,
        )
        self.assertEqual(
            report["development_results"]["threshold_calibration_source"][
                "roc_auc"
            ],
            0.5544444444444445,
        )
        for section, seed in {"00": 18082026, "01": 18082027, "02": 18082028}.items():
            evidence = report["training_evidence"][section]
            self.assertEqual(evidence["training_window_count"], 4_500)
            self.assertEqual(evidence["epochs_completed"], 50)
            self.assertEqual(evidence["parameter_count"], 23_606)
            self.assertEqual(evidence["random_seed"], seed)
            self.assertEqual(len(evidence["learned_array_sha256"]), 10)
        scope = report["scope_guard"]
        self.assertFalse(scope["raw_audio_accessed"])
        self.assertFalse(scope["normal_validation_accessed"])
        self.assertFalse(scope["target_adaptation_accessed"])
        self.assertFalse(scope["final_source_test_accessed"])
        self.assertFalse(scope["final_target_test_accessed"])
        self.assertFalse(scope["model_or_threshold_selected"])
        self.assertFalse(scope["statistical_significance_claimed"])
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_failure_analysis_is_frozen_and_scope_limited(self) -> None:
        import csv
        import xml.etree.ElementTree as ET

        root = PROJECT_ROOT / "results/diagnostics/day20_b3_failure_analysis_v1"
        artifact_hashes = {
            "failure_records.csv": DAY20_FAILURE_SHA256,
            "score_distributions.csv": DAY20_DISTRIBUTION_SHA256,
            "feature_residuals.csv": DAY20_RESIDUAL_SHA256,
            "method_intervals.csv": DAY20_INTERVAL_SHA256,
            "paired_differences.csv": DAY20_DIFFERENCE_SHA256,
            "score_distributions.svg": DAY20_SVG_SHA256,
        }
        for name, expected_hash in artifact_hashes.items():
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(),
                expected_hash,
                name,
            )
        row_expectations = {
            "failure_records.csv": 240,
            "score_distributions.csv": 48,
            "feature_residuals.csv": 996,
            "method_intervals.csv": 18,
            "paired_differences.csv": 12,
        }
        for name, expected_rows in row_expectations.items():
            with (root / name).open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), expected_rows, name)
        ET.parse(root / "score_distributions.svg")

        report_path = root / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY20_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "retrospective_frozen_b3_source_development_diagnostic",
        )
        self.assertEqual(
            report["run_status"],
            "accepted_committed_builder_rerun",
        )
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(report["builder"]["day20_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "31a3179b6f786159e3acc2ffd8d58cadc98c0f52",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        self.assertTrue(report["input_validation"]["all_frozen_hashes_passed"])
        self.assertTrue(report["input_validation"]["identical_recording_alignment"])
        self.assertTrue(report["input_validation"]["published_metrics_reconciled"])
        self.assertEqual(report["input_validation"]["recordings_per_method"], 240)
        self.assertEqual(
            report["paired_interval_classification_counts"],
            {"inconclusive": 9, "lower": 3},
        )
        self.assertEqual(
            report["failure_summary"]["threshold_calibration_source"]["02"],
            {
                "false_negative": 19,
                "false_positive": 4,
                "true_negative": 16,
                "true_positive": 1,
            },
        )
        for evidence in report["frozen_b3_replay"].values():
            self.assertTrue(evidence["exact_identity_match"])
            self.assertEqual(evidence["epochs_completed"], 50)
        for role in ("model_selection_source", "threshold_calibration_source"):
            for section in ("00", "01", "02"):
                top = report["top_residual_features"][role][section]
                for direction in (
                    "anomaly_lower_residual_features",
                    "anomaly_higher_residual_features",
                ):
                    self.assertEqual(len(top[direction]), 5)
                    self.assertTrue(
                        all(item["feature_name"] for item in top[direction])
                    )
        scope = report["scope_guard"]
        self.assertTrue(scope["frozen_scores_reused"])
        self.assertTrue(scope["exact_b3_regenerated_for_residuals"])
        for prohibited in (
            "b3_altered",
            "hyperparameters_fitted",
            "threshold_fitted",
            "features_selected",
            "model_selected",
            "raw_audio_accessed",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "fault_type_inferred",
            "statistical_superiority_claimed",
            "independent_test_claimed",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_one_logmel_cache_report_is_complete_and_scope_limited(self) -> None:
        report_path = (
            PROJECT_ROOT / "results/checkpoints/day21_logmel_cache_v1/report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY21_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"],
            "full_source_development_logmel_cache_validation",
        )
        self.assertEqual(
            report["run_status"],
            "accepted_committed_builder_rerun",
        )
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(report["builder"]["day21_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "6468b565080aa8e4243f1d62d0a20da7f8de437e",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        selection = report["selection"]
        self.assertEqual(selection["recording_count"], 2_940)
        self.assertEqual(selection["window_count"], 14_700)
        self.assertEqual(
            selection["role_recording_counts"],
            {
                "model_selection_source": 120,
                "model_train_source_normal": 2_700,
                "threshold_calibration_source": 120,
            },
        )
        self.assertEqual(
            selection["section_window_counts"],
            {"00": 4_900, "01": 4_900, "02": 4_900},
        )
        cache = report["local_cache"]
        self.assertEqual(cache["shape"], [14_700, 198, 64])
        self.assertEqual(cache["dtype"], "<f4")
        self.assertEqual(cache["byte_count"], 745_113_728)
        self.assertEqual(cache["non_finite_value_count"], 0)
        self.assertTrue(cache["memory_mappable"])
        self.assertEqual(
            cache["sha256"],
            "104e3edabeabe42874c5183f2f092a702d0869c61d10c754dd164710b14773ad",
        )
        self.assertEqual(
            report["lineage"]["sha256"],
            "69e8b40c99b9431712f8fc967f6849cc2a62b3de748702f2a2b9937716a1267d",
        )
        self.assertEqual(report["lineage"]["row_count"], 14_700)
        self.assertEqual(
            report["lineage"]["derivative_validation"]["derivative_row_count"],
            14_700,
        )
        parity = report["parity"]
        self.assertTrue(parity["all_checks_passed"])
        self.assertEqual(parity["all_window_summary_comparisons"], 14_700)
        self.assertEqual(parity["all_window_summary_max_abs_error"], 0.0)
        self.assertEqual(parity["complete_reference_window_count"], 30)
        self.assertEqual(parity["complete_reference_max_abs_error"], 0.0)
        self.assertLessEqual(
            parity["float32_roundtrip_max_abs_error"],
            parity["float32_roundtrip_tolerance"],
        )
        scope = report["scope_guard"]
        self.assertTrue(scope["source_development_audio_loaded"])
        for prohibited in (
            "normalization_fitted",
            "augmentation_applied",
            "model_trained",
            "threshold_fitted",
            "anomaly_scores_calculated",
            "architecture_selected",
            "hyperparameters_selected",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "benchmark_performance_claimed",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_two_compact_cnn_report_is_complete_and_scope_limited(self) -> None:
        report_path = (
            PROJECT_ROOT
            / "results/checkpoints/day22_compact_cnn_smoke_v1/report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest(),
            DAY22_REPORT_SHA256,
        )
        self.assertEqual(
            report["evidence_type"], "synthetic_software_verification_only"
        )
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(report["builder"]["day22_builders_match_git_commit"])
        self.assertTrue(
            report["builder"]["git_commit_contains_all_day22_builders"]
        )
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "0fe2af97bee3f356a70b5355813ce9357de29557",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(
            report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"]
        )
        self.assertEqual(report["environment"]["torch"], "2.7.1+cpu")
        architecture = report["architecture"]
        self.assertEqual(architecture["input_shape"], [1, 198, 64])
        self.assertEqual(architecture["embedding_dimension"], 128)
        self.assertEqual(architecture["parameter_count"], 45_131)
        self.assertLessEqual(
            architecture["parameter_count"],
            architecture["maximum_planning_parameter_count"],
        )
        training = report["training_evidence"]
        self.assertEqual(training["epochs_completed"], 12)
        self.assertEqual(training["synthetic_training_accuracy"], 1.0)
        self.assertEqual(training["learned_array_count"], 84)
        self.assertEqual(
            training["model_fingerprint_sha256"],
            "1340c415a2e8947d80dc81f5d48a40a76ce021269dd16eba28756bb4483033f1",
        )
        scoring = report["embedding_and_scoring_evidence"]
        self.assertEqual(scoring["embedding_shape"], [72, 128])
        self.assertGreater(
            scoring["shifted_to_normal_mean_score_ratio"],
            report["acceptance"]["minimum_score_ratio"],
        )
        self.assertAlmostEqual(scoring["synthetic_roc_auc"], 1.0, places=12)
        self.assertTrue(report["acceptance"]["all_checks_passed"])
        self.assertTrue(all(report["acceptance"]["checks"].values()))
        scope = report["scope_guard"]
        self.assertTrue(scope["synthetic_logmel_generated"])
        for prohibited in (
            "dataset_manifest_loaded",
            "audio_loaded",
            "logmel_cache_loaded",
            "dataset_normalization_fitted",
            "mimii_metrics_calculated",
            "threshold_fitted",
            "architecture_selected",
            "hyperparameters_selected",
            "augmentation_applied",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "benchmark_performance_claimed",
            "edge_readiness_claimed",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_day_twenty_three_compact_cnn_result_is_complete_and_scope_limited(self) -> None:
        output = PROJECT_ROOT / "results/baselines/day23_compact_cnn_development_v1"
        report_path = output / "report.json"
        score_path = output / "development_scores.csv"
        metric_path = output / "section_metrics.csv"
        comparison_path = output / "frozen_baseline_comparison.csv"
        self.assertEqual(hashlib.sha256(score_path.read_bytes()).hexdigest(), DAY23_SCORE_SHA256)
        self.assertEqual(hashlib.sha256(metric_path.read_bytes()).hexdigest(), DAY23_METRIC_SHA256)
        self.assertEqual(
            hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
            DAY23_COMPARISON_SHA256,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(report_path.read_bytes()).hexdigest(), DAY23_REPORT_SHA256)
        self.assertEqual(report["evidence_type"], "source_development_compact_cnn_baseline")
        self.assertEqual(report["run_status"], "accepted_committed_builder_rerun")
        self.assertTrue(report["builder"]["accepted_committed_builder_rerun"])
        self.assertTrue(report["builder"]["git_commit_contains_all_day23_builders"])
        self.assertTrue(report["builder"]["day23_builders_match_git_commit"])
        self.assertEqual(
            report["builder"]["git_commit_at_run"],
            "2aeb564c17501a32db2de4b2501f329d8c3e34cf",
        )
        self.assertEqual(report["builder"]["unexpected_dirty_paths_at_run"], [])
        self.assertEqual(report["builder"]["preserved_unrelated_dirty_paths"], ["LICENSE"])
        lineage = report["lineage_validation"]
        self.assertEqual(lineage["row_count"], 14700)
        self.assertEqual(lineage["recording_count"], 2940)
        self.assertEqual(
            lineage["role_window_counts"],
            {
                "model_selection_source": 600,
                "model_train_source_normal": 13500,
                "threshold_calibration_source": 600,
            },
        )
        self.assertEqual(lineage["protected_recording_count"], 0)
        training = report["training_evidence"]
        self.assertEqual(training["epochs_completed"], 12)
        self.assertEqual(training["learned_array_count"], 84)
        self.assertTrue(training["finite_gradients"])
        self.assertEqual(training["normalizer_zero_scale_mel_count"], 0)
        self.assertEqual(
            training["model_fingerprint_sha256"],
            "a5638d460cf4dad80724c15b103f408e1bec824b7e660ee22a47bc08f8909ef1",
        )
        self.assertEqual(
            training["reference_training_counts"],
            {"00": 4500, "01": 4500, "02": 4500},
        )
        threshold = report["threshold_fit"]
        self.assertEqual(threshold["calibration_record_count"], 60)
        self.assertEqual(threshold["input_condition_counts"], {"normal": 60})
        self.assertEqual(threshold["input_role_counts"], {"threshold_calibration_source": 60})
        self.assertFalse(threshold["final_test_accessed"])
        results = report["development_results"]
        self.assertAlmostEqual(results["model_selection_source"]["roc_auc"], 0.6291666666666667)
        self.assertAlmostEqual(results["threshold_calibration_source"]["roc_auc"], 0.5611111111111111)
        self.assertAlmostEqual(results["model_selection_source"]["recall"], 0.2833333333333333)
        self.assertAlmostEqual(results["threshold_calibration_source"]["recall"], 0.1)
        with score_path.open("r", encoding="utf-8", newline="") as stream:
            scores = tuple(csv.DictReader(stream))
        self.assertEqual(len(scores), 240)
        self.assertEqual({int(row["window_count"]) for row in scores}, {5})
        self.assertEqual({row["domain"] for row in scores}, {"source"})
        with metric_path.open("r", encoding="utf-8", newline="") as stream:
            metrics = tuple(csv.DictReader(stream))
        self.assertEqual(len(metrics), 8)
        section_02 = next(
            row
            for row in metrics
            if row["split_role"] == "threshold_calibration_source"
            and row["section"] == "02"
        )
        self.assertAlmostEqual(float(section_02["roc_auc"]), 0.4675)
        self.assertEqual(float(section_02["recall"]), 0.0)
        scope = report["scope_guard"]
        for prohibited in (
            "raw_audio_accessed",
            "augmentation_applied",
            "architecture_selected",
            "optimizer_selected",
            "epochs_selected",
            "seed_selected",
            "score_selected",
            "normal_validation_accessed",
            "target_adaptation_accessed",
            "final_source_test_accessed",
            "final_target_test_accessed",
            "final_performance_claimed",
            "statistical_superiority_claimed",
            "domain_generalisation_claimed",
            "noise_robustness_claimed",
            "edge_readiness_claimed",
        ):
            self.assertFalse(scope[prohibited], prohibited)
        serialized = report_path.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", serialized)
        self.assertNotIn("C:/Users/", serialized)

    def test_definition_of_done_has_team_review_and_honest_contingency(self) -> None:
        definition = (PROJECT_ROOT / "docs/definition_of_done.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Registered team: three students", definition)
        self.assertIn("Technical lead and current primary implementer: Habib", definition)
        self.assertIn("Self-review must never be labelled independent", definition)
        self.assertIn("Every principal final result requires reproduction", definition)

    def test_provenance_disposition_and_final_policy_separation_are_recorded(self) -> None:
        disposition_path = (
            PROJECT_ROOT
            / "docs/audits/provenance_day7_day8_day12_builder_drift_2026_12_14_v1/disposition.md"
        )
        final_policy_path = (
            PROJECT_ROOT / "configs/leakage/mimii_due_pump_final_v1.toml"
        )
        self.assertTrue(disposition_path.is_file())
        self.assertTrue(final_policy_path.is_file())
        disposition_text = disposition_path.read_text(encoding="utf-8")
        self.assertIn("provenance-day7-day8-day12-disposition-2026-12-16-v1", disposition_text)
        self.assertIn(DAY7_V2_REPORT_SHA256, disposition_text)
        self.assertNotIn("C:\\Users\\", disposition_text)
        self.assertNotIn("C:/Users/", disposition_text)

    def test_experiment_template_records_protected_data_roles(self) -> None:
        template = (PROJECT_ROOT / "docs/experiment_template.md").read_text(
            encoding="utf-8"
        )
        required_fields = (
            "Git commit:",
            "Manifest path and SHA-256:",
            "Split-file path and SHA-256:",
            "Normalization-fitting IDs/query:",
            "Augmentation-source IDs/query:",
            "Threshold-fitting IDs/query:",
            "Final-holdout accessed:",
        )
        missing = [field for field in required_fields if field not in template]
        self.assertEqual(missing, [], f"Missing evidence fields: {missing}")


if __name__ == "__main__":
    unittest.main()
