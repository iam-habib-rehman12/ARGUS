"""Acceptance tests for the Day 14 reproducibility checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.reproducibility import (  # noqa: E402
    CommandSummary,
    build_reproducibility_checkpoint,
    load_reproducibility_spec,
    verify_artifact_inventory,
    verify_baseline_commit,
    verify_environment,
    verify_replay_receipt,
)


CONFIG_PATH = PROJECT_ROOT / "configs/reproducibility/day14_checkpoint_v1.toml"


class ReproducibilityCheckpointTest(unittest.TestCase):
    """Prove the checkpoint fails closed on scope, bytes, locks, and counts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_reproducibility_spec(CONFIG_PATH, PROJECT_ROOT)

    def test_configuration_covers_every_day_and_rejects_scope_drift(self) -> None:
        self.assertEqual(len(self.spec.tracked_artifacts), 23)
        self.assertEqual(
            {artifact.day for artifact in self.spec.tracked_artifacts},
            set(range(1, 14)),
        )
        original = CONFIG_PATH.read_text(encoding="utf-8")
        changed = original.replace(
            "access_final_target_test = false",
            "access_final_target_test = true",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.toml"
            path.write_text(changed, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prohibited operation"):
                load_reproducibility_spec(path, PROJECT_ROOT)

    def test_all_tracked_checkpoint_artifacts_match_frozen_hashes(self) -> None:
        rows, csv_text = verify_artifact_inventory(self.spec, include_local=False)
        self.assertEqual(len(rows), 23)
        self.assertTrue(all(row["status"] == "pass" for row in rows))
        self.assertEqual(csv_text.count("\n"), 24)
        self.assertNotIn("C:\\Users\\", csv_text)

    def test_artifact_hash_tampering_is_rejected(self) -> None:
        first = self.spec.tracked_artifacts[0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.pdf"
            path.write_bytes(first.path.read_bytes() + b"changed")
            changed_artifact = replace(first, path=path)
            changed_spec = replace(
                self.spec,
                tracked_artifacts=(changed_artifact, *self.spec.tracked_artifacts[1:]),
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_artifact_inventory(changed_spec, include_local=False)

    def test_replay_receipt_is_pinned_and_not_mislabelled_independent(self) -> None:
        receipt = verify_replay_receipt(self.spec)
        self.assertFalse(receipt["execution"]["independent_non_author_reproduction"])
        self.assertTrue(receipt["execution"]["temporary_clean_worktree_removed"])
        self.assertFalse(any(receipt["scope_guard"].values()))
        self.assertEqual(len(receipt["phases"]), 6)

    def test_environment_and_requirement_files_reconcile_exactly(self) -> None:
        environment = verify_environment(self.spec)
        self.assertEqual(environment["python"]["status"], "pass")
        self.assertEqual(environment["requirements"]["status"], "pass")
        self.assertEqual(environment["requirements"]["direct_dependency_count"], 3)
        self.assertEqual(environment["requirements"]["locked_distribution_count"], 7)

    def test_readme_bootstraps_locked_environment_before_editable_install(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        environment_section = readme.split("## Python environment", maxsplit=1)[1]
        environment_section = environment_section.split("## Active gate", maxsplit=1)[0]
        self.assertIn(
            "python -m pip install -r requirements-lock.txt -r requirements-day22-cnn-lock.txt",
            environment_section,
        )
        self.assertIn("python -m pip install --no-deps -e .", environment_section)
        self.assertIn('Do not substitute `python -m pip install -e ".[cnn]"`', environment_section)
        self.assertIn("python -m unittest discover -s tests -v", environment_section)

    def test_baseline_commit_is_in_head_and_origin_history(self) -> None:
        result = verify_baseline_commit(self.spec)
        self.assertTrue(result["commit_object_exists"])
        self.assertTrue(result["ancestor_of_head"])
        self.assertTrue(result["ancestor_of_origin_main"])

    def test_acceptance_count_weakening_fails_before_large_local_hashes(self) -> None:
        passing_policy = CommandSummary(
            command="python scripts/check_repository.py",
            status="pass",
            observed_count=self.spec.minimum_repository_candidate_paths,
        )
        too_few_tests = CommandSummary(
            command="python -m unittest discover -s tests",
            status="pass",
            observed_count=self.spec.minimum_test_count - 1,
        )
        with self.assertRaisesRegex(ValueError, "test suite"):
            build_reproducibility_checkpoint(
                self.spec,
                test_summary=too_few_tests,
                policy_summary=passing_policy,
            )


if __name__ == "__main__":
    unittest.main()
