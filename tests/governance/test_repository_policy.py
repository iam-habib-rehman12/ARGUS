"""Day 2 repository and data-governance policy tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.repository import (  # noqa: E402
    config_path_violations,
    load_policy,
    repository_structure_violations,
    tracked_path_violations,
)


POLICY_PATH = PROJECT_ROOT / "configs/repository_policy.toml"


class RepositoryPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_policy(POLICY_PATH)

    def test_policy_schema_and_identity(self) -> None:
        self.assertEqual(self.policy.schema_version, 1)
        self.assertEqual(
            self.policy.policy_id, "argus-repository-data-governance-v1"
        )
        self.assertEqual(
            self.policy.config_scan_excluded_files,
            frozenset({"configs/repository_policy.toml"}),
        )

    def test_documented_placeholders_and_charter_are_allowed(self) -> None:
        paths = (
            "data/raw/.gitkeep",
            "data/interim/.gitkeep",
            "data/processed/.gitkeep",
            "outputs/README.md",
            "docs/charter/Argus_Project_Charter_v1.0.pdf",
            "tests/fixtures/audio/synthetic.wav",
        )
        self.assertEqual(tracked_path_violations(paths, self.policy), ())

    def test_current_repository_structure_is_complete(self) -> None:
        self.assertEqual(
            repository_structure_violations(PROJECT_ROOT, self.policy), ()
        )

    def test_missing_required_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            violations = repository_structure_violations(
                Path(temporary_directory), self.policy
            )
        self.assertTrue(
            any("configs/data" in violation for violation in violations)
        )

    def test_deliberately_contaminated_paths_are_rejected(self) -> None:
        paths = (
            "data/raw/dev_data_pump.zip",
            "data/interim/window.npy",
            "data/processed/logmel.npz",
            "outputs/experiments/scores.csv",
            "models/final.pt",
            ".env",
            "private-key.pem",
        )
        violations = tracked_path_violations(paths, self.policy)

        for path in paths:
            self.assertTrue(
                any(path in violation for violation in violations),
                f"Expected policy to reject {path}",
            )

    def test_windows_paths_are_normalized_before_checking(self) -> None:
        violations = tracked_path_violations(
            (r"data\raw\archive.zip",), self.policy
        )
        self.assertTrue(any("data/raw/archive.zip" in item for item in violations))

    def test_audio_fixture_exception_does_not_allow_other_secrets(self) -> None:
        allowed = tracked_path_violations(
            ("tests/fixtures/audio/synthetic.wav",), self.policy
        )
        forbidden = tracked_path_violations(
            ("tests/fixtures/audio/private.key",), self.policy
        )
        self.assertEqual(allowed, ())
        self.assertTrue(any("private.key" in item for item in forbidden))

    def test_personal_absolute_path_in_config_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = root / "configs" / "data" / "bad.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'raw_path = "C:/Users/example/private/data"\n',
                encoding="utf-8",
            )

            violations = config_path_violations(root, self.policy)
            self.assertTrue(any("C:/Users/" in item for item in violations))

    def test_current_committed_configs_have_no_personal_paths(self) -> None:
        self.assertEqual(config_path_violations(PROJECT_ROOT, self.policy), ())

    def test_personal_absolute_path_in_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "data" / "manifests" / "bad.csv"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                "file_id,path\n001,C:/Users/example/private/audio.wav\n",
                encoding="utf-8",
            )

            violations = config_path_violations(root, self.policy)
            self.assertTrue(any("C:/Users/" in item for item in violations))


if __name__ == "__main__":
    unittest.main()
