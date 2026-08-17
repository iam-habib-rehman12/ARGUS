"""Day 1 repository and governance smoke tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pumpguard  # noqa: E402  (src path is established above)


class RepositorySmokeTest(unittest.TestCase):
    """Check that the Day 1 evidence contract is present and importable."""

    def test_package_imports(self) -> None:
        self.assertEqual(pumpguard.__version__, "0.1.0")

    def test_required_day_one_files_exist(self) -> None:
        required_paths = (
            "README.md",
            "LICENSE",
            "THIRD_PARTY_DATA.md",
            "pyproject.toml",
            "requirements.txt",
            "requirements-lock.txt",
            "configs/data/mimii_due_pump.yaml",
            "docs/project_charter.md",
            "docs/research_questions.md",
            "docs/source_registry.md",
            "docs/experiment_template.md",
            "docs/decisions/ADR-001-dataset-first.md",
            "docs/decisions/ADR-002-no-dashboard-in-month-one.md",
            "docs/decisions/ADR-003-separate-dg-and-adaptation.md",
        )

        missing = [
            relative_path
            for relative_path in required_paths
            if not (PROJECT_ROOT / relative_path).is_file()
        ]
        self.assertEqual(missing, [], f"Missing Day 1 files: {missing}")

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

    def test_unknown_dataset_properties_are_not_prepopulated(self) -> None:
        data_config = (
            PROJECT_ROOT / "configs/data/mimii_due_pump.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn("sample_rate_hz: null", data_config)
        self.assertIn("expected_file_count: null", data_config)
        self.assertIn("parent_recording_id_available: null", data_config)


if __name__ == "__main__":
    unittest.main()
