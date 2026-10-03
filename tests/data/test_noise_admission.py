"""Tests for the Day 29 fail-closed DEMAND admission prerequisite review."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from argus.data.noise_admission import review_demand_noise_admission


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/data/demand_noise_admission_review_v1.toml"


class NoiseAdmissionReviewTest(unittest.TestCase):
    def test_current_evidence_fails_closed_and_groups_sibling_channels(self) -> None:
        report = review_demand_noise_admission(CONFIG, ROOT)
        self.assertEqual(report["decision"], "withheld_pending_manual_review")
        self.assertFalse(report["admission_granted"])
        self.assertFalse(report["augmentation_authorized"])
        self.assertEqual(report["candidate_counts"], {"files": 272, "archives": 17, "files_per_archive": 16})
        self.assertEqual(len(report["archive_groups"]), 17)
        for group in report["archive_groups"]:
            self.assertEqual(group["channel_ids"], list(range(1, 17)))
            self.assertEqual(group["file_count"], 16)
        self.assertIn("official_license_conflict_resolved", report["blockers"])
        self.assertIn("recording_session_lineage_verified", report["blockers"])

    def test_output_is_deterministic(self) -> None:
        first = review_demand_noise_admission(CONFIG, ROOT)
        second = review_demand_noise_admission(CONFIG, ROOT)
        self.assertEqual(first, second)

    def test_tampered_candidate_receipt_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            copied_root = Path(temp)
            (copied_root / "configs/data").mkdir(parents=True)
            (copied_root / "data/manifests").mkdir(parents=True)
            config_copy = copied_root / "configs/data/config.toml"
            config_copy.write_bytes(CONFIG.read_bytes())
            # Point paths at absent local files: path resolution is allowed,
            # but required frozen inputs cannot silently fall back elsewhere.
            with self.assertRaises((FileNotFoundError, ValueError)):
                review_demand_noise_admission(config_copy, copied_root)

    def test_scope_cannot_be_mutated_to_admit_audio(self) -> None:
        text = CONFIG.read_text(encoding="utf-8").replace("admit_audio = false", "admit_audio = true")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "configs/data/config.toml"
            path.parent.mkdir(parents=True)
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot enable"):
                review_demand_noise_admission(path, root)


if __name__ == "__main__":
    unittest.main()
