"""Tests for the Day 26 official DEMAND noise-source verification gate."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from argus.data.noise_source import (
    load_demand_noise_source_spec,
    verify_official_record,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT_ROOT / "configs/data/demand_noise_source_v1.toml"


def official_fixture() -> dict[str, object]:
    spec = load_demand_noise_source_spec(CONFIG, PROJECT_ROOT)
    files: list[dict[str, object]] = [
        {
            "key": spec.documentation_name,
            "size": spec.documentation_size,
            "checksum": f"md5:{spec.documentation_md5}",
            "links": {"self": spec.documentation_url},
        }
    ]
    files.extend(
        {
            "key": archive.name,
            "size": archive.published_size_bytes,
            "checksum": f"md5:{archive.expected_checksum}",
            "links": {"self": archive.url},
        }
        for archive in spec.archives
    )
    remainder = spec.api_total_bytes - sum(int(row["size"]) for row in files)
    files.append(
        {
            "key": "SCAFE_48k.zip",
            "size": remainder,
            "checksum": "md5:" + "0" * 32,
            "links": {"self": "https://example.invalid/SCAFE_48k.zip"},
        }
    )
    for index in range(18):
        files.append(
            {
                "key": f"OTHER_{index:02d}.zip",
                "size": 0,
                "checksum": "md5:" + "0" * 32,
                "links": {"self": f"https://example.invalid/OTHER_{index:02d}.zip"},
            }
        )
    return {
        "id": 1227121,
        "doi": spec.doi,
        "conceptdoi": spec.concept_doi,
        "metadata": {
            "title": spec.dataset_name,
            "version": spec.version,
            "publication_date": spec.publication_date,
            "creators": [{"name": value} for value in spec.creators],
            "license": {"id": spec.api_license_id},
            "description": (
                "A database of 16-channel environmental noise recordings. "
                "This version provides 15 recordings. All recordings are available "
                "at both 48 kHz and 16 kHz sampling rates. "
                "Creative Commons Attribution-ShareAlike 3.0 Unported License."
            ),
        },
        "files": files,
    }


class DemandNoiseSourceTest(unittest.TestCase):
    def test_reviewed_configuration_selection_and_scope_are_exact(self) -> None:
        spec = load_demand_noise_source_spec(CONFIG, PROJECT_ROOT)
        self.assertEqual(spec.doi, "10.5281/zenodo.1227121")
        self.assertEqual(spec.version, "1.0")
        self.assertEqual(spec.prose_license_spdx, "CC-BY-SA-3.0")
        self.assertEqual(spec.api_license_id, "cc-by-4.0")
        self.assertEqual(spec.selected_archive_count, 17)
        self.assertEqual(spec.selected_archive_total_bytes, 1_767_129_401)
        self.assertEqual(len(spec.archives), 17)
        self.assertTrue(all(archive.name.endswith("_16k.zip") for archive in spec.archives))
        text = CONFIG.read_text(encoding="utf-8")
        for old, new in (
            ("download_noise_archives = false", "download_noise_archives = true"),
            ("augment_real_audio = false", "augment_real_audio = true"),
            ("access_final_target_test = false", "access_final_target_test = true"),
            ("redistribution_authorized = false", "redistribution_authorized = true"),
            ("selected_archive_count = 17", "selected_archive_count = 16"),
        ):
            with self.subTest(replacement=new), tempfile.TemporaryDirectory(
                dir=PROJECT_ROOT
            ) as temp:
                altered = Path(temp) / "altered.toml"
                altered.write_text(text.replace(old, new), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_demand_noise_source_spec(altered, PROJECT_ROOT)

    def test_official_payload_verifies_all_current_16k_objects(self) -> None:
        spec = load_demand_noise_source_spec(CONFIG, PROJECT_ROOT)
        payload = official_fixture()
        first = verify_official_record(spec, payload)
        payload["files"] = list(reversed(payload["files"]))
        second = verify_official_record(spec, payload)
        self.assertEqual(first, second)
        self.assertEqual(first["selected_archive_count"], 17)
        self.assertEqual(first["selected_archive_total_bytes"], 1_767_129_401)
        self.assertEqual(len(first["canonical"]["selected_archives"]), 17)
        self.assertEqual(len(first["canonical_sha256"]), 64)

    def test_record_license_description_and_inventory_drift_fail_closed(self) -> None:
        spec = load_demand_noise_source_spec(CONFIG, PROJECT_ROOT)
        mutations = []
        record = official_fixture()
        record["doi"] = "10.5281/zenodo.unknown"
        mutations.append(record)
        license_drift = official_fixture()
        license_drift["metadata"]["license"]["id"] = "cc0-1.0"
        mutations.append(license_drift)
        prose_drift = official_fixture()
        prose_drift["metadata"]["description"] = "description unavailable"
        mutations.append(prose_drift)
        file_drift = official_fixture()
        file_drift["files"][1]["size"] += 1
        file_drift["files"][-1]["size"] -= 1
        mutations.append(file_drift)
        checksum_drift = official_fixture()
        checksum_drift["files"][1]["checksum"] = "md5:" + "f" * 32
        mutations.append(checksum_drift)
        extra_16k = official_fixture()
        extra_16k["files"][-1]["key"] = "EXTRA_16k.zip"
        mutations.append(extra_16k)
        for index, payload in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    verify_official_record(spec, payload)

    def test_missing_duplicate_or_invalid_config_archive_fails_closed(self) -> None:
        text = CONFIG.read_text(encoding="utf-8")
        first_block = text.split("[[archives]]", 2)[1]
        first_block = "[[archives]]" + first_block
        duplicate = text + "\n" + first_block
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temp:
            altered = Path(temp) / "duplicate.toml"
            altered.write_text(duplicate, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_demand_noise_source_spec(altered, PROJECT_ROOT)


if __name__ == "__main__":
    unittest.main()
