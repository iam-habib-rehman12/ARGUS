"""Day 27 governed DEMAND archive-acquisition tests."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.acquisition import inspect_zip  # noqa: E402
from argus.data.noise_acquisition import (  # noqa: E402
    archive_runtime_spec,
    extract_inspected_archive_safely,
    load_demand_acquisition_spec,
    verify_extracted_tree,
)


class DemandNoiseAcquisitionTest(unittest.TestCase):
    def _copy_governance_inputs(self, root: Path) -> Path:
        paths = (
            "configs/data/demand_noise_source_v1.toml",
            "configs/data/demand_noise_acquisition_v1.toml",
            "data/manifests/demand_noise_source_verification_v1.json",
        )
        for relative in paths:
            source = PROJECT_ROOT / relative
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        return root / "configs/data/demand_noise_acquisition_v1.toml"

    def test_reviewed_config_and_accepted_day26_inputs_are_exact(self) -> None:
        spec = load_demand_acquisition_spec(
            PROJECT_ROOT / "configs/data/demand_noise_acquisition_v1.toml",
            PROJECT_ROOT,
        )
        self.assertEqual(spec.transport, "curl")
        self.assertEqual(spec.parallel_archive_workers, 4)
        self.assertEqual(spec.segment_workers, 1)
        self.assertEqual(len(spec.source_spec.archives), 17)
        self.assertEqual(
            sum(item.published_size_bytes for item in spec.source_spec.archives),
            1_767_129_401,
        )
        self.assertEqual(spec.post_operation_reserve_bytes, 5_368_709_120)
        runtimes = tuple(
            archive_runtime_spec(spec, archive)
            for archive in spec.source_spec.archives
        )
        self.assertEqual(len({item.archive_path for item in runtimes}), 17)
        self.assertEqual(len({item.extraction_path for item in runtimes}), 17)
        self.assertTrue(
            all(
                item.extraction_path.parent == spec.extraction_root
                for item in runtimes
            )
        )

    def test_source_receipt_hash_drift_fails_before_acquisition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._copy_governance_inputs(root)
            receipt = root / "data/manifests/demand_noise_source_verification_v1.json"
            receipt.write_text(
                receipt.read_text(encoding="utf-8") + " ", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "source receipt SHA-256"):
                load_demand_acquisition_spec(config_path, root)

    def test_scope_or_transport_drift_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._copy_governance_inputs(root)
            text = config_path.read_text(encoding="utf-8")
            config_path.write_text(
                text.replace("decode_audio = false", "decode_audio = true"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "scope does not match"):
                load_demand_acquisition_spec(config_path, root)

    def test_safe_extraction_tree_replay_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "noise.zip"
            extraction_path = root / "extracted"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("scene/channel_01.wav", b"first-channel")
                archive.writestr("scene/channel_02.wav", b"second-channel")
            infos, inventory = inspect_zip(archive_path)
            self.assertTrue(
                extract_inspected_archive_safely(
                    archive_path,
                    extraction_path,
                    infos,
                    inventory,
                    reserve_bytes=0,
                )
            )
            first = verify_extracted_tree(extraction_path, infos, chunk_bytes=4)
            self.assertEqual(first.file_count, 2)
            self.assertEqual(first.total_bytes, 27)
            self.assertFalse(
                extract_inspected_archive_safely(
                    archive_path,
                    extraction_path,
                    infos,
                    inventory,
                    reserve_bytes=0,
                )
            )
            second = verify_extracted_tree(extraction_path, infos, chunk_bytes=3)
            self.assertEqual(first.tree_sha256, second.tree_sha256)
            (extraction_path / "scene/channel_01.wav").write_bytes(b"tampered-data")
            with self.assertRaisesRegex(ValueError, "CRC mismatch|size mismatch"):
                verify_extracted_tree(extraction_path, infos, chunk_bytes=4)


if __name__ == "__main__":
    unittest.main()
