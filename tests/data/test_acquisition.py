"""Day 3 acquisition integrity and safe-extraction tests."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path
from zipfile import ZipFile, ZipInfo


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.acquisition import (  # noqa: E402
    ArchiveSpec,
    download_archive,
    exclusive_acquisition_lock,
    extract_archive_safely,
    hash_file,
    inspect_zip,
    load_archive_spec,
    segment_ranges,
    verify_archive,
)


class FakeHttpResponse(io.BytesIO):
    """Minimal urllib response used to test atomic and resumed downloads."""

    def __init__(self, payload: bytes, status: int, headers: dict[str, str]):
        super().__init__(payload)
        self.status = status
        self.headers = headers

    def geturl(self) -> str:
        return "https://example.invalid/final/archive.zip"


class AcquisitionTest(unittest.TestCase):
    def _archive_spec(self, root: Path, payload: bytes) -> ArchiveSpec:
        return ArchiveSpec(
            config_id="test",
            dataset_name="test",
            machine_type="pump",
            official_record_url="https://example.invalid/record",
            doi="test-doi",
            license="test-license",
            archive_name="archive.zip",
            archive_source_record_url="https://example.invalid/source-record",
            url="https://example.invalid/archive.zip",
            expected_size_bytes=len(payload),
            expected_md5=hashlib.md5(payload).hexdigest(),
            archive_path=root / "data" / "raw" / "archive.zip",
            extraction_path=root / "data" / "raw" / "pump",
            receipt_path=root / "receipt.json",
            transport="python",
            chunk_bytes=3,
            progress_bytes=1024,
            segment_bytes=8,
            parallel_workers=2,
            timeout_seconds=5,
            low_speed_seconds=2,
            low_speed_bytes_per_second=1024,
            minimum_free_bytes=0,
            user_agent="test",
        )

    def test_official_configuration_loads_without_guessed_properties(
        self,
    ) -> None:
        spec = load_archive_spec(
            PROJECT_ROOT / "configs/data/mimii_due_pump.toml", PROJECT_ROOT
        )
        self.assertEqual(spec.archive_name, "dev_data_pump.zip")
        self.assertEqual(
            spec.archive_source_record_url,
            "https://zenodo.org/records/4562016",
        )
        self.assertEqual(spec.expected_size_bytes, 1077021452)
        self.assertEqual(spec.segment_bytes, 1048576)
        self.assertEqual(spec.parallel_workers, 16)
        self.assertEqual(spec.low_speed_seconds, 30)
        self.assertEqual(spec.low_speed_bytes_per_second, 8192)
        self.assertEqual(spec.expected_md5, "8c7090f0974336404070315a1e1445f4")
        self.assertTrue(spec.url.startswith("https://zenodo.org/"))

    def test_hash_file_calculates_md5_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "payload.bin"
            payload = b"argus-day-3"
            path.write_bytes(payload)
            checksums = hash_file(path, chunk_bytes=3)
        self.assertEqual(checksums.size_bytes, len(payload))
        self.assertEqual(checksums.md5, hashlib.md5(payload).hexdigest())
        self.assertEqual(checksums.sha256, hashlib.sha256(payload).hexdigest())

    def test_segment_ranges_cover_every_byte_once(self) -> None:
        ranges = segment_ranges(total_bytes=21, segment_bytes=8)
        self.assertEqual(ranges, ((0, 7), (8, 15), (16, 20)))
        covered = [byte for start, end in ranges for byte in range(start, end + 1)]
        self.assertEqual(covered, list(range(21)))

    def test_checksum_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "archive.zip"
            path.write_bytes(b"not the registered archive")
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                verify_archive(path, "0" * 32)

    def test_published_size_mismatch_is_rejected_before_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "archive.zip"
            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                verify_archive(
                    path,
                    hashlib.md5(b"short").hexdigest(),
                    expected_size_bytes=100,
                )

    def test_acquisition_lock_rejects_a_second_writer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "archive.zip"
            with exclusive_acquisition_lock(archive_path) as lock_path:
                self.assertTrue(lock_path.is_file())
                with self.assertRaisesRegex(RuntimeError, "lock already exists"):
                    with exclusive_acquisition_lock(archive_path):
                        self.fail("a second writer acquired the same lock")
            self.assertFalse(lock_path.exists())

    def test_acquisition_lock_is_removed_after_handled_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "archive.zip"
            with self.assertRaisesRegex(ValueError, "simulated failure"):
                with exclusive_acquisition_lock(archive_path) as lock_path:
                    raise ValueError("simulated failure")
            self.assertFalse(lock_path.exists())

    def test_download_is_verified_and_atomically_accepted(self) -> None:
        payload = b"complete archive payload"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)
            response = FakeHttpResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )
            with patch("argus.data.acquisition.urlopen", return_value=response):
                evidence = download_archive(spec)

            self.assertEqual(spec.archive_path.read_bytes(), payload)
            self.assertFalse(
                spec.archive_path.with_name("archive.zip.part").exists()
            )
            self.assertEqual(evidence.downloaded_bytes, len(payload))

    def test_download_resumes_when_server_honors_range(self) -> None:
        payload = b"resumable archive payload"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)
            partial = spec.archive_path.with_name("archive.zip.part")
            partial.parent.mkdir(parents=True)
            resume_from = 7
            partial.write_bytes(payload[:resume_from])
            response = FakeHttpResponse(
                payload[resume_from:],
                status=206,
                headers={
                    "Content-Length": str(len(payload) - resume_from),
                    "Content-Range": (
                        f"bytes {resume_from}-{len(payload) - 1}/{len(payload)}"
                    ),
                },
            )
            with patch(
                "argus.data.acquisition.urlopen", return_value=response
            ) as mocked:
                evidence = download_archive(spec)

            request = mocked.call_args.args[0]
            self.assertEqual(request.get_header("Range"), f"bytes={resume_from}-")
            self.assertEqual(spec.archive_path.read_bytes(), payload)
            self.assertEqual(evidence.resumed_from_bytes, resume_from)

    def test_partial_is_restarted_when_server_ignores_range(self) -> None:
        payload = b"full response after ignored range"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)
            partial = spec.archive_path.with_name("archive.zip.part")
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"incorrect partial")
            response = FakeHttpResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )
            with patch("argus.data.acquisition.urlopen", return_value=response):
                evidence = download_archive(spec)

            self.assertEqual(spec.archive_path.read_bytes(), payload)
            self.assertEqual(evidence.resumed_from_bytes, 0)

    @unittest.skipUnless(sys.platform == "win32", "BITS is Windows-only")
    def test_bits_download_uses_same_integrity_and_atomic_acceptance(self) -> None:
        payload = b"complete bits archive payload"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)

            def fake_run(command, **kwargs):
                destination = Path(kwargs["env"]["ARGUS_BITS_DESTINATION"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        {"bytes": len(payload), "final_url": spec.url}
                    ),
                    stderr="",
                )

            with patch(
                "argus.data.acquisition.subprocess.run", side_effect=fake_run
            ):
                evidence = download_archive(spec, transport="bits")

            self.assertEqual(spec.archive_path.read_bytes(), payload)
            self.assertEqual(evidence.transport, "windows-bits")
            self.assertFalse(
                spec.archive_path.with_name("archive.zip.part").exists()
            )

    @unittest.skipUnless(sys.platform == "win32", "BITS is Windows-only")
    def test_bits_refuses_an_unreviewed_existing_partial(self) -> None:
        payload = b"expected payload"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)
            partial = spec.archive_path.with_name("archive.zip.part")
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"unreviewed")
            with self.assertRaisesRegex(FileExistsError, "clean destination"):
                download_archive(spec, transport="bits")

    def test_segmented_curl_assembles_exact_ranges_then_verifies(self) -> None:
        payload = b"segmented archive payload"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)
            curl_outputs: list[Path] = []

            def fake_run(command, **kwargs):
                range_value = command[command.index("--range") + 1]
                start_text, end_text = range_value.split("-", maxsplit=1)
                start, end = int(start_text), int(end_text)
                destination = Path(command[command.index("--output") + 1])
                curl_outputs.append(destination)
                destination.write_bytes(payload[start : end + 1])
                return SimpleNamespace(returncode=0, stderr="")

            with patch(
                "argus.data.acquisition.subprocess.run", side_effect=fake_run
            ), patch("argus.data.acquisition.shutil.which", return_value="curl.exe"):
                evidence = download_archive(spec, transport="curl-segmented")

            self.assertEqual(spec.archive_path.read_bytes(), payload)
            self.assertEqual(evidence.transport, "curl-segmented")
            self.assertEqual(len(curl_outputs), len(set(curl_outputs)))
            self.assertTrue(
                all(".downloading-" in path.name for path in curl_outputs)
            )
            self.assertFalse(
                spec.archive_path.with_name("archive.zip.segments").exists()
            )

    def test_segmented_curl_never_publishes_a_short_segment(self) -> None:
        payload = b"segment integrity gate"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = self._archive_spec(root, payload)

            def fake_short_run(command, **kwargs):
                destination = Path(command[command.index("--output") + 1])
                destination.write_bytes(b"x")
                return SimpleNamespace(returncode=0, stderr="")

            with patch(
                "argus.data.acquisition.subprocess.run",
                side_effect=fake_short_run,
            ), patch("argus.data.acquisition.shutil.which", return_value="curl.exe"):
                with self.assertRaisesRegex(RuntimeError, "range requests failed"):
                    download_archive(spec, transport="curl-segmented")

            self.assertFalse(spec.archive_path.exists())
            canonical_segments = list(
                spec.archive_path.with_name("archive.zip.segments").glob(
                    "segment-*.bin"
                )
            )
            self.assertEqual(canonical_segments, [])

    def test_parent_traversal_member_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "unsafe.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.wav", b"unsafe")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP member"):
                inspect_zip(archive_path)

    def test_windows_absolute_member_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "unsafe.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("C:/escape.wav", b"unsafe")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP member"):
                inspect_zip(archive_path)

    def test_symbolic_link_member_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "unsafe.zip"
            link = ZipInfo("link.wav")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(link, "target.wav")
            with self.assertRaisesRegex(ValueError, "symbolic links"):
                inspect_zip(archive_path)

    def test_case_colliding_members_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "collision.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("Pump/File.wav", b"one")
                archive.writestr("pump/file.wav", b"two")
            with self.assertRaisesRegex(ValueError, "case-colliding"):
                inspect_zip(archive_path)

    def test_safe_archive_extracts_and_inventory_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "safe.zip"
            destination = root / "raw" / "pump"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("pump/train/normal_00.wav", b"normal")
                archive.writestr("pump/test/anomaly_00.wav", b"anomaly")

            inventory = extract_archive_safely(
                archive_path, destination, minimum_free_bytes=0
            )

            self.assertEqual(inventory.archive_file_count, 2)
            self.assertEqual(inventory.extracted_file_count, 2)
            self.assertEqual(inventory.extracted_total_bytes, 13)
            self.assertEqual(inventory.top_level_entries, ("pump",))
            self.assertEqual(inventory.suffix_counts, {".wav": 2})

    def test_existing_extraction_destination_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "safe.zip"
            destination = root / "pump"
            destination.mkdir()
            marker = destination / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("pump/file.wav", b"audio")

            with self.assertRaisesRegex(FileExistsError, "refusing overwrite"):
                extract_archive_safely(
                    archive_path, destination, minimum_free_bytes=0
                )
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
