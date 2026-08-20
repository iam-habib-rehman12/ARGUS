"""Day 4 recording-manifest identity, parsing, and coverage tests."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.manifest import (  # noqa: E402
    MANIFEST_COLUMNS,
    ManifestSpec,
    build_manifest_row,
    build_manifest_rows,
    generate_manifest,
    load_manifest_spec,
    parse_filename,
    serialize_manifest_csv,
    sha256_text_lf,
    validate_manifest_rows,
)


OFFICIAL_PATTERN = (
    r"^section_(?P<section>[0-9]{2})_"
    r"(?P<domain>source|target)_"
    r"(?P<task_role>train|test)_"
    r"(?P<condition_label>normal|anomaly)_"
    r"(?P<filename_index>[0-9]{4})"
    r"(?:_(?P<attribute_text>.*))?\.wav$"
)


class ManifestTest(unittest.TestCase):
    """Reject ambiguous lineage and preserve the Day 4 scope boundary."""

    def _spec(self, root: Path, archive_sha256: str = "a" * 64) -> ManifestSpec:
        return ManifestSpec(
            manifest_id="fixture-recordings-v1",
            builder_id="fixture-builder-v1",
            dataset_config_id="fixture-dataset-v1",
            dataset_name="Fixture",
            machine_type="pump",
            official_record_url="https://example.test/record",
            doi="unknown",
            license="test-only",
            acquisition_receipt_path=root / "receipt.json",
            raw_root_path=root / "raw",
            archive_relative_path="data/raw/archive.zip",
            archive_sha256=archive_sha256,
            csv_path=root / "manifest.csv",
            metadata_path=root / "manifest.meta.json",
            filename_pattern=OFFICIAL_PATTERN,
            allowed_sections=("00", "01", "02"),
            allowed_partitions=("train", "source_test", "target_test"),
            require_training_attribute_text=True,
            forbid_test_attribute_text=True,
            hash_chunk_bytes=3,
            task_page_url="https://example.test/task",
            baseline_repository_url="https://example.test/baseline",
            semantics_notes="fixture",
        )

    def _write_audio(
        self, spec: ManifestSpec, relative_path: str, payload: bytes
    ) -> Path:
        path = spec.raw_root_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def _write_receipt(
        self, spec: ManifestSpec, file_count: int, total_bytes: int
    ) -> None:
        payload = {
            "schema_version": 1,
            "evidence_type": "dataset_acquisition_receipt",
            "config_id": spec.dataset_config_id,
            "archive": {
                "relative_path": spec.archive_relative_path,
                "size_bytes": 123,
                "md5": "b" * 32,
                "sha256": spec.archive_sha256,
            },
            "extraction": {
                "extracted_file_count": file_count,
                "extracted_total_bytes": total_bytes,
            },
        }
        spec.acquisition_receipt_path.write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_project_configuration_loads_official_scope(self) -> None:
        spec = load_manifest_spec(
            PROJECT_ROOT / "configs/data/mimii_due_pump_manifest.toml",
            PROJECT_ROOT,
        )
        self.assertEqual(spec.machine_type, "pump")
        self.assertEqual(spec.allowed_sections, ("00", "01", "02"))
        self.assertEqual(
            set(spec.allowed_partitions), {"train", "source_test", "target_test"}
        )
        self.assertEqual(
            spec.archive_sha256,
            "2f542dbd32e4ee046a73255e7783c40c7cdf6dc7db0af39505db0c1543367177",
        )

    def test_training_filename_keeps_attribute_text_uninterpreted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spec = self._spec(Path(directory))
            parsed = parse_filename(
                "section_00_source_train_normal_0000_"
                "serial_no_000_water.wav",
                spec,
            )
        self.assertEqual(parsed.section, "00")
        self.assertEqual(parsed.domain, "source")
        self.assertEqual(parsed.task_role, "train")
        self.assertEqual(parsed.condition_label, "normal")
        self.assertEqual(parsed.filename_index, "0000")
        self.assertEqual(parsed.attribute_text, "serial_no_000_water")

    def test_test_filename_marks_attribute_as_not_provided(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spec = self._spec(Path(directory))
            parsed = parse_filename(
                "section_02_target_test_anomaly_0099.wav", spec
            )
        self.assertEqual(parsed.attribute_text, "not_provided")

    def test_malformed_or_unregistered_filenames_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spec = self._spec(Path(directory))
            invalid = (
                "section_03_source_test_normal_0000.wav",
                "section_00_source_train_anomaly_0000_serial_no_001.wav",
                "section_00_source_train_normal_0000.wav",
                "section_00_source_test_normal_0000_unexpected.wav",
                "convenient_guess.wav",
            )
            for filename in invalid:
                with self.subTest(filename=filename):
                    with self.assertRaises(ValueError):
                        parse_filename(filename, spec)

    def test_row_has_separate_path_identity_and_content_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            path = self._write_audio(
                spec,
                "pump/source_test/section_00_source_test_normal_0000.wav",
                b"audio-like fixture bytes",
            )
            row = build_manifest_row(path, spec)

        expected_id_input = (
            "fixture-dataset-v1\0pump/source_test/"
            "section_00_source_test_normal_0000.wav"
        ).encode("utf-8")
        self.assertEqual(
            row.file_id,
            "mddp-" + hashlib.sha256(expected_id_input).hexdigest(),
        )
        self.assertEqual(
            row.file_sha256,
            hashlib.sha256(b"audio-like fixture bytes").hexdigest(),
        )
        self.assertNotIn(str(Path(directory)), row.relative_path)
        self.assertEqual(row.parent_recording_lineage, "unknown")

    def test_partition_and_filename_domain_must_agree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            path = self._write_audio(
                spec,
                "pump/source_test/section_00_target_test_normal_0000.wav",
                b"fixture",
            )
            with self.assertRaisesRegex(ValueError, "domain mismatch"):
                build_manifest_row(path, spec)

    def test_same_content_is_allowed_but_file_ids_remain_unique(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            payload = b"same content does not prove same recording session"
            first = self._write_audio(
                spec,
                "pump/source_test/section_00_source_test_normal_0000.wav",
                payload,
            )
            second = self._write_audio(
                spec,
                "pump/target_test/section_00_target_test_normal_0000.wav",
                payload,
            )
            rows = (build_manifest_row(first, spec), build_manifest_row(second, spec))
            self._write_receipt(spec, file_count=2, total_bytes=2 * len(payload))
            receipt = json.loads(
                spec.acquisition_receipt_path.read_text(encoding="utf-8")
            )
            validated = validate_manifest_rows(rows, spec, receipt)

        self.assertEqual(validated[0].file_sha256, validated[1].file_sha256)
        self.assertNotEqual(validated[0].file_id, validated[1].file_id)

    def test_manifest_csv_serialization_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            path = self._write_audio(
                spec,
                "pump/target_test/section_01_target_test_anomaly_0001.wav",
                b"fixture",
            )
            row = build_manifest_row(path, spec)
            first = serialize_manifest_csv((row,))
            second = serialize_manifest_csv((row,))

        self.assertEqual(first, second)
        self.assertTrue(first.startswith(",".join(MANIFEST_COLUMNS) + "\n"))
        self.assertNotIn("\r\n", first)

    def test_text_provenance_hash_is_cross_platform_stable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lf = root / "lf.txt"
            crlf = root / "crlf.txt"
            lf.write_bytes(b"line one\nline two\n")
            crlf.write_bytes(b"line one\r\nline two\r\n")
            self.assertEqual(sha256_text_lf(lf), sha256_text_lf(crlf))

    def test_receipt_count_and_byte_mismatches_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            path = self._write_audio(
                spec,
                "pump/source_test/section_00_source_test_normal_0000.wav",
                b"fixture",
            )
            row = build_manifest_row(path, spec)
            bad_count = {
                "extraction": {
                    "extracted_file_count": 2,
                    "extracted_total_bytes": len(b"fixture"),
                }
            }
            with self.assertRaisesRegex(ValueError, "row-count mismatch"):
                validate_manifest_rows((row,), spec, bad_count)
            bad_bytes = {
                "extraction": {
                    "extracted_file_count": 1,
                    "extracted_total_bytes": 999,
                }
            }
            with self.assertRaisesRegex(ValueError, "byte-total mismatch"):
                validate_manifest_rows((row,), spec, bad_bytes)

    def test_end_to_end_metadata_is_portable_and_scope_limited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            files = (
                (
                    "pump/train/section_00_source_train_normal_0000_"
                    "serial_no_000_water.wav",
                    b"train",
                ),
                (
                    "pump/source_test/section_00_source_test_anomaly_0000.wav",
                    b"source test",
                ),
                (
                    "pump/target_test/section_00_target_test_normal_0000.wav",
                    b"target test",
                ),
            )
            for relative_path, payload in files:
                self._write_audio(spec, relative_path, payload)
            total_bytes = sum(len(payload) for _, payload in files)
            self._write_receipt(spec, file_count=3, total_bytes=total_bytes)
            config_path = root / "config.toml"
            config_path.write_text("fixture = true\n", encoding="utf-8")
            builder_path = root / "src/argus/data/manifest.py"
            builder_path.parent.mkdir(parents=True)
            builder_path.write_text("# fixture builder\n", encoding="utf-8")

            with patch("argus.data.manifest.__file__", str(builder_path)):
                metadata = generate_manifest(
                    spec,
                    root,
                    config_path,
                    created_at_utc="2026-08-18T00:00:00+00:00",
                )

            serialized = spec.metadata_path.read_text(encoding="utf-8")
            rows = build_manifest_rows(spec)

        self.assertEqual(metadata["manifest"]["row_count"], 3)
        self.assertEqual(metadata["manifest"]["total_file_bytes"], total_bytes)
        self.assertEqual(len(rows), 3)
        self.assertNotIn(str(root), serialized)
        self.assertEqual(
            metadata["builder"]["text_hash_normalization"],
            "UTF-8 text with CRLF and CR normalized to LF",
        )
        self.assertEqual(
            metadata["scope_guard"],
            {
                "audio_decoded": False,
                "audio_metadata_audited": False,
                "duplicate_groups_assigned": False,
                "split_created": False,
                "preprocessing_performed": False,
                "model_trained": False,
            },
        )

    def test_archive_lineage_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = self._spec(root)
            wrong = replace(spec, archive_sha256="c" * 64)
            self._write_receipt(spec, file_count=0, total_bytes=0)
            config_path = root / "config.toml"
            config_path.write_text("fixture = true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "archive SHA-256"):
                generate_manifest(wrong, root, config_path)


if __name__ == "__main__":
    unittest.main()
