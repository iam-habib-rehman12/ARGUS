"""Positive and deliberate-failure tests for the Day 5 audio audit."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.audio_audit import (  # noqa: E402
    generate_audio_audit,
    load_audio_audit_spec,
)
from argus.data.manifest import MANIFEST_COLUMNS  # noqa: E402


class AudioAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw_root = self.root / "data/raw/mimii_due/pump"
        self.manifest_path = (
            self.root / "data/manifests/source_recordings.csv"
        )
        self.manifest_metadata_path = (
            self.root / "data/manifests/source_recordings.meta.json"
        )
        self.config_path = (
            self.root / "configs/data/audio_audit.toml"
        )
        self.output_path = self.root / "data/manifests/audio_audit.csv"
        self.output_metadata_path = (
            self.root / "data/manifests/audio_audit.meta.json"
        )
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            """schema_version = 1
audit_id = "test-audio-audit-v1"
builder_id = "test-audio-auditor-v1"

[source]
manifest_csv_path = "data/manifests/source_recordings.csv"
manifest_metadata_path = "data/manifests/source_recordings.meta.json"
raw_root_path = "data/raw/mimii_due/pump"

[output]
csv_path = "data/manifests/audio_audit.csv"
metadata_path = "data/manifests/audio_audit.meta.json"

[integrity]
hash_algorithm = "sha256"
hash_chunk_bytes = 1024
require_manifest_size_match = true
require_manifest_sha256_match = true

[measurement]
decoder = "python-wave-pcm"
near_full_scale_fraction = 0.999
duration_decimal_places = 9
level_decimal_places = 9

[scope]
assign_experimental_split = false
perform_preprocessing = false
normalize_audio = false
resample_audio = false
mix_channels = false
train_model = false
""",
            encoding="utf-8",
            newline="",
        )

    def _write_wav(
        self, relative_path: str, samples: list[int], sample_rate: int = 8000
    ) -> Path:
        path = self.raw_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            writer.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return path

    def _manifest_row(
        self,
        relative_path: str,
        file_id: str,
        partition: str,
        domain: str,
        condition: str,
        expected_bytes: bytes | None = None,
    ) -> dict[str, str]:
        path = self.raw_root / relative_path
        payload = expected_bytes if expected_bytes is not None else path.read_bytes()
        return {
            "file_id": file_id,
            "dataset_config_id": "test-dataset-v1",
            "archive_sha256": "a" * 64,
            "relative_path": relative_path,
            "raw_filename": Path(relative_path).name,
            "file_size_bytes": str(len(payload)),
            "file_sha256": hashlib.sha256(payload).hexdigest(),
            "machine_type": "pump",
            "section": "00",
            "domain": domain,
            "provided_partition": partition,
            "task_role": "train" if partition == "train" else "test",
            "condition_label": condition,
            "filename_index": "0000",
            "attribute_text": "not_provided",
            "parser_status": "parsed_official_core",
            "parent_recording_lineage": "unknown",
        }

    def _write_manifest(self, rows: list[dict[str, str]]) -> None:
        ordered = sorted(rows, key=lambda row: row["relative_path"])
        stream = StringIO(newline="")
        writer = csv.DictWriter(
            stream, fieldnames=MANIFEST_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(ordered)
        csv_text = stream.getvalue()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            csv_text, encoding="utf-8", newline=""
        )
        metadata = {
            "schema_version": 1,
            "evidence_type": "recording_manifest_metadata",
            "manifest_id": "test-recordings-v1",
            "manifest": {
                "relative_path": "data/manifests/source_recordings.csv",
                "row_count": len(ordered),
                "sha256": hashlib.sha256(csv_text.encode("utf-8")).hexdigest(),
            },
        }
        self.manifest_metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="",
        )

    def _generate(self) -> dict[str, object]:
        spec = load_audio_audit_spec(self.config_path, self.root)
        return dict(
            generate_audio_audit(
                spec,
                self.root,
                self.config_path,
                created_at_utc="2026-08-20T00:00:00+00:00",
            )
        )

    def _read_output_rows(self) -> list[dict[str, str]]:
        with self.output_path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_pcm_measurements_scope_and_determinism(self) -> None:
        relative = "pump/train/recording.wav"
        self._write_wav(relative, [0, 1000, -1000, 32767])
        self._write_manifest(
            [
                self._manifest_row(
                    relative, "mddp-test-1", "train", "source", "normal"
                )
            ]
        )

        first = self._generate()
        first_csv = self.output_path.read_bytes()
        second = self._generate()
        row = self._read_output_rows()[0]

        self.assertEqual(first["overall_status"], "pass")
        self.assertEqual(first["audit"]["csv_sha256"], second["audit"]["csv_sha256"])
        self.assertEqual(first_csv, self.output_path.read_bytes())
        self.assertEqual(row["integrity_status"], "verified")
        self.assertEqual(row["decode_status"], "ok")
        self.assertEqual(row["pcm_subtype"], "PCM_S16LE")
        self.assertEqual(row["sample_rate_hz"], "8000")
        self.assertEqual(row["channel_count"], "1")
        self.assertEqual(row["frame_count"], "4")
        self.assertEqual(row["duration_seconds"], "0.000500000")
        self.assertEqual(row["peak_absolute"], "32767")
        self.assertEqual(row["digital_endpoint_hit"], "true")
        self.assertEqual(row["near_full_scale_candidate"], "true")
        self.assertFalse(first["scope_guard"]["experimental_split_created"])
        self.assertFalse(first["scope_guard"]["preprocessing_performed"])
        self.assertFalse(first["scope_guard"]["model_trained"])

    def test_equal_observed_bytes_form_cross_boundary_duplicate_group(self) -> None:
        first_relative = "pump/source_test/first.wav"
        second_relative = "pump/target_test/second.wav"
        first_path = self._write_wav(first_relative, [1, -1, 2, -2])
        second_path = self.raw_root / second_relative
        second_path.parent.mkdir(parents=True, exist_ok=True)
        second_path.write_bytes(first_path.read_bytes())
        self._write_manifest(
            [
                self._manifest_row(
                    first_relative,
                    "mddp-test-1",
                    "source_test",
                    "source",
                    "normal",
                ),
                self._manifest_row(
                    second_relative,
                    "mddp-test-2",
                    "target_test",
                    "target",
                    "anomaly",
                ),
            ]
        )

        metadata = self._generate()
        rows = self._read_output_rows()

        self.assertEqual(
            metadata["exact_duplicate_summary"]["exact_duplicate_group_count"], 1
        )
        self.assertEqual(
            metadata["exact_duplicate_summary"]["files_in_exact_duplicate_groups"],
            2,
        )
        for row in rows:
            self.assertEqual(row["is_exact_duplicate"], "true")
            self.assertEqual(row["exact_duplicate_group_size"], "2")
            self.assertEqual(row["duplicate_cross_partition"], "true")
            self.assertEqual(row["duplicate_cross_domain"], "true")
            self.assertEqual(row["duplicate_cross_condition"], "true")

    def test_unreadable_file_is_preserved_with_unknown_measurements(self) -> None:
        relative = "pump/source_test/corrupt.wav"
        path = self.raw_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a RIFF WAVE file")
        self._write_manifest(
            [
                self._manifest_row(
                    relative,
                    "mddp-corrupt",
                    "source_test",
                    "source",
                    "anomaly",
                )
            ]
        )

        metadata = self._generate()
        row = self._read_output_rows()[0]

        self.assertEqual(metadata["overall_status"], "attention_required")
        self.assertEqual(row["integrity_status"], "verified")
        self.assertEqual(row["decode_status"], "unreadable")
        self.assertEqual(row["error_code"], "not_riff_wave")
        self.assertEqual(row["sample_rate_hz"], "unknown")

    def test_missing_file_is_preserved_without_invented_hash_or_audio(self) -> None:
        relative = "pump/source_test/missing.wav"
        self._write_manifest(
            [
                self._manifest_row(
                    relative,
                    "mddp-missing",
                    "source_test",
                    "source",
                    "normal",
                    expected_bytes=b"expected but absent",
                )
            ]
        )

        metadata = self._generate()
        row = self._read_output_rows()[0]

        self.assertEqual(metadata["overall_status"], "attention_required")
        self.assertEqual(row["integrity_status"], "missing")
        self.assertEqual(row["observed_file_sha256"], "unknown")
        self.assertEqual(row["decode_status"], "not_attempted")
        self.assertEqual(row["frame_count"], "unknown")

    def test_altered_source_manifest_fails_before_publication(self) -> None:
        relative = "pump/train/recording.wav"
        self._write_wav(relative, [0, 1, -1])
        self._write_manifest(
            [
                self._manifest_row(
                    relative, "mddp-test-1", "train", "source", "normal"
                )
            ]
        )
        self.manifest_path.write_text(
            self.manifest_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
            newline="",
        )

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self._generate()
        self.assertFalse(self.output_path.exists())
        self.assertFalse(self.output_metadata_path.exists())

    def test_configuration_cannot_enable_split_or_preprocessing(self) -> None:
        text = self.config_path.read_text(encoding="utf-8")
        self.config_path.write_text(
            text.replace(
                "assign_experimental_split = false",
                "assign_experimental_split = true",
            ),
            encoding="utf-8",
            newline="",
        )
        with self.assertRaisesRegex(ValueError, "scope violation"):
            load_audio_audit_spec(self.config_path, self.root)


if __name__ == "__main__":
    unittest.main()
