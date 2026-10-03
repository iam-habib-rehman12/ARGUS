"""Synthetic fail-closed and identity tests for the Day 28 noise audio audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
import wave


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.demand_noise_audio_audit import (  # noqa: E402
    CandidateAudioFile,
    DemandNoiseAudioAuditSpec,
    _assign_duplicate_groups,
    _audit_candidate,
    _file_identity,
    _observe_extraction_tree,
    _serialize_csv,
    load_demand_noise_audio_audit_spec,
)


class DemandNoiseAudioAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw_root = self.root / "data/raw/noise/demand/extracted"
        self.raw_root.mkdir(parents=True)
        self.spec = DemandNoiseAudioAuditSpec(
            audit_id="test-demand-audio-audit-v1",
            builder_id="test-demand-auditor-v1",
            evidence_date="2026-10-01",
            repository_root=self.root,
            acquisition_config_path=self.root / "configs/acquisition.toml",
            acquisition_config_sha256="a" * 64,
            acquisition_receipt_path=self.root / "data/receipt.json",
            acquisition_receipt_sha256="b" * 64,
            required_acquisition_run_status="accepted_committed_builder_rerun",
            raw_root_path=self.raw_root,
            expected_archive_count=1,
            expected_file_count=1,
            expected_total_file_bytes=0,
            output_csv_path=self.root / "data/manifests/audit.csv",
            output_metadata_path=self.root / "data/manifests/audit.json",
            hash_chunk_bytes=1024,
            decoder="python-wave-pcm",
            near_full_scale_fraction=0.999,
            duration_decimal_places=9,
            level_decimal_places=9,
        )

    def _write_wav(self, relative: str, samples: list[tuple[int, int]]) -> Path:
        path = self.raw_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(
                b"".join(struct.pack("<hh", left, right) for left, right in samples)
            )
        return path

    def _candidate(self, path: Path, archive: str = "TEST_16k.zip") -> CandidateAudioFile:
        size, crc32, digest = _file_identity(path, self.spec.hash_chunk_bytes)
        relative = path.relative_to(self.root).as_posix()
        return CandidateAudioFile(
            file_id=f"test:{archive}:{path.name}",
            source_version="test",
            archive_name=archive,
            archive_relative_path=f"data/raw/noise/demand/archives/{archive}",
            archive_sha256="a" * 64,
            archive_member_path=path.name,
            relative_path=relative,
            expected_size_bytes=size,
            expected_crc32=crc32,
            expected_file_sha256=digest,
        )

    def test_reviewed_day28_configuration_and_upstream_hashes_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in (
                "configs/data/demand_noise_audio_audit_v1.toml",
                "configs/data/demand_noise_acquisition_v1.toml",
                "data/manifests/demand_noise_acquisition_v1.json",
            ):
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT_ROOT / relative, destination)
            spec = load_demand_noise_audio_audit_spec(
                root / "configs/data/demand_noise_audio_audit_v1.toml", root
            )
            self.assertEqual(spec.expected_archive_count, 17)
            self.assertEqual(spec.expected_file_count, 272)
            self.assertEqual(spec.expected_total_file_bytes, 2_611_246_784)

    def test_configuration_cannot_open_augmentation_or_model_scope(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in (
                "configs/data/demand_noise_audio_audit_v1.toml",
                "configs/data/demand_noise_acquisition_v1.toml",
                "data/manifests/demand_noise_acquisition_v1.json",
            ):
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT_ROOT / relative, destination)
            config = root / "configs/data/demand_noise_audio_audit_v1.toml"
            text = config.read_text(encoding="utf-8")
            config.write_text(
                text.replace(
                    "admit_audio_for_augmentation = false",
                    "admit_audio_for_augmentation = true",
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "scope differs"):
                load_demand_noise_audio_audit_spec(config, root)

    def test_changed_day27_receipt_fails_its_pinned_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in (
                "configs/data/demand_noise_audio_audit_v1.toml",
                "configs/data/demand_noise_acquisition_v1.toml",
                "data/manifests/demand_noise_acquisition_v1.json",
            ):
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT_ROOT / relative, destination)
            receipt = root / "data/manifests/demand_noise_acquisition_v1.json"
            receipt.write_text(
                receipt.read_text(encoding="utf-8") + " ", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "receipt SHA-256 mismatch"):
                load_demand_noise_audio_audit_spec(
                    root / "configs/data/demand_noise_audio_audit_v1.toml", root
                )

    def test_pcm_audio_identity_and_all_channel_measurement(self) -> None:
        path = self._write_wav("TEST/ch01.wav", [(1000, -2000), (3000, -4000)])
        candidate = self._candidate(path)
        first = _audit_candidate(candidate, self.spec)
        second = _audit_candidate(candidate, self.spec)
        self.assertEqual(first, second)
        self.assertEqual(first["integrity_status"], "verified")
        self.assertEqual(first["decode_status"], "ok")
        self.assertEqual(first["sample_rate_hz"], "16000")
        self.assertEqual(first["channel_count"], "2")
        self.assertEqual(first["frame_count"], "2")
        self.assertEqual(first["sample_count"], "4")
        self.assertEqual(first["duration_seconds"], "0.000125000")
        self.assertEqual(first["candidate_status"], "candidate_unreviewed")
        self.assertEqual(first["admitted_for_augmentation"], "false")
        self.assertEqual(_serialize_csv([first]), _serialize_csv([second]))

    def test_identity_mismatch_is_not_decoded(self) -> None:
        path = self._write_wav("TEST/ch02.wav", [(10, -10)])
        candidate = self._candidate(path)
        path.write_bytes(path.read_bytes() + b"changed")
        row = _audit_candidate(candidate, self.spec)
        self.assertEqual(row["integrity_status"], "identity_mismatch")
        self.assertEqual(row["decode_status"], "not_attempted")
        self.assertEqual(row["sample_rate_hz"], "unknown")
        self.assertIn("mismatch", row["error_code"])

    def test_unreadable_audio_remains_a_candidate_with_unknown_properties(self) -> None:
        path = self.raw_root / "TEST/corrupt.wav"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not a RIFF WAVE file")
        candidate = self._candidate(path)
        row = _audit_candidate(candidate, self.spec)
        self.assertEqual(row["integrity_status"], "verified")
        self.assertEqual(row["decode_status"], "unreadable")
        self.assertEqual(row["error_code"], "not_riff_wave")
        self.assertEqual(row["sample_rate_hz"], "unknown")
        self.assertEqual(row["admitted_for_augmentation"], "false")

    def test_missing_file_is_kept_without_invented_measurements(self) -> None:
        path = self.raw_root / "TEST/missing.wav"
        candidate = CandidateAudioFile(
            file_id="test:missing",
            source_version="test",
            archive_name="TEST_16k.zip",
            archive_relative_path="archives/TEST_16k.zip",
            archive_sha256="a" * 64,
            archive_member_path="missing.wav",
            relative_path=path.relative_to(self.root).as_posix(),
            expected_size_bytes=12,
            expected_crc32="00000000",
            expected_file_sha256="b" * 64,
        )
        row = _audit_candidate(candidate, self.spec)
        self.assertEqual(row["integrity_status"], "missing")
        self.assertEqual(row["observed_file_sha256"], "unknown")
        self.assertEqual(row["decode_status"], "not_attempted")
        self.assertEqual(row["frame_count"], "unknown")

    def test_exact_duplicate_groups_do_not_infer_lineage(self) -> None:
        first_path = self._write_wav("ONE/ch01.wav", [(42, -42)])
        second_path = self.raw_root / "TWO/ch01.wav"
        second_path.parent.mkdir(parents=True)
        second_path.write_bytes(first_path.read_bytes())
        rows = _assign_duplicate_groups(
            (
                _audit_candidate(self._candidate(first_path, "ONE_16k.zip"), self.spec),
                _audit_candidate(self._candidate(second_path, "TWO_16k.zip"), self.spec),
            )
        )
        for row in rows:
            self.assertEqual(row["is_exact_duplicate"], "true")
            self.assertEqual(row["exact_duplicate_group_size"], "2")
            self.assertEqual(row["duplicate_across_archives"], "true")

    def test_extra_extracted_file_is_visible_but_not_a_candidate(self) -> None:
        (self.raw_root / "unexpected.wav").write_bytes(b"unlisted")
        files, symlinks, special = _observe_extraction_tree(self.raw_root)
        self.assertEqual(files, {"unexpected.wav"})
        self.assertEqual(symlinks, set())
        self.assertEqual(special, set())

    def test_candidate_path_traversal_fails_closed(self) -> None:
        candidate = CandidateAudioFile(
            file_id="test:escape",
            source_version="test",
            archive_name="TEST_16k.zip",
            archive_relative_path="archives/TEST_16k.zip",
            archive_sha256="a" * 64,
            archive_member_path="../outside.wav",
            relative_path="data/raw/noise/demand/extracted/../outside.wav",
            expected_size_bytes=0,
            expected_crc32="00000000",
            expected_file_sha256=hashlib.sha256(b"").hexdigest(),
        )
        with self.assertRaises(ValueError):
            _audit_candidate(candidate, self.spec)


if __name__ == "__main__":
    unittest.main()
