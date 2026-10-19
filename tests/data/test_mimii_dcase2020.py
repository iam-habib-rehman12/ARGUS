"""Tests for strict DCASE 2020 MIMII filename parsing and machine grouping."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from argus.data.mimii_dcase2020 import (
    parse_mimii_filename,
    records_for_machine,
    scan_dcase2020_pump,
    write_mimii_machine_manifest,
)


def write_pcm16(path: Path, samples: np.ndarray, sample_rate_hz: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(np.clip(samples, -0.95, 0.95) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate_hz)
        stream.writeframes(pcm.tobytes())


def fixture_wav(index: int, condition_offset: int = 0) -> np.ndarray:
    t = np.arange(3200, dtype=np.float64) / 16_000
    return (0.3 * np.sin(2 * np.pi * (220 + index * 13 + condition_offset) * t)).astype(np.float32)


class MimiiDcase2020Test(unittest.TestCase):
    def test_parses_expected_filename_fields(self) -> None:
        parsed = parse_mimii_filename("normal_id_02_00000127.wav")
        self.assertEqual(parsed.condition, "normal")
        self.assertEqual(parsed.machine_id, "02")
        self.assertEqual(parsed.recording_index, 127)

    def test_rejects_due_filename_and_path_looking_like_a_filename(self) -> None:
        with self.assertRaisesRegex(ValueError, "(?i)not a supported"):
            parse_mimii_filename("section_00_source_test_normal_0000.wav")
        parsed = parse_mimii_filename(Path("pump/test/anomaly_id_06_00000003.wav"))
        self.assertEqual(parsed.machine_id, "06")

    def _make_dataset(self, root: Path, machine_ids: tuple[str, ...] = ("00", "02")) -> None:
        for machine_id in machine_ids:
            train_dir = root / "train"
            test_dir = root / "test"
            write_pcm16(train_dir / f"normal_id_{machine_id}_00000000.wav", fixture_wav(int(machine_id)))
            write_pcm16(test_dir / f"normal_id_{machine_id}_00000001.wav", fixture_wav(int(machine_id) + 1))
            write_pcm16(test_dir / f"anomaly_id_{machine_id}_00000002.wav", fixture_wav(int(machine_id) + 2, 17))

    def test_scan_keeps_official_partitions_and_machine_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pump_root = Path(temp_dir) / "pump"
            self._make_dataset(pump_root)
            records = scan_dcase2020_pump(pump_root, machine_ids=("00", "02"))
            self.assertEqual(len(records), 6)
            self.assertEqual({row.partition for row in records}, {"train", "test"})
            self.assertTrue(all(row.condition == "normal" for row in records if row.partition == "train"))
            self.assertEqual(
                {row.machine_id for row in records_for_machine(records, "id_00")},
                {"00"},
            )

    def test_scanner_rejects_anomaly_in_train_and_exact_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pump_root = Path(temp_dir) / "pump"
            self._make_dataset(pump_root)
            write_pcm16(pump_root / "train" / "anomaly_id_00_00000009.wav", fixture_wav(9, 41))
            with self.assertRaisesRegex(ValueError, "Anomalous file is prohibited"):
                scan_dcase2020_pump(pump_root, machine_ids=("00", "02"))

        with tempfile.TemporaryDirectory() as temp_dir:
            pump_root = Path(temp_dir) / "pump"
            self._make_dataset(pump_root, ("00",))
            duplicate = pump_root / "test" / "normal_id_00_00000005.wav"
            write_pcm16(duplicate, fixture_wav(0))
            # Reuse exact bytes from a distinct file to exercise byte-identity rejection.
            duplicate.write_bytes((pump_root / "train" / "normal_id_00_00000000.wav").read_bytes())
            with self.assertRaisesRegex(ValueError, "Exact WAV duplicate"):
                scan_dcase2020_pump(pump_root, machine_ids=("00",))

    def test_scanner_fails_closed_on_mimii_due_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pump_root = Path(temp_dir) / "pump"
            (pump_root / "source_test").mkdir(parents=True)
            (pump_root / "target_test").mkdir()
            with self.assertRaisesRegex(ValueError, "Missing DCASE 2020"):
                scan_dcase2020_pump(pump_root, machine_ids=("00",))

    def test_manifest_is_portable_hash_bearing_and_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pump_root = root / "pump"
            self._make_dataset(pump_root, ("00",))
            records = scan_dcase2020_pump(pump_root, machine_ids=("00",))
            output = root / "manifest.csv"
            digest = write_mimii_machine_manifest(
                records, pump_root=pump_root, output_csv=output
            )
            self.assertEqual(len(digest), 64)
            with output.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(not Path(row["relative_path"]).is_absolute() for row in rows))
            with self.assertRaises(FileExistsError):
                write_mimii_machine_manifest(
                    records, pump_root=pump_root, output_csv=output
                )


if __name__ == "__main__":
    unittest.main()
