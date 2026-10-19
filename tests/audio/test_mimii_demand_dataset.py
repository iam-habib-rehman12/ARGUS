"""Tests for deterministic per-machine MIMII + DEMAND waveform views."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from argus.audio.mimii_demand_dataset import (
    EVAL_NOISE_ROLE,
    TRAIN_NOISE_ROLE,
    DemandNoiseRecording,
    MachineScopedMimiiDemandDataset,
    collate_mimii_variable_length,
    load_demand_noise_pool,
    require_disjoint_demand_pools,
)
from argus.data.mimii_dcase2020 import scan_dcase2020_pump, sha256_file


AUTH_REF = "user-explicit-use-decision-2026-10-03"


def write_pcm16(path: Path, samples: np.ndarray, sample_rate_hz: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(np.clip(samples, -0.95, 0.95) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate_hz)
        stream.writeframes(pcm.tobytes())


def tone(frequency: float, frames: int = 3200, amplitude: float = 0.25) -> np.ndarray:
    time = np.arange(frames, dtype=np.float64) / 16_000
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def noise_wave(seed: int, frames: int = 8000) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return (0.2 * rng.standard_normal(frames)).astype(np.float32)


def make_pump_fixture(root: Path):
    pump_root = root / "pump"
    write_pcm16(pump_root / "train" / "normal_id_00_00000000.wav", tone(200))
    write_pcm16(pump_root / "test" / "normal_id_00_00000001.wav", tone(260))
    write_pcm16(pump_root / "test" / "anomaly_id_00_00000002.wav", tone(720))
    return pump_root, scan_dcase2020_pump(pump_root, machine_ids=("00",))


def make_noise_record(root: Path, *, role: str, archive_tag: str, seed: int = 41):
    path = root / f"{archive_tag}.wav"
    write_pcm16(path, noise_wave(seed))
    digest = sha256_file(path)
    archive_hash = hashlib.sha256(archive_tag.encode("utf-8")).hexdigest()
    return DemandNoiseRecording(
        noise_id=f"{archive_tag}:ch01",
        path=path,
        relative_path=path.name,
        file_sha256=digest,
        archive_sha256=archive_hash,
        sample_rate_hz=16_000,
        frame_count=8000,
        pool_role=role,
        authorization_reference=AUTH_REF,
        historical_candidate_status="candidate_unreviewed",
        near_full_scale_candidate=False,
    )


class MimiiDemandDatasetTest(unittest.TestCase):
    def test_train_augmentation_is_deterministic_and_reaches_requested_snr(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, records = make_pump_fixture(root)
            noise = make_noise_record(root, role=TRAIN_NOISE_ROLE, archive_tag="train-a")
            train = tuple(row for row in records if row.partition == "train")
            dataset = MachineScopedMimiiDemandDataset(
                train,
                machine_id="id_00",
                mode="demand_augmented_train",
                seed=12,
                sample_rate_hz=16_000,
                noise_records=(noise,),
                snr_db_values=(6.0, -3.0),
                augmentation_probability=1.0,
            )
            first = dataset[0]
            second = dataset[0]
            self.assertEqual(first["machine_id"], "id_00")
            self.assertEqual(int(first["label"]), 0)
            self.assertEqual(first["provenance"]["dataset_seed"], 12)
            self.assertEqual(first["provenance"]["epoch"], 0)
            self.assertEqual(first["provenance"], second["provenance"])
            np.testing.assert_array_equal(first["waveform"].numpy(), second["waveform"].numpy())
            self.assertIn(first["provenance"]["requested_snr_db"], (6.0, -3.0))
            self.assertLess(float(first["provenance"]["snr_error_db"]), 1e-4)
            self.assertNotEqual(first["provenance"]["base_waveform_sha256"], first["provenance"]["derived_waveform_sha256"])

    def test_probability_zero_is_unaugmented_and_test_keeps_original_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, records = make_pump_fixture(root)
            noise = make_noise_record(root, role=TRAIN_NOISE_ROLE, archive_tag="train-b")
            train = MachineScopedMimiiDemandDataset(
                tuple(row for row in records if row.partition == "train"),
                machine_id="00",
                mode="demand_augmented_train",
                seed=42,
                sample_rate_hz=16_000,
                noise_records=(noise,),
                snr_db_values=(0.0,),
                augmentation_probability=0.0,
            )
            clean_item = train[0]
            self.assertFalse(clean_item["provenance"]["augmentation_applied"])
            np.testing.assert_array_equal(clean_item["waveform"].numpy(), clean_item["base_waveform"].numpy())

            eval_noise = replace(noise, pool_role=EVAL_NOISE_ROLE, archive_sha256=hashlib.sha256(b"eval").hexdigest())
            test = MachineScopedMimiiDemandDataset(
                tuple(row for row in records if row.partition == "test"),
                machine_id="00",
                mode="demand_noisy_eval",
                seed=91,
                sample_rate_hz=16_000,
                noise_records=(eval_noise,),
                snr_db_values=(6.0,),
            )
            anomaly = next(test[index] for index, row in enumerate(test.records) if row.condition == "anomaly")
            self.assertEqual(int(anomaly["label"]), 1)
            self.assertTrue(anomaly["provenance"]["augmentation_applied"])
            self.assertFalse(np.array_equal(anomaly["waveform"].numpy(), anomaly["base_waveform"].numpy()))
            self.assertEqual(anomaly["provenance"]["evaluation_condition"], "demand_snr_6db")

            batch = collate_mimii_variable_length([test[0], test[1]])
            self.assertEqual(len(batch["waveform"]), 2)
            self.assertEqual(sorted(batch["label"].tolist()), [0, 1])
            self.assertEqual(len(batch["provenance"]), 2)

    def test_dataset_rejects_mixed_machine_ids_and_anomalous_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, records = make_pump_fixture(root)
            other_machine = replace(
                records[0], machine_id="02", file_id="pump:train:normal:id_02:00000000"
            )
            with self.assertRaisesRegex(ValueError, "one ID only"):
                MachineScopedMimiiDemandDataset(
                    (records[0], other_machine),
                    machine_id="00",
                    mode="unaugmented_train",
                    seed=0,
                    sample_rate_hz=16_000,
                )
            anomalous_train = replace(records[0], condition="anomaly")
            with self.assertRaisesRegex(ValueError, "Anomaly recordings"):
                MachineScopedMimiiDemandDataset(
                    (anomalous_train,),
                    machine_id="00",
                    mode="unaugmented_train",
                    seed=0,
                    sample_rate_hz=16_000,
                )

    def test_dataset_requires_role_matched_noise_and_explicit_snr(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, records = make_pump_fixture(root)
            train = tuple(row for row in records if row.partition == "train")
            noise = make_noise_record(root, role=EVAL_NOISE_ROLE, archive_tag="wrong-role")
            with self.assertRaisesRegex(ValueError, "must be augmentation_noise_train_only"):
                MachineScopedMimiiDemandDataset(
                    train,
                    machine_id="00",
                    mode="demand_augmented_train",
                    seed=0,
                    sample_rate_hz=16_000,
                    noise_records=(noise,),
                    snr_db_values=(0.0,),
                    augmentation_probability=1.0,
                )
            noise = replace(noise, pool_role=TRAIN_NOISE_ROLE)
            with self.assertRaisesRegex(ValueError, "explicit finite SNR"):
                MachineScopedMimiiDemandDataset(
                    train,
                    machine_id="00",
                    mode="demand_augmented_train",
                    seed=0,
                    sample_rate_hz=16_000,
                    noise_records=(noise,),
                    augmentation_probability=1.0,
                )

    def test_noise_pool_loader_requires_authorization_and_archive_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audio = root / "data" / "raw" / "noise.wav"
            write_pcm16(audio, noise_wave(3))
            digest = sha256_file(audio)
            archive_hash = hashlib.sha256(b"archive-a").hexdigest()
            manifest = root / "manifest.csv"
            columns = [
                "file_id", "relative_path", "observed_file_sha256", "archive_sha256",
                "integrity_status", "decode_status", "observed_size_bytes",
                "sample_rate_hz", "channel_count", "sample_width_bytes", "frame_count",
                "silent_candidate", "digital_endpoint_hit", "near_full_scale_candidate",
                "is_exact_duplicate", "candidate_status",
            ]
            row = {
                "file_id": "fixture:ch01", "relative_path": "data/raw/noise.wav",
                "observed_file_sha256": digest, "archive_sha256": archive_hash,
                "integrity_status": "verified", "decode_status": "ok",
                "observed_size_bytes": str(audio.stat().st_size), "sample_rate_hz": "16000",
                "channel_count": "1", "sample_width_bytes": "2", "frame_count": "8000",
                "silent_candidate": "false", "digital_endpoint_hit": "false",
                "near_full_scale_candidate": "false", "is_exact_duplicate": "false",
                "candidate_status": "candidate_unreviewed",
            }
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "authorization reference"):
                load_demand_noise_pool(
                    root, manifest, archive_sha256s=(archive_hash,),
                    pool_role=TRAIN_NOISE_ROLE, authorization_reference="",
                )
            pool = load_demand_noise_pool(
                root, manifest, archive_sha256s=(archive_hash,),
                pool_role=TRAIN_NOISE_ROLE, authorization_reference=AUTH_REF,
            )
            self.assertEqual(pool[0].historical_candidate_status, "candidate_unreviewed")
            self.assertEqual(pool[0].authorization_reference, AUTH_REF)

    def test_train_and_evaluation_noise_must_be_archive_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train = make_noise_record(root, role=TRAIN_NOISE_ROLE, archive_tag="archive-x")
            eval_same_archive = replace(train, pool_role=EVAL_NOISE_ROLE)
            with self.assertRaisesRegex(ValueError, "archive-disjoint"):
                require_disjoint_demand_pools((train,), (eval_same_archive,))
            eval_other = make_noise_record(root, role=EVAL_NOISE_ROLE, archive_tag="archive-y", seed=99)
            require_disjoint_demand_pools((train,), (eval_other,))


if __name__ == "__main__":
    unittest.main()
