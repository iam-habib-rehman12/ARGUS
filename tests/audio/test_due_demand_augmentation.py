"""Generated-fixture tests for the source-only DUE + DEMAND adapter."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
import wave

import numpy as np

from argus.audio.due_demand_augmentation import (
    DueDemandArchiveRoleSpec,
    DueDemandTrainingDataset,
    DueTrainingRecording,
    apply_safe_gain_variation,
    load_due_demand_archive_role_spec,
    load_due_demand_training_noise_pool,
)
from argus.audio.mimii_demand_dataset import TRAIN_NOISE_ROLE, DemandNoiseRecording
from argus.audio.waveform import load_waveform_spec
from argus.data.leakage import RecordingIdentity
from argus.data.mimii_dcase2020 import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTH_REF = "project-owner-authorized-demand-use-2026-10-03"


def write_pcm16(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.asarray(np.clip(values, -0.95, 0.95) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(payload.tobytes())


def make_recording(
    root: Path,
    *,
    role: str = "model_train_source_normal",
    access_class: str = "fit",
    domain: str = "source",
    condition: str = "normal",
) -> DueTrainingRecording:
    path = root / "due_parent.wav"
    sample_count = 32_000
    t = np.arange(sample_count, dtype=np.float64) / 16_000
    samples = (0.30 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
    write_pcm16(path, samples)
    relative = "due_parent.wav"
    digest = sha256_file(path)
    recording = RecordingIdentity(
        file_id="pump:train:source:section00:parent",
        relative_path=relative,
        file_sha256=digest,
        section="00",
        domain=domain,
        provided_partition="train",
        task_role="train",
        condition_label=condition,
        parent_recording_lineage="unknown",
        exact_duplicate_group_id="none",
        split_role=role,
        access_class=access_class,
    )
    audit = {
        "file_id": recording.file_id,
        "relative_path": relative,
        "integrity_status": "verified",
        "decode_status": "ok",
        "observed_file_sha256": digest,
        "observed_file_size_bytes": str(path.stat().st_size),
        "frame_count": str(sample_count),
        "sample_rate_hz": "16000",
        "channel_count": "1",
    }
    return DueTrainingRecording(recording=recording, audit_row=audit)


def make_noise(root: Path) -> DemandNoiseRecording:
    path = root / "demand_train.wav"
    rng = np.random.Generator(np.random.PCG64(42))
    samples = (0.2 * rng.standard_normal(48_000)).astype(np.float32)
    write_pcm16(path, samples)
    return DemandNoiseRecording(
        noise_id="fixture-archive:ch01",
        path=path,
        relative_path=path.relative_to(root).as_posix(),
        file_sha256=sha256_file(path),
        archive_sha256=hashlib.sha256(b"fixture-archive").hexdigest(),
        sample_rate_hz=16_000,
        frame_count=48_000,
        pool_role=TRAIN_NOISE_ROLE,
        authorization_reference=AUTH_REF,
        historical_candidate_status="candidate_unreviewed",
        near_full_scale_candidate=False,
    )


class DueDemandAugmentationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        original_spec = load_waveform_spec(
            PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_waveform_v1.toml",
            PROJECT_ROOT,
        )
        self.spec = replace(
            original_spec,
            repository_root=self.root,
            raw_root_path=self.root,
        )

    def test_pinned_archive_roles_are_complete_deterministic_and_disjoint(self) -> None:
        roles = load_due_demand_archive_role_spec(
            PROJECT_ROOT / "configs/data/demand_archive_roles_v1.toml",
            PROJECT_ROOT,
        )
        self.assertEqual(len(roles.training_archive_sha256s), 10)
        self.assertEqual(len(roles.evaluation_archive_sha256s), 7)
        self.assertFalse(
            set(roles.training_archive_sha256s) & set(roles.evaluation_archive_sha256s)
        )
        with (PROJECT_ROOT / "data/manifests/demand_noise_audio_audit_v1.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            inventory = {row["archive_sha256"].lower() for row in csv.DictReader(stream)}
        self.assertEqual(
            set(roles.training_archive_sha256s) | set(roles.evaluation_archive_sha256s),
            inventory,
        )

    def test_archive_role_config_rejects_role_drift_and_manifest_drift(self) -> None:
        original_config = PROJECT_ROOT / "configs/data/demand_archive_roles_v1.toml"
        original_manifest = PROJECT_ROOT / "data/manifests/demand_noise_audio_audit_v1.csv"
        temp_root = self.root / "copy"
        (temp_root / "configs/data").mkdir(parents=True)
        (temp_root / "data/manifests").mkdir(parents=True)
        config_copy = temp_root / "configs/data/demand_archive_roles_v1.toml"
        manifest_copy = temp_root / "data/manifests/demand_noise_audio_audit_v1.csv"
        shutil.copyfile(original_manifest, manifest_copy)
        source_config_text = original_config.read_text(encoding="utf-8")
        config_copy.write_text(source_config_text, encoding="utf-8")
        load_due_demand_archive_role_spec(config_copy, temp_root)

        train_group = "98e3a3f05a7234ea07619d965bafeea68a100bbce5c9269b7487393e3b559660"
        eval_group = "6b48e45f273ea8d401b5ec97d22c864169684b0ad231bef4a1758922aa5daedc"
        config_copy.write_text(
            source_config_text.replace(train_group, eval_group, 1), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "do not partition|seed-derived"):
            load_due_demand_archive_role_spec(config_copy, temp_root)

        config_copy.write_text(source_config_text, encoding="utf-8")
        with manifest_copy.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "manifest does not match"):
            load_due_demand_archive_role_spec(config_copy, temp_root)

    def test_training_pool_loader_does_not_open_reserved_evaluation_files(self) -> None:
        repository = self.root / "noise-repo"
        repository.mkdir()
        config_path = repository / "roles.toml"
        config_path.write_text("test_config = true\n", encoding="utf-8")
        manifest_path = repository / "audit.csv"
        train_archive = hashlib.sha256(b"train archive").hexdigest()
        eval_archive = hashlib.sha256(b"reserved evaluation archive").hexdigest()
        fieldnames = (
            "file_id", "relative_path", "observed_file_sha256", "archive_sha256",
            "integrity_status", "decode_status", "observed_size_bytes",
            "sample_rate_hz", "channel_count", "sample_width_bytes", "frame_count",
            "silent_candidate", "digital_endpoint_hit", "near_full_scale_candidate",
            "is_exact_duplicate", "candidate_status",
        )
        rows = []
        for label, archive_hash in (("train", train_archive), ("eval", eval_archive)):
            path = repository / f"{label}.wav"
            noise = np.linspace(-0.2, 0.2, 8_000, dtype=np.float32)
            write_pcm16(path, noise)
            rows.append(
                {
                    "file_id": f"{label}:ch01",
                    "relative_path": path.name,
                    "observed_file_sha256": sha256_file(path),
                    "archive_sha256": archive_hash,
                    "integrity_status": "verified",
                    "decode_status": "ok",
                    "observed_size_bytes": str(path.stat().st_size),
                    "sample_rate_hz": "16000",
                    "channel_count": "1",
                    "sample_width_bytes": "2",
                    "frame_count": "8000",
                    "silent_candidate": "false",
                    "digital_endpoint_hit": "false",
                    "near_full_scale_candidate": "false",
                    "is_exact_duplicate": "false",
                    "candidate_status": "candidate_unreviewed",
                }
            )
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        roles = DueDemandArchiveRoleSpec(
            config_path=config_path,
            config_sha256=sha256_file(config_path),
            audit_manifest_path=manifest_path,
            audit_manifest_sha256=sha256_file(manifest_path),
            seed="fixture-role-seed",
            training_archive_sha256s=(train_archive,),
            evaluation_archive_sha256s=(eval_archive,),
        )
        with (repository / "eval.wav").open("ab") as stream:
            stream.write(b"tamper held-out file")
        loaded = load_due_demand_training_noise_pool(
            roles,
            repository,
            authorization_reference="fixture-owner-authorization",
        )
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].archive_sha256, train_archive)
        self.assertEqual(loaded[0].pool_role, TRAIN_NOISE_ROLE)

    def test_experiment_config_is_hash_pinned_and_protected(self) -> None:
        config_path = PROJECT_ROOT / "configs/experiments/due_demand_b5_augmentation_v1.toml"
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        self.assertIn(config["status"], ("preregistered_software_integration_pending", "executed_source_development_paired_b5_v1"))
        self.assertEqual(config["training"]["paired_seeds"], [22082026, 22082027, 22082028])
        self.assertEqual(config["training"]["augmentation_snr_db_values"], [-6.0, 0.0, 6.0, 12.0])
        self.assertEqual(config["training"]["augmentation_training_probability"], 0.5)
        self.assertEqual(
            config["evaluation"]["heldout_noise_access"],
            "after_full_final_batch_freeze_only",
        )
        self.assertFalse(config["scope"]["access_final_source_test"])
        self.assertFalse(config["scope"]["access_final_target_test"])
        self.assertFalse(config["scope"]["calculate_final_source_metrics"])
        self.assertFalse(config["scope"]["calculate_final_target_metrics"])
        self.assertFalse(config["scope"]["use_target_adaptation"])
        self.assertFalse(config["scope"]["select_model_from_final_scores"])
        for path_key, hash_key in (
            ("manifest_csv_path", "manifest_csv_sha256"),
            ("audio_audit_csv_path", "audio_audit_csv_sha256"),
            ("split_csv_path", "split_csv_sha256"),
            ("model_config_path", "model_config_sha256"),
            ("feature_config_path", "feature_config_sha256"),
            ("demand_audit_manifest_path", "demand_audit_manifest_sha256"),
            ("demand_archive_roles_path", "demand_archive_roles_sha256"),
        ):
            source = PROJECT_ROOT / config["inputs"][path_key]
            observed = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(observed, config["inputs"][hash_key], path_key)

    def test_control_is_hash_verified_and_does_not_use_noise(self) -> None:
        record = make_recording(self.root)
        dataset = DueDemandTrainingDataset(
            (record,), waveform_spec=self.spec, mode="unaugmented_train", seed=11
        )
        row = dataset[0]
        self.assertEqual(row["file_id"], record.recording.file_id)
        self.assertFalse(row["provenance"]["augmentation_applied"])
        np.testing.assert_array_equal(row["waveform"].numpy(), row["base_waveform"].numpy())
        self.assertEqual(row["provenance"]["inherited_split_role"], "model_train_source_normal")

    def test_augmented_view_is_repeatable_snr_controlled_and_non_mutating(self) -> None:
        record = make_recording(self.root)
        noise = make_noise(self.root)
        dataset = DueDemandTrainingDataset(
            (record,),
            waveform_spec=self.spec,
            mode="demand_augmented_train",
            seed=17,
            noise_records=(noise,),
            snr_db_values=(6.0,),
            augmentation_probability=1.0,
        )
        first, repeated = dataset[0], dataset[0]
        np.testing.assert_array_equal(first["waveform"].numpy(), repeated["waveform"].numpy())
        np.testing.assert_array_equal(first["base_waveform"].numpy(), repeated["base_waveform"].numpy())
        self.assertTrue(first["provenance"]["augmentation_applied"])
        self.assertEqual(first["provenance"]["requested_snr_db"], 6.0)
        self.assertLess(first["provenance"]["snr_error_db"], 1.0e-4)
        self.assertEqual(first["provenance"]["noise_source_role"], TRAIN_NOISE_ROLE)
        self.assertEqual(first["provenance"]["parent_recording_lineage"], "unknown")
        self.assertNotEqual(
            first["provenance"]["base_waveform_sha256"],
            first["provenance"]["derived_waveform_sha256"],
        )

    def test_training_rejects_validation_target_and_anomaly_recordings(self) -> None:
        for kwargs in (
            {"role": "normal_validation_source", "access_class": "development"},
            {"role": "model_train_source_normal", "domain": "target"},
            {"role": "model_train_source_normal", "condition": "anomaly"},
        ):
            with self.subTest(kwargs=kwargs):
                record = make_recording(self.root, **kwargs)
                with self.assertRaises(ValueError):
                    DueDemandTrainingDataset(
                        (record,), waveform_spec=self.spec, mode="unaugmented_train", seed=1
                    )

    def test_noise_hash_drift_fails_when_the_view_is_loaded(self) -> None:
        record = make_recording(self.root)
        noise = make_noise(self.root)
        with noise.path.open("ab") as stream:
            stream.write(b"tamper")
        dataset = DueDemandTrainingDataset(
            (record,),
            waveform_spec=self.spec,
            mode="demand_augmented_train",
            seed=1,
            noise_records=(noise,),
            snr_db_values=(0.0,),
            augmentation_probability=1.0,
        )
        with self.assertRaisesRegex(ValueError, "SHA-256 changed"):
            dataset[0]

    def test_zero_probability_keeps_the_unaugmented_view(self) -> None:
        record = make_recording(self.root)
        noise = make_noise(self.root)
        dataset = DueDemandTrainingDataset(
            (record,),
            waveform_spec=self.spec,
            mode="demand_augmented_train",
            seed=5,
            noise_records=(noise,),
            snr_db_values=(0.0,),
            augmentation_probability=0.0,
        )
        row = dataset[0]
        np.testing.assert_array_equal(row["waveform"].numpy(), row["base_waveform"].numpy())
        self.assertFalse(row["provenance"]["augmentation_applied"])

    def test_apply_safe_gain_variation_scales_and_prevents_clipping(self) -> None:
        waveform = np.asarray([0.1, -0.2, 0.25, -0.15], dtype=np.float32)
        scaled, achieved_db, clipped = apply_safe_gain_variation(
            waveform, 6.0, peak_limit=0.99
        )
        self.assertFalse(clipped)
        self.assertAlmostEqual(achieved_db, 6.0, places=4)
        self.assertLessEqual(float(np.max(np.abs(scaled))), 0.99)

        # +20 dB on 0.25 peak would reach 2.5 (> 0.99), so anti-clipping must clamp to 0.99
        clamped, clamped_db, was_clipped = apply_safe_gain_variation(
            waveform, 20.0, peak_limit=0.99
        )
        self.assertTrue(was_clipped)
        self.assertLessEqual(float(np.max(np.abs(clamped))), 0.99)
        self.assertLess(clamped_db, 20.0)

    def test_noise_plus_gain_variation_step4_records_provenance_and_respects_peak_limit(self) -> None:
        record = make_recording(self.root)
        noise = make_noise(self.root)
        dataset = DueDemandTrainingDataset(
            (record,),
            waveform_spec=self.spec,
            mode="demand_augmented_train",
            seed=29,
            noise_records=(noise,),
            snr_db_values=(6.0,),
            augmentation_probability=1.0,
            gain_db_range=(-6.0, 6.0),
        )
        sample = dataset[0]
        prov = sample["provenance"]
        self.assertTrue(prov["augmentation_applied"])
        self.assertIn("requested_gain_db", prov)
        self.assertIn("achieved_gain_db", prov)
        self.assertIn("gain_clipping_prevented", prov)
        self.assertGreaterEqual(float(prov["requested_gain_db"]), -6.0)
        self.assertLessEqual(float(prov["requested_gain_db"]), 6.0)
        self.assertLessEqual(float(np.max(np.abs(sample["waveform"].numpy()))), 0.99)


if __name__ == "__main__":
    unittest.main()
