"""Fixture-only integration tests for DUE waveform augmentation to B5 log-mels."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from argus.audio.due_demand_augmentation import (
    DueDemandTrainingDataset,
    DueTrainingRecording,
)
from argus.audio.mimii_demand_dataset import TRAIN_NOISE_ROLE, DemandNoiseRecording
from argus.audio.waveform import load_waveform_spec
from argus.data.leakage import RecordingIdentity
from argus.data.mimii_dcase2020 import sha256_file
from argus.features.logmel import load_feature_spec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.due_demand_b5 import DueDemandEpochLogMelProvider


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WAVEFORM_CONFIG = PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_waveform_v1.toml"
FEATURE_CONFIG = PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"
AUTH_REF = "project-owner-authorized-demand-use-2026-10-03"


def write_pcm16(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(np.clip(values, -0.9, 0.9) * 32767, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(pcm.tobytes())


class DueDemandB5IntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        base_waveform = load_waveform_spec(WAVEFORM_CONFIG, PROJECT_ROOT)
        self.waveform_spec = replace(
            base_waveform,
            repository_root=self.root,
            raw_root_path=self.root,
        )
        self.feature_spec = load_feature_spec(FEATURE_CONFIG, PROJECT_ROOT)
        time = np.arange(160_000, dtype=np.float64) / 16_000.0
        parent_path = self.root / "source-normal.wav"
        parent_samples = (0.18 * np.sin(2.0 * np.pi * 310.0 * time)).astype(np.float32)
        write_pcm16(parent_path, parent_samples)
        parent_hash = sha256_file(parent_path)
        recording = RecordingIdentity(
            file_id="pump:section00:source:train:fixture",
            relative_path=parent_path.name,
            file_sha256=parent_hash,
            section="00",
            domain="source",
            provided_partition="train",
            task_role="train",
            condition_label="normal",
            parent_recording_lineage="unknown",
            exact_duplicate_group_id="none",
            split_role="model_train_source_normal",
            access_class="fit",
        )
        audit = {
            "file_id": recording.file_id,
            "relative_path": recording.relative_path,
            "integrity_status": "verified",
            "decode_status": "ok",
            "observed_file_sha256": parent_hash,
            "observed_file_size_bytes": str(parent_path.stat().st_size),
            "frame_count": "160000",
            "sample_rate_hz": "16000",
            "channel_count": "1",
        }
        self.parent = DueTrainingRecording(recording, audit)
        self.noise_path = self.root / "noise-training.wav"
        noise_rng = np.random.Generator(np.random.PCG64(36042026))
        noise = (0.08 * noise_rng.standard_normal(180_000)).astype(np.float32)
        write_pcm16(self.noise_path, noise)
        self.noise = DemandNoiseRecording(
            noise_id="fixture-training-archive:ch01",
            path=self.noise_path,
            relative_path=self.noise_path.name,
            file_sha256=sha256_file(self.noise_path),
            archive_sha256=hashlib.sha256(b"fixture-training-archive").hexdigest(),
            sample_rate_hz=16_000,
            frame_count=180_000,
            pool_role=TRAIN_NOISE_ROLE,
            authorization_reference=AUTH_REF,
            historical_candidate_status="fixture_only",
            near_full_scale_candidate=False,
        )
        self.rows = tuple(
            {
                "parent_file_id": recording.file_id,
                "inherited_split_role": "model_train_source_normal",
                "domain": "source",
                "condition_label": "normal",
                "section": "00",
                "window_index": str(index),
                "start_sample": str(index * 32_000),
                "end_sample": str((index + 1) * 32_000),
            }
            for index in range(5)
        )

    def _dataset(self, probability: float, seed: int = 36042026) -> DueDemandTrainingDataset:
        return DueDemandTrainingDataset(
            (self.parent,),
            waveform_spec=self.waveform_spec,
            mode="demand_augmented_train",
            seed=seed,
            noise_records=(self.noise,),
            snr_db_values=(6.0,),
            augmentation_probability=probability,
        )

    def _provider(
        self,
        *,
        probability: float = 1.0,
        seed: int = 36042026,
        rows: tuple[dict[str, str], ...] | None = None,
    ) -> DueDemandEpochLogMelProvider:
        return DueDemandEpochLogMelProvider(
            self._dataset(probability, seed),
            self.rows if rows is None else rows,
            self.feature_spec,
            window_samples=32_000,
            hop_samples=32_000,
            expected_time_frames=198,
            expected_mel_bins=64,
        )

    def test_probability_zero_matches_the_frozen_clean_logmel_cache_values(self) -> None:
        provider = self._provider(probability=0.0)
        observed = provider(0)
        base = provider.dataset[0]["base_waveform"].numpy()
        kernel = make_logmel_kernel(self.feature_spec)
        expected = np.stack(
            [
                extract_logmel_matrix(
                    base[index * 32_000 : (index + 1) * 32_000],
                    self.feature_spec,
                    kernel,
                )
                for index in range(5)
            ]
        ).astype(np.float32)
        np.testing.assert_array_equal(observed, expected)

    def test_real_noise_fixture_path_is_deterministic_and_provenance_complete(self) -> None:
        first = self._provider()
        second = self._provider()
        features_a = first(0)
        features_b = second(0)
        self.assertEqual(features_a.shape, (5, 198, 64))
        self.assertEqual(features_a.dtype, np.dtype("<f4"))
        self.assertTrue(np.all(np.isfinite(features_a)))
        np.testing.assert_array_equal(features_a, features_b)
        self.assertEqual(len(first.last_provenance_rows), 1)
        provenance = first.last_provenance_rows[0]
        self.assertTrue(provenance["augmentation_applied"])
        self.assertEqual(provenance["requested_snr_db"], 6.0)
        self.assertEqual(provenance["noise_source_role"], TRAIN_NOISE_ROLE)
        self.assertEqual(provenance["inherited_split_role"], "model_train_source_normal")

    def test_provider_rejects_wrong_role_unknown_parent_and_incomplete_windows(self) -> None:
        invalid_sets = (
            (dict(self.rows[0], inherited_split_role="final_target_test"), *self.rows[1:]),
            (dict(self.rows[0], parent_file_id="unknown-parent"), *self.rows[1:]),
            self.rows[:-1],
            (*self.rows[:-1], dict(self.rows[-1], window_index="3")),
        )
        for rows in invalid_sets:
            with self.subTest(rows=rows[0]), self.assertRaises(ValueError):
                self._provider(rows=tuple(rows))

    def test_extract_embeddings_from_features(self) -> None:
        from argus.models.compact_cnn import CompactSectionEncoder, SpectralStandardizer, TrainedCompactCnn, load_compact_cnn_spec
        from argus.models.due_demand_b5 import extract_embeddings_from_features

        spec = load_compact_cnn_spec(PROJECT_ROOT / "configs/models/compact_cnn_v1.toml", PROJECT_ROOT)
        model = CompactSectionEncoder(spec)
        mean = np.zeros(64, dtype=np.float64)
        scale = np.ones(64, dtype=np.float64)
        standardizer = SpectralStandardizer(mean=mean, scale=scale, zero_scale_mel_count=0)
        trained = TrainedCompactCnn(
            model=model,
            standardizer=standardizer,
            loss_curve=np.array([0.1]),
            training_accuracy=1.0,
            gradient_finite=True,
            parameter_count=sum(p.numel() for p in model.parameters()),
            model_fingerprint_sha256="test",
            loss_curve_sha256="test",
            learned_array_sha256={},
        )
        features = np.zeros((4, 198, 64), dtype=np.float32)

        embeddings = extract_embeddings_from_features(
            trained, features, standardizer, spec, batch_size=2
        )
        self.assertEqual(embeddings.shape, (4, spec.embedding_dimension))
        self.assertEqual(embeddings.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(embeddings)))

    def test_load_due_demand_training_context_contract(self) -> None:
        from argus.models.due_demand_b5 import load_due_demand_training_context

        config_path = PROJECT_ROOT / "configs/experiments/due_demand_b5_augmentation_v1.toml"
        context = load_due_demand_training_context(
            config_path, PROJECT_ROOT, predecode_audio=False
        )
        try:
            self.assertEqual(len(context.due_training_records), 2700)
            self.assertEqual(len(context.training_window_rows), 13500)
            self.assertEqual(len(context.train_noise_pool), 160)
            self.assertEqual(len(context.eval_noise_pool), 108)
            self.assertEqual(len(context.scoring_records), 240)
            self.assertEqual(context.standardizer.mean.shape, (64,))
            self.assertEqual(context.standardizer.scale.shape, (64,))
            self.assertEqual(context.model_spec.embedding_dimension, 128)
        finally:
            context.close()

    def test_scoring_window_positions_alignment(self) -> None:
        from argus.models.due_demand_b5 import load_due_demand_training_context

        config_path = PROJECT_ROOT / "configs/experiments/due_demand_b5_augmentation_v1.toml"
        context = load_due_demand_training_context(
            config_path, PROJECT_ROOT, predecode_audio=False
        )
        try:
            lineage = context.development_lineage
            scoring_window_positions: dict[tuple[str, int], int] = {}
            for pos, row_idx in enumerate(lineage.scoring_indices):
                row = lineage.rows[int(row_idx)]
                key = (str(row["parent_file_id"]), int(row["window_index"]))
                scoring_window_positions[key] = pos

            self.assertEqual(len(scoring_window_positions), 1200)
            for rec in context.scoring_records:
                for w_idx in range(5):
                    self.assertIn((rec.file_id, w_idx), scoring_window_positions)

            all_positions = list(scoring_window_positions.values())
            self.assertEqual(sorted(all_positions), list(range(1200)))
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
