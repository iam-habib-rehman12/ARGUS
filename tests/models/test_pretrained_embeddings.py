"""Unit and synthetic fixture tests for Baseline B4 (Frozen Pretrained Acoustic Embeddings)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from argus.evaluation.metrics import roc_auc_binary
from argus.features.logmel import load_feature_spec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.compact_cnn import SpectralStandardizer, fit_spectral_standardizer
from argus.models.pretrained_embeddings import (
    BASELINE_ID,
    FIT_ROLE,
    FORBIDDEN_FIT_ROLES,
    PretrainedEmbeddingLeakageError,
    PretrainedEncoderSpec,
    build_frozen_pretrained_encoder,
    extract_pretrained_embeddings_from_features,
    extract_pretrained_embeddings_from_waveforms,
    fit_pretrained_section_references,
    score_pretrained_embeddings,
    verify_frozen_encoder,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml"


class PretrainedEmbeddingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.feature_spec = load_feature_spec(FEATURE_CONFIG, PROJECT_ROOT)
        self.kernel = make_logmel_kernel(self.feature_spec)

    def test_both_encoder_families_freeze_and_record_governance(self) -> None:
        for encoder_id, expected_license in (
            ("yamnet_mobilenet_v1", "Apache-2.0"),
            ("panns_cnn14_compact", "MIT"),
        ):
            spec = PretrainedEncoderSpec(
                encoder_id=encoder_id,
                embedding_dimension=128,
                base_channels=16,
                random_seed=22082026,
            )
            encoder, gov = build_frozen_pretrained_encoder(spec)
            self.assertEqual(gov.baseline_id, BASELINE_ID)
            self.assertEqual(gov.encoder_id, encoder_id)
            self.assertEqual(gov.license_id, expected_license)
            self.assertGreater(gov.parameter_count, 0)
            self.assertEqual(gov.trainable_parameter_count, 0)
            self.assertEqual(len(gov.weights_fingerprint_sha256), 64)
            verify_frozen_encoder(encoder)

            # Determinism across repeated builds with same seed
            encoder2, gov2 = build_frozen_pretrained_encoder(spec)
            self.assertEqual(gov.weights_fingerprint_sha256, gov2.weights_fingerprint_sha256)

    def test_verify_frozen_encoder_rejects_trainable_or_training_mode(self) -> None:
        spec = PretrainedEncoderSpec(encoder_id="yamnet_mobilenet_v1", base_channels=16)
        encoder, _ = build_frozen_pretrained_encoder(spec)

        # Switching to training mode must be rejected
        encoder.train(True)
        with self.assertRaises(ValueError):
            verify_frozen_encoder(encoder)
        encoder.eval()

        # Unfreezing any parameter must be rejected
        first_param = next(encoder.parameters())
        first_param.requires_grad_(True)
        with self.assertRaises(ValueError):
            verify_frozen_encoder(encoder)

    def test_checkpoint_loading_and_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "b4_frozen.pt"
            base_spec = PretrainedEncoderSpec(encoder_id="yamnet_mobilenet_v1", base_channels=16, random_seed=77)
            base_encoder, base_gov = build_frozen_pretrained_encoder(base_spec)
            torch.save(base_encoder.state_dict(), ckpt_path)
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

            loaded_spec = PretrainedEncoderSpec(
                encoder_id="yamnet_mobilenet_v1",
                base_channels=16,
                random_seed=999,
                checkpoint_path=ckpt_path,
                expected_checkpoint_sha256=ckpt_sha,
            )
            loaded_encoder, loaded_gov = build_frozen_pretrained_encoder(loaded_spec)
            self.assertEqual(loaded_gov.weights_fingerprint_sha256, base_gov.weights_fingerprint_sha256)
            self.assertIn(ckpt_sha, loaded_gov.weights_provenance)

            # Tampered hash must raise ValueError
            bad_spec = PretrainedEncoderSpec(
                encoder_id="yamnet_mobilenet_v1",
                base_channels=16,
                checkpoint_path=ckpt_path,
                expected_checkpoint_sha256="0" * 64,
            )
            with self.assertRaises(ValueError):
                build_frozen_pretrained_encoder(bad_spec)

    def test_zero_leakage_in_section_reference_fitting(self) -> None:
        rng = np.random.Generator(np.random.PCG64(12345))
        emb = rng.standard_normal((12, 32)).astype(np.float64)
        sections = ["00"] * 4 + ["01"] * 4 + ["02"] * 4

        for bad_role in FORBIDDEN_FIT_ROLES:
            roles = [FIT_ROLE] * 11 + [bad_role]
            with self.subTest(bad_role=bad_role), self.assertRaises(PretrainedEmbeddingLeakageError):
                fit_pretrained_section_references(emb, sections, roles, 32)

        # Reject anomalous label in fit data
        valid_roles = [FIT_ROLE] * 12
        bad_labels = [0] * 11 + [1]
        with self.assertRaises(PretrainedEmbeddingLeakageError):
            fit_pretrained_section_references(emb, sections, valid_roles, 32, train_labels=bad_labels)

    def test_synthetic_16khz_waveform_extraction_and_anomaly_scoring(self) -> None:
        spec = PretrainedEncoderSpec(
            encoder_id="yamnet_mobilenet_v1",
            embedding_dimension=32,
            base_channels=16,
            random_seed=22082026,
        )
        encoder, _ = build_frozen_pretrained_encoder(spec)

        rng = np.random.Generator(np.random.PCG64(20261019))
        t = np.arange(32_000, dtype=np.float64) / 16_000.0
        sec_freqs = {"00": 220.0, "01": 440.0, "02": 880.0}

        train_waveforms: list[np.ndarray] = []
        train_sections: list[str] = []
        train_roles: list[str] = []
        train_logmels: list[np.ndarray] = []

        for sec, f0 in sec_freqs.items():
            for _ in range(6):
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                wav = (
                    0.25 * np.sin(2.0 * np.pi * f0 * t + phase)
                    + 0.01 * rng.standard_normal(32_000)
                ).astype(np.float32)
                train_waveforms.append(wav)
                train_sections.append(sec)
                train_roles.append(FIT_ROLE)
                train_logmels.append(extract_logmel_matrix(wav, self.feature_spec, self.kernel))

        train_feature_stack = np.stack(train_logmels, axis=0)
        standardizer: SpectralStandardizer = fit_spectral_standardizer(
            train_feature_stack, spec.time_frames, spec.mel_bins
        )

        # Verify parity between waveform extraction and pre-extracted feature extraction
        emb_from_wav = extract_pretrained_embeddings_from_waveforms(
            encoder, train_waveforms, self.feature_spec, standardizer, batch_size=8, kernel=self.kernel
        )
        emb_from_feat = extract_pretrained_embeddings_from_features(
            encoder, train_feature_stack, standardizer, batch_size=8
        )
        np.testing.assert_allclose(emb_from_wav, emb_from_feat, rtol=1e-6, atol=1e-6)

        references = fit_pretrained_section_references(
            emb_from_wav, train_sections, train_roles, spec.embedding_dimension
        )

        # Evaluate on unseen normal and anomalous (broadband high-frequency burst) windows
        eval_waveforms: list[np.ndarray] = []
        eval_sections: list[str] = []
        eval_labels: list[int] = []
        for sec, f0 in sec_freqs.items():
            for _ in range(4):
                wav_norm = (
                    0.25 * np.sin(2.0 * np.pi * f0 * t)
                    + 0.01 * rng.standard_normal(32_000)
                ).astype(np.float32)
                eval_waveforms.append(wav_norm)
                eval_sections.append(sec)
                eval_labels.append(0)

                wav_anom = (
                    0.25 * np.sin(2.0 * np.pi * 3500.0 * t)
                    + 0.35 * rng.standard_normal(32_000)
                ).astype(np.float32)
                eval_waveforms.append(wav_anom)
                eval_sections.append(sec)
                eval_labels.append(1)

        eval_emb = extract_pretrained_embeddings_from_waveforms(
            encoder, eval_waveforms, self.feature_spec, standardizer, batch_size=8, kernel=self.kernel
        )
        scores = score_pretrained_embeddings(
            eval_emb, eval_sections, references, spec.embedding_dimension
        )
        self.assertEqual(scores.shape, (len(eval_waveforms),))
        self.assertTrue(np.all(np.isfinite(scores)))
        auc = roc_auc_binary(eval_labels, scores.tolist())
        self.assertGreater(auc, 0.90)


if __name__ == "__main__":
    unittest.main()
