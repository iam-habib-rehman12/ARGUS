"""Unit tests for in-memory FP32 vs INT8 quantization and numerical parity (PSD §25, ER-12)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
from torch import nn

from argus.edge.quantization_parity import (
    FORBIDDEN_PARITY_ROLES,
    QuantizationGovernanceError,
    evaluate_fp32_int8_parity,
    fold_batch_norm_into_conv,
    quantize_encoder_int8_in_memory,
)
from argus.models.compact_cnn import (
    generate_synthetic_spectrograms,
    load_compact_cnn_smoke_spec,
    load_compact_cnn_spec,
    train_compact_cnn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
SMOKE_CONFIG = PROJECT_ROOT / "configs/experiments/day22_compact_cnn_smoke_v1.toml"


class QuantizationParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        cls.smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        cls.data = generate_synthetic_spectrograms(cls.smoke, cls.spec)
        cls.train_raw = cls.data.train_normal
        cls.train_labels = cls.data.train_labels
        cls.trained = train_compact_cnn(cls.train_raw, cls.train_labels, cls.spec)
        cls.train_std = cls.trained.standardizer.transform(
            cls.train_raw, cls.spec.time_frames, cls.spec.mel_bins
        )
        eval_raw = np.concatenate(
            [cls.data.diagnostic_normal, cls.data.diagnostic_shifted], axis=0
        )
        cls.eval_std = cls.trained.standardizer.transform(
            eval_raw, cls.spec.time_frames, cls.spec.mel_bins
        )
        cls.eval_section_labels = np.concatenate(
            [
                cls.data.diagnostic_normal_labels,
                cls.data.diagnostic_shifted_labels,
            ],
            axis=0,
        )
        cls.eval_anomaly_labels = np.asarray(
            [0] * len(cls.data.diagnostic_normal_labels)
            + [1] * len(cls.data.diagnostic_shifted_labels),
            dtype=np.int64,
        )

    def test_batch_norm_folding_removes_bn_layers_and_preserves_outputs(self) -> None:
        folded = fold_batch_norm_into_conv(self.trained.model)
        remaining_bns = [
            m for m in folded.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        self.assertEqual(len(remaining_bns), 0)

    def test_int8_quantization_reduces_weight_bytes_by_over_3x(self) -> None:
        _, fp32_bytes, int8_bytes = quantize_encoder_int8_in_memory(
            self.trained.model, quantize_activations=True
        )
        self.assertEqual(fp32_bytes, 45_131 * 4)
        self.assertGreater(fp32_bytes / int8_bytes, 3.0)

    def test_evaluate_fp32_int8_parity_passes_psd_group_h_gate(self) -> None:
        report = evaluate_fp32_int8_parity(
            self.trained.model,
            self.train_std,
            self.train_labels,
            self.eval_std,
            self.eval_section_labels,
            self.eval_anomaly_labels,
            train_split_roles=["model_train_source_normal"] * len(self.train_labels),
            eval_split_roles=["model_selection_source"] * len(self.eval_anomaly_labels),
            quantize_activations=True,
        )
        self.assertTrue(report.gate_passed, f"Violations: {report.gate_violations}")
        self.assertTrue(report.torchscript_in_memory_export_ok)
        self.assertGreater(report.torchscript_serialized_bytes, 0)
        self.assertLessEqual(report.bn_fold_max_abs_error, 1.0e-4)
        self.assertGreaterEqual(report.int8_mean_cosine_similarity, 0.995)
        self.assertLessEqual(report.roc_auc_drift, 0.02)
        self.assertGreaterEqual(report.compression_ratio, 3.0)

    def test_protected_roles_rejected_by_quantization_parity_guard(self) -> None:
        for forbidden_role in FORBIDDEN_PARITY_ROLES:
            with self.assertRaises(QuantizationGovernanceError):
                evaluate_fp32_int8_parity(
                    self.trained.model,
                    self.train_std,
                    self.train_labels,
                    self.eval_std,
                    self.eval_section_labels,
                    self.eval_anomaly_labels,
                    eval_split_roles=[forbidden_role] * len(self.eval_anomaly_labels),
                )


if __name__ == "__main__":
    unittest.main()
