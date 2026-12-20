"""Unit and governance tests for PSD §25 B5 + Cosine 5-NN ONNX/INT8 compression parity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for candidate in (SRC_ROOT, SCRIPTS_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from argus.edge.onnx_int8_deployment import (  # noqa: E402
    QuantizedNormalNeighborBank,
    calibrate_and_quantize_encoder_static_int8,
    evaluate_cosine_knn_compression_parity,
    export_bn_folded_encoder_torchscript_bytes,
)
from argus.edge.quantization_parity import (  # noqa: E402
    FORBIDDEN_PARITY_ROLES,
    QuantizationGovernanceError,
)
from argus.models.b5_cosine_knn import NormalNeighborBank  # noqa: E402
from argus.models.compact_cnn import (  # noqa: E402
    SECTIONS,
    generate_synthetic_spectrograms,
    load_compact_cnn_smoke_spec,
    load_compact_cnn_spec,
    train_compact_cnn,
)
import run_b5_onnx_int8_parity  # noqa: E402


MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
SMOKE_CONFIG = PROJECT_ROOT / "configs/experiments/day22_compact_cnn_smoke_v1.toml"


class OnnxInt8DeploymentParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT)
        cls.smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, PROJECT_ROOT)
        rich = replace(
            cls.smoke,
            train_normal_per_section=25,
            diagnostic_normal_per_section=10,
            diagnostic_shifted_per_section=10,
        )
        cls.data = generate_synthetic_spectrograms(rich, cls.spec)
        cls.trained = train_compact_cnn(
            cls.data.train_normal,
            cls.data.train_labels,
            cls.spec,
            batch_size=15,
            fixed_epochs=6,
        )
        cls.train_std = cls.trained.standardizer.transform(
            cls.data.train_normal, cls.spec.time_frames, cls.spec.mel_bins
        )

    def test_quantized_normal_neighbor_bank_achieves_4x_reduction_and_close_scores(self) -> None:
        rng = np.random.default_rng(20261216)
        blocks = []
        for _ in SECTIONS:
            raw = rng.standard_normal((12, 5, self.spec.embedding_dimension)).astype(np.float32)
            raw /= np.linalg.norm(raw, axis=2, keepdims=True)
            blocks.append(raw)
        fp32_bank = NormalNeighborBank(tuple(blocks))
        int8_bank = QuantizedNormalNeighborBank.from_fp32_bank(fp32_bank)

        fp32_bytes = sum(b.nbytes for b in fp32_bank.by_section)
        self.assertEqual(fp32_bytes, int8_bank.nbytes * 4)

        queries = rng.standard_normal((18, self.spec.embedding_dimension)).astype(np.float32)
        labels = np.asarray([0, 1, 2] * 6, dtype=np.int64)
        fp32_scores = fp32_bank.scores(queries, labels)
        int8_scores = int8_bank.scores(queries, labels)
        self.assertLess(float(np.max(np.abs(fp32_scores - int8_scores))), 0.01)

    def test_static_int8_calibration_rejects_non_training_and_protected_roles(self) -> None:
        for bad_role in (
            *FORBIDDEN_PARITY_ROLES,
            "model_selection_source",
            "threshold_calibration_source",
        ):
            with self.assertRaises(QuantizationGovernanceError):
                calibrate_and_quantize_encoder_static_int8(
                    self.trained.model,
                    self.train_std[:10],
                    calibration_split_roles=[bad_role] * 10,
                )

    def test_in_memory_torchscript_export_produces_zero_disk_files(self) -> None:
        raw, info = export_bn_folded_encoder_torchscript_bytes(
            self.trained.model, self.spec
        )
        self.assertTrue(info.export_succeeded)
        self.assertIsNotNone(raw)
        self.assertGreater(info.serialized_bytes, 0)
        self.assertEqual(len(info.sha256 or ""), 64)
        loaded = torch.jit.load(
            __import__("io").BytesIO(raw)  # loaded strictly from RAM buffer
        )
        sample = torch.from_numpy(self.train_std[:2])
        with torch.no_grad():
            _, ref_emb = self.trained.model(sample)
            ts_emb = loaded(sample)
        self.assertLess(
            float(torch.amax(torch.abs(ref_emb - ts_emb)).item()),
            1.0e-4,
        )

    def test_full_five_variant_cosine_knn_compression_ladder_passes_psd_gate(self) -> None:
        payload = run_b5_onnx_int8_parity.run_generated_parity()
        self.assertFalse(payload["protected_roles_accessed"])
        report = payload["report"]
        self.assertTrue(report["gate_passed"], f"Gate violations: {report['gate_violations']}")
        variants = {v["variant_id"]: v for v in report["variants"]}
        self.assertEqual(
            set(variants),
            {
                "pytorch_fp32_reference",
                "exported_bn_folded_fp32",
                "dynamic_int8_encoder_fp32_bank",
                "static_int8_encoder_fp32_bank",
                "static_int8_encoder_int8_bank",
            },
        )
        full_int8 = variants["static_int8_encoder_int8_bank"]
        self.assertGreaterEqual(full_int8["total_compression_ratio"], 3.5)
        self.assertGreaterEqual(full_int8["mean_embedding_cosine_similarity"], 0.995)
        self.assertLessEqual(full_int8["roc_auc_drift_vs_fp32"], 0.02)
        self.assertLessEqual(full_int8["pauc_drift_vs_fp32"], 0.02)
        self.assertIsNotNone(full_int8["recalibrated_threshold"])

    def test_parity_evaluator_rejects_protected_roles_across_all_cohorts(self) -> None:
        rng = np.random.default_rng(7)
        block = rng.standard_normal((6, 5, self.spec.embedding_dimension)).astype(np.float32)
        block /= np.linalg.norm(block, axis=2, keepdims=True)
        bank = NormalNeighborBank((block, block, block))
        dummy_rows = [
            {
                "parent_file_id": "rec-0",
                "section": "00",
                "label": 0,
                "window_index": w,
            }
            for w in range(5)
        ]
        for forbidden in FORBIDDEN_PARITY_ROLES:
            with self.assertRaises(QuantizationGovernanceError):
                evaluate_cosine_knn_compression_parity(
                    self.trained.model,
                    self.spec,
                    bank,
                    0.5,
                    static_calibration_inputs=self.train_std[:5],
                    eval_standardized_inputs=self.train_std[:5],
                    eval_window_rows=dummy_rows,
                    eval_roles=[forbidden] * 5,
                )


if __name__ == "__main__":
    unittest.main()
