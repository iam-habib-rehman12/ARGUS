"""Unit and synthetic fixture tests for Day 40 Baseline B4 and Window Aggregation Ablation."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from argus.models.pretrained_b4_development import (
    B4_PANNS_METHOD_ID,
    B4_YAMNET_METHOD_ID,
    compute_section02_window_diagnostic,
    load_b4_encoder_specs,
    load_day40_experiment_spec,
    verify_frozen_score_parity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/pretrained_b4_v1.toml"
EXP_CONFIG = PROJECT_ROOT / "configs/experiments/day40_pretrained_b4_and_window_ablation_v1.toml"


class PretrainedB4DevelopmentTest(unittest.TestCase):
    def test_load_b4_encoder_specs(self) -> None:
        specs = load_b4_encoder_specs(MODEL_CONFIG)
        self.assertEqual(len(specs), 2)
        encoder_ids = {s.encoder_id for s in specs}
        self.assertEqual(encoder_ids, {"yamnet_mobilenet_v1", "panns_cnn14_compact"})
        for s in specs:
            self.assertEqual(s.sample_rate_hz, 16000)
            self.assertEqual(s.time_frames, 198)
            self.assertEqual(s.mel_bins, 64)
            self.assertEqual(s.embedding_dimension, 128)
            self.assertTrue(s.l2_normalize_embeddings)

    def test_load_day40_experiment_spec(self) -> None:
        spec = load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT)
        self.assertEqual(spec.experiment_id, "day40-pretrained-b4-and-window-ablation-v1")
        self.assertEqual(
            spec.standardizer_fit_roles,
            ("model_train_source_normal", "threshold_calibration_source"),
        )
        self.assertEqual(len(spec.aggregation_methods), 7)
        self.assertIn("percentile_90", spec.aggregation_methods)
        self.assertEqual(spec.bootstrap_replicates, 5000)
        self.assertEqual(spec.bootstrap_seed, 20260340)

    def test_verify_frozen_score_parity_exact_and_failure(self) -> None:
        frozen_csv = PROJECT_ROOT / "results/baselines/day16_mahalanobis_development_v1/development_scores.csv"
        # Load actual rows
        import csv
        with frozen_csv.open("r", encoding="utf-8") as f:
            actual_rows = list(csv.DictReader(f))

        # Check identical rows pass
        receipt = verify_frozen_score_parity(actual_rows, frozen_csv)
        self.assertTrue(receipt["parity_verified"])
        self.assertLess(receipt["max_abs_diff"], 1e-12)

        # Check tampered score raises ValueError
        tampered = [dict(r) for r in actual_rows]
        tampered[0]["score"] = float(tampered[0]["score"]) + 0.1
        with self.assertRaises(ValueError):
            verify_frozen_score_parity(tampered, frozen_csv)

    def test_compute_section02_window_diagnostic_synthetic(self) -> None:
        # Create synthetic dev window rows for two sections
        dev_rows = []
        for sec in ("00", "01", "02"):
            for rec_idx in range(4):
                label = 0 if rec_idx < 2 else 1
                cond = "normal" if label == 0 else "anomaly"
                base = 1.0 if label == 0 else 5.0
                row = {
                    "method_id": B4_YAMNET_METHOD_ID,
                    "record_id": f"rec_{sec}_{rec_idx}",
                    "section": sec,
                    "condition_label": cond,
                    "label": label,
                    "split_role": "model_selection_source",
                    "window_0_score": base,
                    "window_1_score": base + 0.1,
                    "window_2_score": base + 0.2,
                    "window_3_score": base + 0.3,
                    "window_4_score": base + 0.4,
                    "score": base + 0.2,
                }
                dev_rows.append(row)

        diag = compute_section02_window_diagnostic({B4_YAMNET_METHOD_ID: dev_rows})
        self.assertIn(B4_YAMNET_METHOD_ID, diag)
        method_diag = diag[B4_YAMNET_METHOD_ID]
        for sec in ("00", "01", "02"):
            self.assertIn(f"section_{sec}_normal", method_diag)
            self.assertIn(f"section_{sec}_anomaly", method_diag)
            self.assertIn(f"section_{sec}_Pooled_Development_AUCs", method_diag)
            aucs = method_diag[f"section_{sec}_Pooled_Development_AUCs"]
            self.assertEqual(aucs["recording_mean_roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
