"""Unit and synthetic fixture tests for Day 40 Baseline B4 and Window Aggregation Ablation."""

from __future__ import annotations

import ast
from contextlib import ExitStack
import csv
from dataclasses import replace
import hashlib
from io import StringIO
import inspect
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np

from argus.evaluation.score_standardization import ScoreStandardizationLeakageError
from argus.models.pretrained_b4_development import (
    BASELINE_COMPARISON_COLUMNS,
    B4_CONTROL_DESCRIPTION,
    B4_CONTROL_STATUS,
    B4_PANNS_METHOD_ID,
    B4_YAMNET_METHOD_ID,
    _build_baseline_summary_row,
    compute_section02_window_diagnostic,
    load_b4_encoder_specs,
    load_day40_experiment_spec,
    regenerate_frozen_baseline_comparison,
    run_day40_pretrained_b4_and_window_ablation,
    verify_frozen_score_parity,
)
from argus.models.pretrained_embeddings import build_frozen_pretrained_encoder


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

    def test_config_and_module_describe_random_weight_controls(self) -> None:
        from argus.models import pretrained_b4_development

        payload = tomllib.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(payload["description"], B4_CONTROL_DESCRIPTION)
        self.assertEqual(payload["model_family"], "frozen_random_weight_topology_mahalanobis")
        self.assertIn(B4_CONTROL_DESCRIPTION, pretrained_b4_development.__doc__)
        for encoder in payload["encoders"].values():
            self.assertEqual(encoder["description"], B4_CONTROL_DESCRIPTION)
            self.assertEqual(encoder["weights_provenance"], "deterministic_frozen_init:seed_22082026")
            self.assertIn("topology_source", encoder)
            self.assertNotIn("pretrained_source", encoder)
            self.assertNotIn("checkpoint_path", encoder)

    def test_configured_random_weight_controls_need_no_checkpoint(self) -> None:
        for spec in load_b4_encoder_specs(MODEL_CONFIG):
            with self.subTest(encoder_id=spec.encoder_id):
                self.assertEqual(spec.random_seed, 22082026)
                self.assertEqual(spec.base_channels, 32)
                self.assertIsNone(spec.checkpoint_path)
                self.assertIsNone(spec.expected_checkpoint_sha256)
                encoder, governance = build_frozen_pretrained_encoder(spec)
                self.assertEqual(governance.weights_provenance, "deterministic_frozen_init:seed_22082026")
                self.assertEqual(governance.trainable_parameter_count, 0)
                self.assertFalse(encoder.training)
                _, repeated_governance = build_frozen_pretrained_encoder(spec)
                self.assertEqual(
                    governance.weights_fingerprint_sha256,
                    repeated_governance.weights_fingerprint_sha256,
                )

    def test_summary_join_keeps_method_and_role_metrics_distinct(self) -> None:
        spec = load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT)
        metrics = list(csv.DictReader(StringIO(spec.b4_section_metrics_csv.read_text(encoding="utf-8"))))
        expected_auc = {
            (B4_YAMNET_METHOD_ID, "model_selection_source"): 0.4486111111111111,
            (B4_PANNS_METHOD_ID, "model_selection_source"): 0.56,
            (B4_YAMNET_METHOD_ID, "threshold_calibration_source"): 0.4847222222222223,
            (B4_PANNS_METHOD_ID, "threshold_calibration_source"): 0.5638888888888889,
        }
        for ordered_metrics in (metrics, list(reversed(metrics))):
            for (method_id, role), auc in expected_auc.items():
                with self.subTest(method_id=method_id, role=role):
                    row = _build_baseline_summary_row(
                        role, "B4", method_id, B4_CONTROL_STATUS, ordered_metrics,
                        0, False, B4_CONTROL_DESCRIPTION,
                    )
                    self.assertAlmostEqual(row["overall_roc_auc"], auc, places=12)
                    for section in ("00", "01", "02"):
                        source = next(
                            metric for metric in metrics
                            if metric["method_id"] == method_id
                            and metric["split_role"] == role
                            and metric["section"] == section
                        )
                        self.assertEqual(row[f"section_{section}_roc_auc"], float(source["roc_auc"]))

    def test_table_only_repair_is_idempotent_and_preserves_other_baselines(self) -> None:
        spec = load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT)
        metric_bytes = spec.b4_section_metrics_csv.read_bytes()
        original = list(csv.DictReader(StringIO(spec.baseline_comparison_csv.read_text(encoding="utf-8"))))
        for row in original:
            if row["method_id"] in {B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID}:
                row["overall_roc_auc"] = "0.999"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metric_path = root / "b4_section_metrics.csv"
            table_path = root / "frozen_baseline_comparison.csv"
            metric_path.write_bytes(metric_bytes)
            stream = StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=BASELINE_COMPARISON_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(original)
            table_path.write_text(stream.getvalue(), encoding="utf-8")
            with patch(
                "argus.models.pretrained_b4_development.build_frozen_pretrained_encoder",
                side_effect=AssertionError("Table-only repair must not execute encoders"),
            ):
                receipt = regenerate_frozen_baseline_comparison(metric_path, table_path)
                first_bytes = table_path.read_bytes()
                repeated = regenerate_frozen_baseline_comparison(metric_path, table_path)
            repaired = list(csv.DictReader(StringIO(first_bytes.decode("utf-8"))))
            self.assertEqual(len(repaired), len(original))
            self.assertEqual(receipt["b4_rows_updated"], 4)
            self.assertEqual(receipt, repeated)
            self.assertEqual(first_bytes, table_path.read_bytes())
            self.assertEqual(receipt["baseline_comparison_sha256"], hashlib.sha256(first_bytes).hexdigest())
            self.assertEqual(metric_path.read_bytes(), metric_bytes)
            self.assertEqual(
                [row for row in repaired if not row["baseline_id"].startswith("B4-")],
                [row for row in original if not row["baseline_id"].startswith("B4-")],
            )
            metrics = {
                (row["method_id"], row["split_role"], row["section"]): row
                for row in csv.DictReader(StringIO(metric_bytes.decode("utf-8")))
            }
            for row in repaired:
                if row["method_id"] in {B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID}:
                    source = metrics[(row["method_id"], row["split_role"], "overall")]
                    self.assertEqual(float(row["overall_roc_auc"]), float(source["roc_auc"]))
                    self.assertEqual(row["method_status"], B4_CONTROL_STATUS)
                    self.assertIn(B4_CONTROL_DESCRIPTION, row["interpretation"])
                    previous = next(
                        item for item in original
                        if item["method_id"] == row["method_id"] and item["split_role"] == row["split_role"]
                    )
                    self.assertEqual(row["parameter_count"], previous["parameter_count"])
                    self.assertEqual(row["edge_mcu_gate_passed"], previous["edge_mcu_gate_passed"])

    def test_table_only_repair_rejects_missing_or_duplicate_metrics_before_writing(self) -> None:
        spec = load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT)
        metric_lines = spec.b4_section_metrics_csv.read_text(encoding="utf-8").splitlines(keepends=True)
        table_bytes = spec.baseline_comparison_csv.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metric_path = root / "b4_section_metrics.csv"
            table_path = root / "frozen_baseline_comparison.csv"
            table_path.write_bytes(table_bytes)
            for lines in (metric_lines[:-1], [*metric_lines, metric_lines[1]]):
                metric_path.write_text("".join(lines), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unique, complete"):
                    regenerate_frozen_baseline_comparison(metric_path, table_path)
                self.assertEqual(table_path.read_bytes(), table_bytes)

    def test_full_replay_rejects_historical_fit_roles_before_cache_access(self) -> None:
        with patch(
            "argus.models.pretrained_b4_development._require_hash",
            side_effect=AssertionError("Forbidden fit roles must fail before cache access"),
        ), self.assertRaisesRegex(ScoreStandardizationLeakageError, "ADR-009"):
            run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)

    def test_cli_table_only_mode_never_calls_the_full_experiment(self) -> None:
        script = PROJECT_ROOT / "scripts/run_pretrained_baseline.py"
        spec = load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT)
        with patch(
            "argus.models.pretrained_b4_development.regenerate_frozen_baseline_comparison",
            return_value={"b4_rows_updated": 4, "baseline_comparison_sha256": "0" * 64},
        ) as regenerate, patch(
            "argus.models.pretrained_b4_development.run_day40_pretrained_b4_and_window_ablation",
            side_effect=AssertionError("Table-only CLI must not run an experiment"),
        ) as experiment, patch(
            "sys.argv", [str(script), "--verify-table-only", "--config", str(EXP_CONFIG), "--repository-root", str(PROJECT_ROOT)]
        ), patch("sys.stdout", new_callable=StringIO) as stdout:
            with self.assertRaises(SystemExit) as exit_result:
                runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(exit_result.exception.code, 0)
            self.assertIn("B4 table-only repair: 4 rows", stdout.getvalue())
        regenerate.assert_called_once_with(spec.b4_section_metrics_csv, spec.baseline_comparison_csv)
        experiment.assert_not_called()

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


class Day40CommittedBuilderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.commit = "a" * 40
        self.spec = replace(
            load_day40_experiment_spec(EXP_CONFIG, PROJECT_ROOT),
            standardizer_fit_roles=("model_train_source_normal",),
        )
        self.builder_bytes = {
            path: (PROJECT_ROOT / path).read_bytes()
            for path in (
                "src/argus/models/pretrained_b4_development.py",
                "scripts/run_pretrained_baseline.py",
            )
        }
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch(
            "argus.models.pretrained_b4_development.load_day40_experiment_spec",
            return_value=self.spec,
        ))
        self.git_state = self.stack.enter_context(patch(
            "argus.models.pretrained_b4_development._git_state",
            return_value={"git_commit": self.commit, "working_tree_clean": True},
        ))
        self.git_run = self.stack.enter_context(patch(
            "argus.models.pretrained_b4_development.subprocess.run",
            side_effect=self._committed_builder,
        ))
        self.unsafe_calls = {
            name: self.stack.enter_context(patch(
                f"argus.models.pretrained_b4_development.{name}",
                side_effect=AssertionError(f"Provenance tests must not call {name}"),
            ))
            for name in (
                "_require_hash",
                "load_and_validate_lineage",
                "load_logmel_cache",
                "load_day12_cache",
                "fit_streaming_standardizer",
                "compute_all_window_scores_b1",
                "compute_all_window_scores_b3",
                "compute_all_window_scores_b4",
                "build_frozen_pretrained_encoder",
                "_atomic_write_text",
            )
        }

    def _committed_builder(
        self, arguments: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        path = arguments[2].split(":", 1)[1]
        self.assertEqual(arguments, ["git", "show", f"{self.commit}:{path}"])
        self.assertEqual(
            kwargs, {"cwd": PROJECT_ROOT, "check": True, "capture_output": True}
        )
        return subprocess.CompletedProcess(arguments, 0, stdout=self.builder_bytes[path])

    def _assert_no_input_access(self) -> None:
        for name, mocked in self.unsafe_calls.items():
            with self.subTest(operation=name):
                mocked.assert_not_called()

    def test_git_state_explicitly_includes_untracked_files(self) -> None:
        from argus.models.ocsvm import _git_state

        for status in ("", "?? synthetic_untracked_builder.py\n"):
            with self.subTest(status=status):
                self.git_run.reset_mock()
                self.git_run.side_effect = (
                    subprocess.CompletedProcess([], 0, stdout=self.commit + "\n"),
                    subprocess.CompletedProcess([], 0, stdout=status),
                )
                state = _git_state(PROJECT_ROOT)
                self.assertEqual(state["git_commit"], self.commit)
                self.assertEqual(state["working_tree_clean"], not status)
                self.git_run.assert_any_call(
                    ["git", "status", "--porcelain", "--untracked-files=all"],
                    cwd=PROJECT_ROOT, check=True, capture_output=True, text=True,
                )
        self._assert_no_input_access()

    def test_dirty_or_unknown_tree_fails_before_input_access(self) -> None:
        for clean in (False, None, "clean"):
            with self.subTest(working_tree_clean=clean):
                self.git_state.return_value = {
                    "git_commit": self.commit, "working_tree_clean": clean,
                }
                with self.assertRaisesRegex(ValueError, "clean working tree"):
                    run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self.git_run.assert_not_called()
        self._assert_no_input_access()

    def test_invalid_commit_fails_before_input_access(self) -> None:
        for commit in ("", "HEAD", "a" * 39, "g" * 40, None):
            with self.subTest(commit=commit):
                self.git_state.return_value = {
                    "git_commit": commit, "working_tree_clean": True,
                }
                with self.assertRaisesRegex(ValueError, "full hexadecimal"):
                    run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self.git_run.assert_not_called()
        self._assert_no_input_access()

    def test_git_failure_fails_before_input_access(self) -> None:
        self.git_state.side_effect = subprocess.CalledProcessError(
            128, ["git", "rev-parse", "HEAD"]
        )
        with self.assertRaises(subprocess.CalledProcessError):
            run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self.git_run.assert_not_called()
        self._assert_no_input_access()

    def test_wrong_checkout_fails_before_input_access(self) -> None:
        with self.assertRaisesRegex(ValueError, "loaded Day 40 builder"):
            run_day40_pretrained_b4_and_window_ablation(
                EXP_CONFIG, PROJECT_ROOT / "synthetic_wrong_checkout"
            )
        self.git_state.assert_not_called()
        self.git_run.assert_not_called()
        self._assert_no_input_access()

    def test_missing_builder_or_cli_fails_before_input_access(self) -> None:
        for missing in self.builder_bytes:
            with self.subTest(path=missing):
                def committed(
                    arguments: list[str], **kwargs: object
                ) -> subprocess.CompletedProcess[bytes]:
                    if arguments[2] == f"{self.commit}:{missing}":
                        raise subprocess.CalledProcessError(128, arguments)
                    return self._committed_builder(arguments, **kwargs)

                self.git_run.side_effect = committed
                with self.assertRaises(subprocess.CalledProcessError):
                    run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self._assert_no_input_access()

    def test_mismatched_builder_or_cli_fails_before_input_access(self) -> None:
        for mismatched in self.builder_bytes:
            with self.subTest(path=mismatched):
                def committed(
                    arguments: list[str], **kwargs: object
                ) -> subprocess.CompletedProcess[bytes]:
                    result = self._committed_builder(arguments, **kwargs)
                    if arguments[2] == f"{self.commit}:{mismatched}":
                        result.stdout = b"synthetic different source\n"
                    return result

                self.git_run.side_effect = committed
                with self.assertRaisesRegex(ValueError, "does not match commit"):
                    run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self._assert_no_input_access()

    def test_verified_start_commit_is_captured_before_input_access(self) -> None:
        self.git_state.side_effect = (
            {"git_commit": self.commit, "working_tree_clean": True},
            {"git_commit": "b" * 40, "working_tree_clean": True},
        )
        self.unsafe_calls["_require_hash"].side_effect = RuntimeError(
            "Stop before frozen input access"
        )
        with self.assertRaisesRegex(RuntimeError, "Stop before frozen input access"):
            run_day40_pretrained_b4_and_window_ablation(EXP_CONFIG, PROJECT_ROOT)
        self.git_state.assert_called_once_with(PROJECT_ROOT)
        self.assertEqual(self.git_run.call_count, len(self.builder_bytes))
        self.unsafe_calls["_require_hash"].assert_called_once()
        for name, mocked in self.unsafe_calls.items():
            if name != "_require_hash":
                mocked.assert_not_called()

    def test_report_uses_only_the_captured_start_commit(self) -> None:
        function = ast.parse(inspect.getsource(
            run_day40_pretrained_b4_and_window_ablation
        )).body[0]
        assignments = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "commit"
                    for target in node.targets)
        ]
        self.assertEqual(len(assignments), 1)
        captured = assignments[0]
        self.assertIsInstance(captured.value, ast.Subscript)
        self.assertEqual(captured.value.value.id, "git_state")
        self.assertEqual(captured.value.slice.value, "git_commit")
        first_input = min(
            node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "_require_hash"
        )
        self.assertLess(captured.lineno, first_input)
        payload = next(
            node.value for node in ast.walk(function)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "report_payload"
                    for target in node.targets)
        )
        commit_value = next(
            value for key, value in zip(payload.keys, payload.values, strict=True)
            if isinstance(key, ast.Constant) and key.value == "git_commit"
        )
        self.assertIsInstance(commit_value, ast.Name)
        self.assertEqual(commit_value.id, "commit")
        self._assert_no_input_access()

    def test_full_cli_rejects_dirty_code_before_input_access(self) -> None:
        script = PROJECT_ROOT / "scripts/run_pretrained_baseline.py"
        self.git_state.return_value = {
            "git_commit": self.commit, "working_tree_clean": False,
        }
        with patch("sys.argv", [
            str(script), "--config", str(EXP_CONFIG),
            "--repository-root", str(PROJECT_ROOT),
        ]), self.assertRaisesRegex(ValueError, "clean working tree"):
            runpy.run_path(str(script), run_name="__main__")
        self.git_run.assert_not_called()
        self._assert_no_input_access()

    def test_original_day40_receipt_is_not_reanchored(self) -> None:
        receipt_bytes = self.spec.report_json.read_bytes()
        self.assertEqual(
            hashlib.sha256(receipt_bytes).hexdigest(),
            "b5d3279f1fa238537b63272206b234cfa13930b2cec07e08633fbc59f6776908",
        )
        self.assertEqual(
            json.loads(receipt_bytes)["git_commit"],
            "a473eca897e53be84dc661b137e04c949a3e9673",
        )
        self._assert_no_input_access()


if __name__ == "__main__":
    unittest.main()
