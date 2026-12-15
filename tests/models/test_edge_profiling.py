"""Unit tests for the synthetic edge profiling gate."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch
from torch import nn

from argus.edge.profiling import (
    EdgeHardwareLimits,
    profile_candidate_architecture,
)
from argus.models.compact_cnn import (
    CompactSectionEncoder,
    load_compact_cnn_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class UnsupportedCustomOp(nn.Module):
    """Unsupported non-linear operator representing an unquantizable layer."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.special.erf(x)


class DeliberatelyOversizedModel(nn.Module):
    """Model that exceeds edge RAM and parameter limits without host OOM."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.unsupported = UnsupportedCustomOp()
        self.pool = nn.AdaptiveAvgPool2d((10, 10))
        self.fc = nn.Linear(16 * 10 * 10, 60_000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.unsupported(self.conv(x))).flatten(1))


class EdgeProfilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.b5_config_path = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
        cls.b5_spec = load_compact_cnn_spec(cls.b5_config_path, PROJECT_ROOT)

    def test_b5_conforms_to_edge_hardware_limits(self) -> None:
        model = CompactSectionEncoder(self.b5_spec)
        limits = EdgeHardwareLimits(
            max_parameter_count=100_000,
            max_flash_bytes_int8=128 * 1024,
            max_peak_ram_bytes_int8=256 * 1024,
            max_macs=50_000_000,
            allow_unsupported_ops=False,
        )
        report = profile_candidate_architecture(
            model,
            input_shape=(1, 1, 198, 64),
            limits=limits,
        )

        self.assertTrue(report.gate_passed)
        self.assertEqual(len(report.gate_violations), 0)
        self.assertEqual(report.total_parameters, 45_131)
        self.assertLess(report.flash_bytes_int8, limits.max_flash_bytes_int8)
        self.assertLess(report.peak_activation_ram_bytes_int8, limits.max_peak_ram_bytes_int8)
        self.assertLess(report.total_macs, limits.max_macs)
        self.assertEqual(len(report.unsupported_operators), 0)
        self.assertTrue(report.onnx_export_success)

    def test_oversized_model_fails_edge_gate(self) -> None:
        bad_model = DeliberatelyOversizedModel()
        limits = EdgeHardwareLimits(
            max_parameter_count=50_000,
            max_flash_bytes_int8=64 * 1024,
            max_peak_ram_bytes_int8=128 * 1024,
            max_macs=10_000_000,
            allow_unsupported_ops=False,
        )
        report = profile_candidate_architecture(
            bad_model,
            input_shape=(1, 1, 198, 64),
            limits=limits,
        )

        self.assertFalse(report.gate_passed)
        self.assertGreater(len(report.gate_violations), 0)
        # Check that unsupported operator was detected
        self.assertTrue(any("Unsupported INT8 operators" in v for v in report.gate_violations))
        # Check that parameter count limit was triggered
        self.assertTrue(any("Parameter count" in v for v in report.gate_violations))

    def test_zero_disk_artifacts_produced(self) -> None:
        # No project-produced .onnx artifact may exist. Third-party packages
        # vendored under gitignored runtime overlays ship their own fixture
        # .onnx files; those are dependency test data, not project exports.
        excluded_roots = (".venv", ".venv-recovery", ".runtime", "tmp", ".git")
        project_onnx = [
            path
            for path in PROJECT_ROOT.glob("**/*.onnx")
            if not any(
                part.startswith(excluded_roots) for part in path.relative_to(PROJECT_ROOT).parts
            )
        ]
        self.assertEqual(
            len(project_onnx), 0, f"Project must not export .onnx artifacts: {project_onnx[:5]}"
        )


if __name__ == "__main__":
    unittest.main()
