"""Run the synthetic edge profiling gate check on candidate architectures."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tomllib

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.edge.profiling import (
    EdgeHardwareLimits,
    profile_candidate_architecture,
)
from argus.models.compact_cnn import (
    CompactCnnSpec,
    CompactSectionEncoder,
    load_compact_cnn_spec,
)


def main() -> int:
    config_path = PROJECT_ROOT / "configs/models/synthetic_edge_profile_gate_v1.toml"
    with config_path.open("rb") as f:
        cfg = tomllib.load(f)

    # Tensor shape
    t_shape = cfg["tensor_shape"]
    input_shape = (
        t_shape["batch_size"],
        t_shape["channels"],
        t_shape["time_frames"],
        t_shape["mel_bins"],
    )

    # Limits
    budget = cfg["hardware_budget"]
    limits = EdgeHardwareLimits(
        max_parameter_count=budget["max_parameter_count"],
        max_flash_bytes_int8=budget["max_flash_bytes_int8"],
        max_peak_ram_bytes_int8=budget["max_peak_ram_bytes_int8"],
        max_macs=budget["max_macs"],
        allow_unsupported_ops=budget["allow_unsupported_ops"],
    )

    # Instantiate B5 CompactSectionEncoder
    b5_config_path = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
    b5_spec = load_compact_cnn_spec(b5_config_path, PROJECT_ROOT)
    model = CompactSectionEncoder(b5_spec)

    print(f"=== Synthetic Edge Profiling Gate Check ({cfg['gate_id']}) ===")
    print(f"Candidate Architecture: {model.__class__.__name__}")
    print(f"Synthetic Input Tensor: {input_shape}")

    report = profile_candidate_architecture(model, input_shape=input_shape, limits=limits)

    print("\n--- Profile Results ---")
    print(f"Parameters:              {report.total_parameters:,} (Limit: {limits.max_parameter_count:,})")
    print(f"Flash Size (FP32):       {report.flash_bytes_fp32 / 1024:.2f} KiB")
    print(f"Flash Size (INT8):       {report.flash_bytes_int8 / 1024:.2f} KiB (Limit: {limits.max_flash_bytes_int8 / 1024:.2f} KiB)")
    print(f"Peak RAM Arena (INT8):   {report.peak_activation_ram_bytes_int8 / 1024:.2f} KiB (Limit: {limits.max_peak_ram_bytes_int8 / 1024:.2f} KiB)")
    print(f"Total MACs:              {report.total_macs:,} (Limit: {limits.max_macs:,})")
    print(f"Unsupported Operators:   {len(report.unsupported_operators)}")
    print(f"In-Memory ONNX Export:   {'SUCCESS' if report.onnx_export_success else 'FAILED'}")

    print("\n--- Gate Decision ---")
    if report.gate_passed:
        print("GATE STATUS: PASS (Model conforms to low-cost edge budget)")
        return 0
    else:
        print("GATE STATUS: FAIL")
        for v in report.gate_violations:
            print(f"  Violation: {v}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
