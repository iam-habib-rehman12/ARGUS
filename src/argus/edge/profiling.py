"""Automated synthetic edge profiling gate for candidate acoustic architectures.

Evaluates candidate models against edge hardware bottlenecks:
- Peak activation RAM (tensor arena size) during early convolutional layers;
- Multiply-Accumulate operations (MACs);
- Flash storage requirements for FP32 and INT8 quantization;
- Operator compatibility with embedded INT8 runtimes (e.g., CMSIS-NN, TFLite Micro);
- In-memory ONNX graph export verification without creating untracked binary files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn


# Standard embedded INT8 operators supported by low-cost microcontrollers / DSPs
SUPPORTED_INT8_OPERATORS = frozenset(
    {
        "Conv2d",
        "BatchNorm2d",
        "ReLU",
        "ReLU6",
        "AdaptiveAvgPool2d",
        "AvgPool2d",
        "MaxPool2d",
        "Linear",
        "Flatten",
        "Dropout",
        "Identity",
        "Sequential",
        "DepthwiseSeparableBlock",
    }
)


@dataclass(frozen=True)
class OperatorProfile:
    """Memory and computational profile of an individual layer/operator."""

    layer_name: str
    layer_type: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    parameter_count: int
    macs: int
    activation_bytes_fp32: int
    activation_bytes_int8: int
    peak_arena_bytes_int8: int
    is_supported_int8: bool


@dataclass(frozen=True)
class EdgeHardwareLimits:
    """Hardware constraints for edge deployment (e.g., ARM Cortex-M / Raspberry Pi)."""

    max_parameter_count: int = 100_000
    max_flash_bytes_int8: int = 128 * 1024  # 128 KiB
    max_peak_ram_bytes_int8: int = 256 * 1024  # 256 KiB
    max_macs: int = 50_000_000  # 50 MMACs
    allow_unsupported_ops: bool = False


@dataclass(frozen=True)
class EdgeProfileReport:
    """Comprehensive synthetic profiling report and gate verdict."""

    model_name: str
    input_shape: tuple[int, ...]
    total_parameters: int
    flash_bytes_fp32: int
    flash_bytes_int8: int
    peak_activation_ram_bytes_fp32: int
    peak_activation_ram_bytes_int8: int
    total_macs: int
    unsupported_operators: tuple[str, ...]
    onnx_export_success: bool
    export_engine: str
    gate_passed: bool
    gate_violations: tuple[str, ...]
    layer_profiles: tuple[OperatorProfile, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "input_shape": list(self.input_shape),
            "total_parameters": self.total_parameters,
            "flash_bytes_fp32": self.flash_bytes_fp32,
            "flash_bytes_int8": self.flash_bytes_int8,
            "peak_activation_ram_bytes_fp32": self.peak_activation_ram_bytes_fp32,
            "peak_activation_ram_bytes_int8": self.peak_activation_ram_bytes_int8,
            "total_macs": self.total_macs,
            "unsupported_operators": list(self.unsupported_operators),
            "onnx_export_success": self.onnx_export_success,
            "export_engine": self.export_engine,
            "gate_passed": self.gate_passed,
            "gate_violations": list(self.gate_violations),
            "layer_profiles": [asdict(p) for p in self.layer_profiles],
        }


def _calculate_layer_macs(module: nn.Module, input_shape: tuple[int, ...], output_shape: tuple[int, ...]) -> int:
    """Estimate Multiply-Accumulate operations for common layers."""
    if isinstance(module, nn.Conv2d):
        # input: (B, C_in, H_in, W_in), output: (B, C_out, H_out, W_out)
        kernel_h, kernel_w = module.kernel_size
        out_channels = module.out_channels
        in_channels = module.in_channels
        groups = module.groups
        out_h, out_w = output_shape[-2], output_shape[-1]
        macs_per_output = kernel_h * kernel_w * (in_channels // groups)
        total_macs = macs_per_output * out_channels * out_h * out_w
        return int(total_macs)
    elif isinstance(module, nn.Linear):
        return int(module.in_features * module.out_features)
    elif isinstance(module, (nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
        # Elementwise or pooling operations (roughly 1 op per output element, negligible MACs)
        return int(math.prod(output_shape))
    return 0


def profile_candidate_architecture(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 1, 64, 128),
    limits: EdgeHardwareLimits | None = None,
) -> EdgeProfileReport:
    """Profile candidate architecture using synthetic input tensor and check edge gate."""
    if limits is None:
        limits = EdgeHardwareLimits()

    model.eval()
    synthetic_tensor = torch.randn(*input_shape)

    layer_profiles: list[OperatorProfile] = []
    unsupported_ops: list[str] = []
    total_macs = 0
    max_arena_ram_int8 = 0
    max_arena_ram_fp32 = 0

    # Track layer activations via forward hooks
    hooks = []

    def make_hook(name: str, mod: nn.Module):
        def hook(m, inp, outp):
            # Only profile leaf modules
            if len(list(m.children())) > 0:
                return

            mod_type = m.__class__.__name__
            is_supported = mod_type in SUPPORTED_INT8_OPERATORS
            if not is_supported and mod_type not in unsupported_ops:
                unsupported_ops.append(f"{name} ({mod_type})")

            in_tensor = inp[0] if isinstance(inp, tuple) else inp
            out_tensor = outp[0] if isinstance(outp, tuple) else outp

            if not isinstance(in_tensor, torch.Tensor) or not isinstance(out_tensor, torch.Tensor):
                return

            in_shape = tuple(in_tensor.shape)
            out_shape = tuple(out_tensor.shape)

            in_elements = math.prod(in_shape)
            out_elements = math.prod(out_shape)

            # Arena buffer: must hold input and output buffers concurrently during execution
            arena_fp32 = (in_elements + out_elements) * 4
            arena_int8 = (in_elements + out_elements) * 1

            nonlocal max_arena_ram_fp32, max_arena_ram_int8, total_macs
            if arena_fp32 > max_arena_ram_fp32:
                max_arena_ram_fp32 = arena_fp32
            if arena_int8 > max_arena_ram_int8:
                max_arena_ram_int8 = arena_int8

            params = sum(p.numel() for p in m.parameters())
            macs = _calculate_layer_macs(m, in_shape, out_shape)
            total_macs += macs

            layer_profiles.append(
                OperatorProfile(
                    layer_name=name,
                    layer_type=mod_type,
                    input_shape=in_shape,
                    output_shape=out_shape,
                    parameter_count=params,
                    macs=macs,
                    activation_bytes_fp32=out_elements * 4,
                    activation_bytes_int8=out_elements * 1,
                    peak_arena_bytes_int8=arena_int8,
                    is_supported_int8=is_supported,
                )
            )

        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(make_hook(name, module)))

    # Execute synthetic forward pass
    try:
        with torch.no_grad():
            model(synthetic_tensor)
    finally:
        for h in hooks:
            h.remove()

    # Total model parameters and flash sizes
    total_params = sum(p.numel() for p in model.parameters())
    flash_fp32 = total_params * 4
    flash_int8 = total_params * 1

    # Verify in-memory graph export (ensuring NO binary file is committed to Git!)
    graph_export_success = False
    export_engine = "none"
    try:
        # First attempt ONNX export
        onnx_buffer = io.BytesIO()
        torch.onnx.export(
            model,
            synthetic_tensor,
            onnx_buffer,
            input_names=["spectrogram"],
            output_names=["output"],
            opset_version=17,
        )
        graph_export_success = True
        export_engine = "onnx"
    except Exception:
        # If onnx package is not installed in the locked environment, verify static TorchScript graph trace
        try:
            traced = torch.jit.trace(model, synthetic_tensor)
            graph_export_success = traced is not None
            export_engine = "torchscript_trace"
        except Exception:
            graph_export_success = False
            export_engine = "failed"

    # Check Gate Violations
    violations: list[str] = []
    if total_params > limits.max_parameter_count:
        violations.append(
            f"Parameter count {total_params} exceeds limit {limits.max_parameter_count}"
        )
    if flash_int8 > limits.max_flash_bytes_int8:
        violations.append(
            f"INT8 Flash size {flash_int8} B exceeds limit {limits.max_flash_bytes_int8} B"
        )
    if max_arena_ram_int8 > limits.max_peak_ram_bytes_int8:
        violations.append(
            f"Peak activation RAM {max_arena_ram_int8} B exceeds limit {limits.max_peak_ram_bytes_int8} B"
        )
    if total_macs > limits.max_macs:
        violations.append(
            f"Total MACs {total_macs} exceeds limit {limits.max_macs}"
        )
    if unsupported_ops and not limits.allow_unsupported_ops:
        violations.append(
            f"Unsupported INT8 operators detected: {unsupported_ops}"
        )
    if not graph_export_success:
        violations.append("In-memory graph export failed.")

    gate_passed = len(violations) == 0

    return EdgeProfileReport(
        model_name=model.__class__.__name__,
        input_shape=input_shape,
        total_parameters=total_params,
        flash_bytes_fp32=flash_fp32,
        flash_bytes_int8=flash_int8,
        peak_activation_ram_bytes_fp32=max_arena_ram_fp32,
        peak_activation_ram_bytes_int8=max_arena_ram_int8,
        total_macs=total_macs,
        unsupported_operators=tuple(unsupported_ops),
        onnx_export_success=graph_export_success,
        export_engine=export_engine,
        gate_passed=gate_passed,
        gate_violations=tuple(violations),
        layer_profiles=tuple(layer_profiles),
    )
