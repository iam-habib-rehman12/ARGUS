"""In-memory FP32 vs INT8 quantization and numerical parity engine (PSD §25, Group H, ER-12).

Implements embedded edge deployment preparation without writing binary `.onnx` or `.pt`
files to the working tree (preserving the Clean-Working-Tree Invariant):

1. `fold_batch_norm_into_conv(model)`:
   Exact analytical folding of frozen `BatchNorm2d` parameters into preceding `Conv2d`
   weights and biases on a detached `eval()` copy of `CompactSectionEncoder`.
2. `quantize_encoder_int8_per_channel(model, quantize_activations=True)`:
   Applies symmetric per-output-channel `int8` ([-127, 127]) quantization to all
   `Conv2d` and `Linear` weights (with per-tensor 8-bit dynamic activation quantization),
   recording exact `int8` weight byte counts vs `float32` byte counts.
3. `evaluate_fp32_int8_parity(...)`:
   Measures embedding cosine similarity, maximum absolute embedding error, weight
   compression ratio, and Ledoit-Wolf Mahalanobis ROC-AUC / pAUC@0.1 metric drift
   against the PSD §25 acceptance tolerances (`cosine_similarity >= 0.995`,
   `abs(roc_auc_drift) <= 0.02`).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import io
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary
from argus.models.compact_cnn import (
    CompactSectionEncoder,
    SectionReference,
    fit_section_references,
    score_known_sections,
)


FORBIDDEN_PARITY_ROLES = frozenset(
    {
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)


class QuantizationGovernanceError(ValueError):
    """Raised when protected holdout roles are passed to quantization parity evaluation."""


@dataclass(frozen=True)
class QuantizationParityLimits:
    """Acceptance thresholds for PSD §25 (Experiment Group H: Compression & Quantisation)."""

    min_bn_fold_cosine_similarity: float = 0.99999
    max_bn_fold_abs_error: float = 1.0e-4
    min_int8_cosine_similarity: float = 0.995
    max_roc_auc_drift: float = 0.02
    max_pauc_drift: float = 0.02
    min_compression_ratio: float = 3.0


@dataclass(frozen=True)
class QuantizationParityReport:
    """Summary of in-memory FP32 vs BN-Folded FP32 vs INT8 numerical and metric parity."""

    model_name: str
    parameter_count: int
    fp32_weight_bytes: int
    int8_weight_bytes_with_scales: int
    compression_ratio: float
    torchscript_in_memory_export_ok: bool
    torchscript_serialized_bytes: int
    bn_fold_max_abs_error: float
    bn_fold_mean_cosine_similarity: float
    int8_mean_cosine_similarity: float
    int8_min_cosine_similarity: float
    int8_max_abs_embedding_error: float
    fp32_roc_auc: float
    int8_roc_auc: float
    roc_auc_drift: float
    fp32_pauc_at_0_1: float
    int8_pauc_at_0_1: float
    pauc_drift: float
    gate_passed: bool
    gate_violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gate_violations"] = list(self.gate_violations)
        return payload


def _fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Analytically fuse a frozen eval-mode Conv2d and BatchNorm2d into a single Conv2d."""
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
        dtype=conv.weight.dtype,
        device=conv.weight.device,
    )
    fused.eval()

    with torch.no_grad():
        w = conv.weight.detach().clone().to(torch.float64)
        if conv.bias is not None:
            b = conv.bias.detach().clone().to(torch.float64)
        else:
            b = torch.zeros(conv.out_channels, dtype=torch.float64, device=w.device)

        mean = bn.running_mean.detach().clone().to(torch.float64)
        var = bn.running_var.detach().clone().to(torch.float64)
        gamma = bn.weight.detach().clone().to(torch.float64)
        beta = bn.bias.detach().clone().to(torch.float64)
        eps = float(bn.eps)

        scale = gamma / torch.sqrt(var + eps)
        fused_weight = w * scale.reshape(-1, 1, 1, 1)
        fused_bias = (b - mean) * scale + beta

        fused.weight.copy_(fused_weight.to(conv.weight.dtype))
        assert fused.bias is not None
        fused.bias.copy_(fused_bias.to(conv.weight.dtype))

    for param in fused.parameters():
        param.requires_grad_(False)
    return fused


def _fold_sequential_conv_bn(seq: nn.Sequential) -> nn.Sequential:
    """Fold adjacent (Conv2d, BatchNorm2d) pairs inside an nn.Sequential container."""
    children = [_fold_module_recursive(child) for child in seq.children()]
    new_layers: list[nn.Module] = []
    idx = 0
    while idx < len(children):
        current = children[idx]
        if (
            idx + 1 < len(children)
            and isinstance(current, nn.Conv2d)
            and isinstance(children[idx + 1], nn.BatchNorm2d)
        ):
            new_layers.append(_fuse_conv_and_bn(current, children[idx + 1]))
            idx += 2
        else:
            new_layers.append(current)
            idx += 1
    folded = nn.Sequential(*new_layers)
    folded.eval()
    return folded


def _fold_module_recursive(module: nn.Module) -> nn.Module:
    if isinstance(module, nn.Sequential):
        return _fold_sequential_conv_bn(module)
    for name, child in list(module.named_children()):
        setattr(module, name, _fold_module_recursive(child))
    return module


def fold_batch_norm_into_conv(model: nn.Module) -> nn.Module:
    """Return a deep-copied, frozen eval model with all Conv2d+BatchNorm2d pairs fused."""
    cloned = copy.deepcopy(model)
    cloned.eval()
    folded = _fold_module_recursive(cloned)
    folded.eval()
    for param in folded.parameters():
        param.requires_grad_(False)
    return folded


def _quantize_tensor_per_channel_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 weight quantization on axis 0.

    Returns `(int8_weight, scale_fp32, dequantized_fp32_weight)`.
    """
    with torch.no_grad():
        w_f32 = weight.detach().to(torch.float32)
        flat = w_f32.reshape(w_f32.shape[0], -1)
        max_abs = torch.amax(torch.abs(flat), dim=1)
        scale = torch.clamp(max_abs / 127.0, min=1.0e-8)
        shape_broadcast = [w_f32.shape[0]] + [1] * (w_f32.ndim - 1)
        scale_view = scale.reshape(*shape_broadcast)
        q_int8 = torch.clamp(
            torch.round(w_f32 / scale_view), min=-127.0, max=127.0
        ).to(torch.int8)
        dequant = q_int8.to(torch.float32) * scale_view
        return q_int8, scale, dequant


class _DynamicActivationInt8Hook:
    """Forward pre-hook that simulates 8-bit dynamic activation quantization per tensor."""

    def __call__(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return inputs
        x = inputs[0]
        with torch.no_grad():
            max_abs = torch.amax(torch.abs(x))
            if max_abs <= 1.0e-8:
                return inputs
            scale = max_abs / 127.0
            q_x = torch.clamp(torch.round(x / scale), min=-127.0, max=127.0) * scale
            return (q_x, *inputs[1:])


def quantize_encoder_int8_in_memory(
    model: nn.Module,
    *,
    quantize_activations: bool = True,
) -> tuple[nn.Module, int, int]:
    """Create a BN-folded INT8-quantized encoder copy in memory.

    Returns `(int8_model, fp32_weight_bytes, int8_weight_bytes_with_scales)`.
    """
    fp32_weight_bytes = int(sum(p.numel() * 4 for p in model.parameters()))
    folded = fold_batch_norm_into_conv(model)
    int8_bytes = 0

    for module in folded.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            q_w, scale, dequant_w = _quantize_tensor_per_channel_int8(module.weight)
            with torch.no_grad():
                module.weight.copy_(dequant_w)
            # 1 byte per int8 weight + 4 bytes per output-channel scale + 4 bytes per bias
            int8_bytes += int(q_w.numel() * 1 + scale.numel() * 4)
            if module.bias is not None:
                int8_bytes += int(module.bias.numel() * 4)
            if quantize_activations:
                module.register_forward_pre_hook(_DynamicActivationInt8Hook())
        elif isinstance(module, nn.BatchNorm2d):
            int8_bytes += int(sum(p.numel() * 4 for p in module.parameters()))

    folded.eval()
    for param in folded.parameters():
        param.requires_grad_(False)
    return folded, fp32_weight_bytes, int8_bytes


def _extract_embeddings(
    model: nn.Module,
    standardized_inputs: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, standardized_inputs.shape[0], batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(
                    standardized_inputs[start : start + batch_size], dtype=np.float32
                )
            )
            if hasattr(model, "encode"):
                emb = model.encode(batch)
            else:
                out = model(batch)
                emb = out[1] if isinstance(out, tuple) else out
            outputs.append(emb.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outputs, axis=0)


def _rowwise_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=1)
    denom = np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1.0e-12
    )
    return num / denom


def evaluate_fp32_int8_parity(
    model: CompactSectionEncoder,
    train_standardized_inputs: np.ndarray,
    train_section_labels: np.ndarray,
    eval_standardized_inputs: np.ndarray,
    eval_section_labels: np.ndarray,
    eval_anomaly_labels: Sequence[int] | np.ndarray,
    *,
    train_split_roles: Sequence[str] | None = None,
    eval_split_roles: Sequence[str] | None = None,
    quantize_activations: bool = True,
    limits: QuantizationParityLimits | None = None,
    batch_size: int = 64,
) -> QuantizationParityReport:
    """Evaluate FP32 vs BN-folded FP32 vs INT8 numerical and anomaly-scoring parity.

    Strictly enforces zero access to protected holdout roles (`normal_validation_source`,
    `reserved_target_adaptation_normal`, `final_source_test`, `final_target_test`).
    """
    if limits is None:
        limits = QuantizationParityLimits()

    for role_seq in (train_split_roles, eval_split_roles):
        if role_seq is not None:
            for role in role_seq:
                if role in FORBIDDEN_PARITY_ROLES:
                    raise QuantizationGovernanceError(
                        f"Forbidden protected split role {role!r} passed to "
                        f"evaluate_fp32_int8_parity."
                    )
    if train_split_roles is not None and any(
        r != "model_train_source_normal" for r in train_split_roles
    ):
        raise QuantizationGovernanceError(
            "train_split_roles must contain strictly 'model_train_source_normal'"
        )

    model.eval()
    folded_fp32 = fold_batch_norm_into_conv(model)
    int8_model, fp32_bytes, int8_bytes = quantize_encoder_int8_in_memory(
        model, quantize_activations=quantize_activations
    )

    # In-memory TorchScript trace verification (zero disk files created)
    ts_ok = False
    ts_bytes = 0
    try:
        sample_tensor = torch.from_numpy(
            np.ascontiguousarray(eval_standardized_inputs[:1], dtype=np.float32)
        )
        traced = torch.jit.trace(folded_fp32, sample_tensor)
        buf = io.BytesIO()
        torch.jit.save(traced, buf)
        ts_bytes = len(buf.getvalue())
        ts_ok = ts_bytes > 0
    except Exception:
        ts_ok = False
        ts_bytes = 0

    fp32_train_emb = _extract_embeddings(model, train_standardized_inputs, batch_size)
    fp32_eval_emb = _extract_embeddings(model, eval_standardized_inputs, batch_size)
    folded_eval_emb = _extract_embeddings(
        folded_fp32, eval_standardized_inputs, batch_size
    )
    int8_train_emb = _extract_embeddings(
        int8_model, train_standardized_inputs, batch_size
    )
    int8_eval_emb = _extract_embeddings(
        int8_model, eval_standardized_inputs, batch_size
    )

    bn_fold_abs_err = float(np.max(np.abs(fp32_eval_emb - folded_eval_emb)))
    bn_fold_cos = float(
        np.mean(_rowwise_cosine_similarity(fp32_eval_emb, folded_eval_emb))
    )

    int8_cos_vec = _rowwise_cosine_similarity(fp32_eval_emb, int8_eval_emb)
    int8_mean_cos = float(np.mean(int8_cos_vec))
    int8_min_cos = float(np.min(int8_cos_vec))
    int8_max_abs_err = float(np.max(np.abs(fp32_eval_emb - int8_eval_emb)))

    # Fit Ledoit-Wolf section references on normal training embeddings for both FP32 & INT8
    emb_dim = int(fp32_train_emb.shape[1])
    fp32_refs: Mapping[str, SectionReference] = fit_section_references(
        fp32_train_emb, train_section_labels, emb_dim
    )
    int8_refs: Mapping[str, SectionReference] = fit_section_references(
        int8_train_emb, train_section_labels, emb_dim
    )

    fp32_scores = score_known_sections(
        fp32_eval_emb, eval_section_labels, fp32_refs, emb_dim
    )
    int8_scores = score_known_sections(
        int8_eval_emb, eval_section_labels, int8_refs, emb_dim
    )

    anom_labels = np.asarray(eval_anomaly_labels, dtype=np.int64)
    fp32_auc = float(roc_auc_binary(anom_labels, fp32_scores))
    int8_auc = float(roc_auc_binary(anom_labels, int8_scores))
    auc_drift = abs(fp32_auc - int8_auc)

    fp32_pauc = float(
        partial_roc_auc_binary(
            anom_labels, fp32_scores, maximum_false_positive_rate=0.10
        )["standardized_area"]
    )
    int8_pauc = float(
        partial_roc_auc_binary(
            anom_labels, int8_scores, maximum_false_positive_rate=0.10
        )["standardized_area"]
    )
    pauc_drift = abs(fp32_pauc - int8_pauc)

    compression_ratio = float(fp32_bytes) / float(max(int8_bytes, 1))
    param_count = int(sum(p.numel() for p in model.parameters()))

    violations: list[str] = []
    if bn_fold_cos < limits.min_bn_fold_cosine_similarity:
        violations.append(
            f"BN-fold cosine similarity {bn_fold_cos:.6f} < {limits.min_bn_fold_cosine_similarity}"
        )
    if bn_fold_abs_err > limits.max_bn_fold_abs_error:
        violations.append(
            f"BN-fold max abs error {bn_fold_abs_err:.6e} > {limits.max_bn_fold_abs_error:.6e}"
        )
    if int8_mean_cos < limits.min_int8_cosine_similarity:
        violations.append(
            f"INT8 mean cosine similarity {int8_mean_cos:.6f} < {limits.min_int8_cosine_similarity}"
        )
    if auc_drift > limits.max_roc_auc_drift:
        violations.append(
            f"INT8 ROC-AUC drift {auc_drift:.4f} exceeds PSD tolerance {limits.max_roc_auc_drift:.4f}"
        )
    if pauc_drift > limits.max_pauc_drift:
        violations.append(
            f"INT8 pAUC@0.1 drift {pauc_drift:.4f} exceeds PSD tolerance {limits.max_pauc_drift:.4f}"
        )
    if compression_ratio < limits.min_compression_ratio:
        violations.append(
            f"Compression ratio {compression_ratio:.2f}x < {limits.min_compression_ratio:.2f}x"
        )
    if not ts_ok:
        violations.append("In-memory TorchScript graph trace serialization failed")

    return QuantizationParityReport(
        model_name=model.__class__.__name__,
        parameter_count=param_count,
        fp32_weight_bytes=fp32_bytes,
        int8_weight_bytes_with_scales=int8_bytes,
        compression_ratio=compression_ratio,
        torchscript_in_memory_export_ok=ts_ok,
        torchscript_serialized_bytes=ts_bytes,
        bn_fold_max_abs_error=bn_fold_abs_err,
        bn_fold_mean_cosine_similarity=bn_fold_cos,
        int8_mean_cosine_similarity=int8_mean_cos,
        int8_min_cosine_similarity=int8_min_cos,
        int8_max_abs_embedding_error=int8_max_abs_err,
        fp32_roc_auc=fp32_auc,
        int8_roc_auc=int8_auc,
        roc_auc_drift=auc_drift,
        fp32_pauc_at_0_1=fp32_pauc,
        int8_pauc_at_0_1=int8_pauc,
        pauc_drift=pauc_drift,
        gate_passed=(len(violations) == 0),
        gate_violations=tuple(violations),
    )


__all__ = [
    "FORBIDDEN_PARITY_ROLES",
    "QuantizationGovernanceError",
    "QuantizationParityLimits",
    "QuantizationParityReport",
    "evaluate_fp32_int8_parity",
    "fold_batch_norm_into_conv",
    "quantize_encoder_int8_in_memory",
]
