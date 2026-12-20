"""Portable ONNX / Dynamic-INT8 / Static-INT8 export and Cosine 5-NN parity engine (PSD §25, Group H, ER-12).

Implements the complete PSD §25 compression ladder for the frozen B5 + Cosine 5-NN
deployment candidate without writing `.onnx` or `.pt` binaries to tracked repository
paths:

1. PyTorch FP32 reference (`CompactSectionEncoder`);
2. BN-Folded Portable Export (`export_bn_folded_encoder_onnx_bytes` when `onnx` is
   installed, plus `OnnxRuntimeEncoderAdapter` when `onnxruntime` is available, with
   deterministic in-memory TorchScript fallback);
3. Dynamic INT8 Linear + Per-Channel INT8 Conv (`quantize_encoder_dynamic_int8`);
4. Static Calibrated INT8 (`calibrate_and_quantize_encoder_static_int8`), calibrating
   per-layer symmetric INT8 activation scales strictly on `model_train_source_normal`
   windows, with optional ONNX Runtime QDQ static INT8 serialization when
   `onnxruntime.quantization` is installed;
5. INT8 Reference-Bank Compression (`QuantizedNormalNeighborBank`), compressing the
   6.59 MiB FP32 unit-vector normal bank by ~4x to 1.65 MiB via symmetric INT8
   (`round(u * 127)`), executable purely in NumPy with zero PyTorch dependency;
6. Recording-level Cosine 5-NN Parity Evaluator (`evaluate_cosine_knn_compression_parity`),
   checking embedding cosine similarity, max abs error, recording score correlation,
   ROC-AUC drift, standardized pAUC@0.10 drift, and frozen-threshold operating metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from argus.edge.quantization_parity import (
    FORBIDDEN_PARITY_ROLES,
    QuantizationGovernanceError,
    QuantizationParityLimits,
    _quantize_tensor_per_channel_int8,
    _rowwise_cosine_similarity,
    fold_batch_norm_into_conv,
)
from argus.evaluation.metrics import (
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings
from argus.models.b5_cosine_knn import NEIGHBORS, NormalNeighborBank, _unit_vectors
from argus.models.compact_cnn import (
    SECTION_TO_CLASS,
    CompactCnnSpec,
    CompactSectionEncoder,
)


WINDOWS_PER_RECORDING = 5


class _EmbeddingOnlyWrapper(nn.Module):
    """Wrap a folded `CompactSectionEncoder` to emit strictly the 128-D embedding."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        out = self.encoder(spectrogram)
        return out[1] if isinstance(out, tuple) else out


class _StaticActivationInt8Hook:
    """Forward pre-hook applying fixed, calibration-derived symmetric INT8 activation scale."""

    def __init__(self, scale: float) -> None:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Static INT8 activation scale must be finite and positive")
        self.scale = float(scale)

    def __call__(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return inputs
        x = inputs[0]
        with torch.no_grad():
            q_x = torch.clamp(torch.round(x / self.scale), min=-127.0, max=127.0)
            return (q_x * self.scale, *inputs[1:])


@dataclass(frozen=True)
class QuantizedNormalNeighborBank:
    """Symmetric INT8 unit-vector normal bank (~4x smaller than FP32 `NormalNeighborBank`).

    Because every reference vector in `NormalNeighborBank` is L2-normalized (`||u||_2 = 1`),
    all coordinates lie strictly in `[-1.0, 1.0]`. Mapping `q = clip(round(u * 127), -127, 127)`
    stores every coordinate in 1 signed byte (`int8`) with fixed global scale `1 / 127.0`,
    requiring zero per-vector scale overhead and zero PyTorch dependency at runtime.
    """

    by_section_int8: tuple[np.ndarray, ...]
    scale: float = 1.0 / 127.0

    @classmethod
    def from_fp32_bank(cls, bank: NormalNeighborBank) -> "QuantizedNormalNeighborBank":
        quantized_sections: list[np.ndarray] = []
        for section_block in bank.by_section:
            arr = np.asarray(section_block, dtype=np.float32)
            if arr.ndim != 3 or not np.all(np.isfinite(arr)):
                raise ValueError("Expected finite 3-D (parents, windows, dim) FP32 bank array")
            q = np.clip(np.rint(arr * 127.0), -127.0, 127.0).astype(np.int8)
            q.setflags(write=False)
            quantized_sections.append(q)
        return cls(by_section_int8=tuple(quantized_sections))

    @property
    def nbytes(self) -> int:
        return int(sum(block.nbytes for block in self.by_section_int8))

    def scores(self, embeddings: np.ndarray, labels: Sequence[int] | np.ndarray) -> np.ndarray:
        unit = _unit_vectors(embeddings)
        sections = np.asarray(labels)
        width = self.by_section_int8[0].shape[-1]
        if (
            sections.shape != (len(unit),)
            or sections.dtype.kind not in "iu"
            or not np.isin(sections, tuple(SECTION_TO_CLASS.values())).all()
            or unit.shape[1] != width
        ):
            raise ValueError("Query sections or embedding width differ from INT8 normal bank")

        scores = np.empty(len(unit), dtype=np.float64)
        for section, q_bank in enumerate(self.by_section_int8):
            indices = np.flatnonzero(sections == section)
            if indices.size == 0:
                continue
            parent_count, window_count, _ = q_bank.shape
            if parent_count < NEIGHBORS:
                raise ValueError("Each section requires at least five distinct normal parents")
            dequant_flat = q_bank.reshape(-1, width).astype(np.float32) * np.float32(self.scale)
            norms = np.linalg.norm(dequant_flat, axis=1, keepdims=True)
            dequant_flat = dequant_flat / np.maximum(norms, np.float32(1.0e-12))
            for start in range(0, len(indices), 64):
                batch = indices[start : start + 64]
                similarity = (unit[batch] @ dequant_flat.T).reshape(
                    len(batch), parent_count, window_count
                )
                closest_by_parent = similarity.max(axis=2)
                best = np.partition(closest_by_parent, parent_count - NEIGHBORS, axis=1)[
                    :, -NEIGHBORS:
                ]
                scores[batch] = (1.0 - np.clip(best, -1.0, 1.0)).mean(axis=1, dtype=np.float64)
        return scores


@dataclass(frozen=True)
class ExportedArtifactInfo:
    """Metadata and cryptographic digest for an in-memory portable model export."""

    format_name: str
    opset_or_runtime: str
    export_succeeded: bool
    serialized_bytes: int
    sha256: str | None


@dataclass(frozen=True)
class CompressionVariantMetrics:
    """Numerical and recording-level anomaly detection metrics for one compression arm."""

    variant_id: str
    runtime_backend: str
    encoder_weight_bytes: int
    normal_bank_bytes: int
    total_deployment_bytes: int
    total_compression_ratio: float
    encoder_compression_ratio: float
    mean_embedding_cosine_similarity: float
    min_embedding_cosine_similarity: float
    max_abs_embedding_error: float
    max_abs_recording_score_diff: float
    macro_roc_auc: float
    macro_pauc_at_0_1: float
    roc_auc_drift_vs_fp32: float
    pauc_drift_vs_fp32: float
    unchanged_threshold_fpr: float
    unchanged_threshold_recall: float
    recalibrated_threshold: float | None
    recalibrated_threshold_fpr: float | None
    recalibrated_threshold_recall: float | None
    per_section_roc_auc: Mapping[str, float]
    per_section_pauc_at_0_1: Mapping[str, float]


@dataclass(frozen=True)
class CosineKnnCompressionReport:
    """Complete PSD §25 compression & quantization parity report for B5 + Cosine 5-NN."""

    model_name: str
    parameter_count: int
    calibration_window_count: int
    evaluation_recording_count: int
    onnx_fp32_export: ExportedArtifactInfo
    onnx_int8_export: ExportedArtifactInfo
    torchscript_fp32_export: ExportedArtifactInfo
    variants: tuple[CompressionVariantMetrics, ...]
    gate_passed: bool
    gate_violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["variants"] = [asdict(v) for v in self.variants]
        payload["gate_violations"] = list(self.gate_violations)
        return payload


def _validate_roles(
    roles: Sequence[str] | None,
    *,
    label: str,
    allowed_roles: frozenset[str] | None = None,
) -> None:
    if roles is None:
        return
    for role in roles:
        if role in FORBIDDEN_PARITY_ROLES:
            raise QuantizationGovernanceError(
                f"Forbidden protected split role {role!r} passed in {label}."
            )
        if allowed_roles is not None and role not in allowed_roles:
            raise QuantizationGovernanceError(
                f"Role {role!r} is not permitted for {label}; allowed: {sorted(allowed_roles)}"
            )


def export_bn_folded_encoder_onnx_bytes(
    model: CompactSectionEncoder,
    spec: CompactCnnSpec,
    *,
    opset_version: int = 17,
) -> tuple[bytes | None, ExportedArtifactInfo]:
    """Export BN-folded embedding encoder to ONNX bytes completely in memory."""
    folded = fold_batch_norm_into_conv(model)
    wrapper = _EmbeddingOnlyWrapper(folded).eval()
    sample = torch.zeros((1, 1, spec.time_frames, spec.mel_bins), dtype=torch.float32)
    try:
        import onnx  # noqa: F401

        buffer = io.BytesIO()
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                sample,
                buffer,
                input_names=["spectrogram"],
                output_names=["embedding"],
                dynamic_axes={"spectrogram": {0: "batch"}, "embedding": {0: "batch"}},
                opset_version=opset_version,
                do_constant_folding=True,
            )
        raw = buffer.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        return raw, ExportedArtifactInfo(
            format_name="onnx_fp32",
            opset_or_runtime=f"opset_{opset_version}",
            export_succeeded=len(raw) > 0,
            serialized_bytes=len(raw),
            sha256=digest,
        )
    except Exception:
        return None, ExportedArtifactInfo(
            format_name="onnx_fp32",
            opset_or_runtime="unavailable",
            export_succeeded=False,
            serialized_bytes=0,
            sha256=None,
        )


def export_bn_folded_encoder_torchscript_bytes(
    model: CompactSectionEncoder,
    spec: CompactCnnSpec,
) -> tuple[bytes | None, ExportedArtifactInfo]:
    """Export BN-folded embedding encoder to TorchScript bytes completely in memory."""
    folded = fold_batch_norm_into_conv(model)
    wrapper = _EmbeddingOnlyWrapper(folded).eval()
    sample = torch.zeros((1, 1, spec.time_frames, spec.mel_bins), dtype=torch.float32)
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, sample)
        buffer = io.BytesIO()
        torch.jit.save(traced, buffer)
        raw = buffer.getvalue()
        return raw, ExportedArtifactInfo(
            format_name="torchscript_fp32",
            opset_or_runtime=f"torch_{torch.__version__}",
            export_succeeded=len(raw) > 0,
            serialized_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
    except Exception:
        return None, ExportedArtifactInfo(
            format_name="torchscript_fp32",
            opset_or_runtime="failed",
            export_succeeded=False,
            serialized_bytes=0,
            sha256=None,
        )


def try_quantize_onnx_static_int8_bytes(
    onnx_fp32_bytes: bytes | None,
    calibration_inputs: np.ndarray,
) -> tuple[bytes | None, ExportedArtifactInfo]:
    """Quantize an ONNX FP32 graph to QDQ Static INT8 when `onnxruntime` is available.

    Uses temporary OS files outside the repository working tree and deletes them
    immediately in a `finally` block so the repository working tree remains 100% clean.
    """
    if onnx_fp32_bytes is None:
        return None, ExportedArtifactInfo(
            format_name="onnxruntime_qdq_static_int8",
            opset_or_runtime="onnx_fp32_unavailable",
            export_succeeded=False,
            serialized_bytes=0,
            sha256=None,
        )
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except Exception:
        return None, ExportedArtifactInfo(
            format_name="onnxruntime_qdq_static_int8",
            opset_or_runtime="onnxruntime_not_installed",
            export_succeeded=False,
            serialized_bytes=0,
            sha256=None,
        )

    class _NormalCalibrationReader(CalibrationDataReader):
        def __init__(self, samples: np.ndarray) -> None:
            self._batches = [
                {"spectrogram": np.ascontiguousarray(samples[i : i + 1], dtype=np.float32)}
                for i in range(samples.shape[0])
            ]
            self._iterator = iter(self._batches)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._iterator, None)

    temp_dir = Path(tempfile.gettempdir()) / f"argus_ort_qdq_{os.getpid()}_{uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    in_path = temp_dir / "encoder_fp32.onnx"
    out_path = temp_dir / "encoder_int8.onnx"
    try:
        in_path.write_bytes(onnx_fp32_bytes)
        quantize_static(
            model_input=str(in_path),
            model_output=str(out_path),
            calibration_data_reader=_NormalCalibrationReader(calibration_inputs),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        raw = out_path.read_bytes()
        return raw, ExportedArtifactInfo(
            format_name="onnxruntime_qdq_static_int8",
            opset_or_runtime=f"onnxruntime_{ort.__version__}",
            export_succeeded=len(raw) > 0,
            serialized_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
    finally:
        for p in (in_path, out_path):
            if p.exists():
                p.unlink()
        if temp_dir.exists():
            temp_dir.rmdir()


def make_onnxruntime_embedder(
    onnx_bytes: bytes,
    *,
    cpu_threads: int = 1,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Create a pure ONNX Runtime CPU embedding callable from in-memory ONNX bytes."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(cpu_threads)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        onnx_bytes, sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    def _embed(standardized_inputs: np.ndarray, batch_size: int = 64) -> np.ndarray:
        outputs: list[np.ndarray] = []
        for start in range(0, standardized_inputs.shape[0], batch_size):
            batch = np.ascontiguousarray(
                standardized_inputs[start : start + batch_size], dtype=np.float32
            )
            (emb,) = session.run([output_name], {input_name: batch})
            outputs.append(np.asarray(emb, dtype=np.float64))
        return np.concatenate(outputs, axis=0)

    return _embed


def quantize_encoder_dynamic_int8(
    model: CompactSectionEncoder,
) -> tuple[nn.Module, int, str]:
    """Apply PyTorch native dynamic INT8 to Linear layers + per-channel INT8 to Conv2d."""
    folded = fold_batch_norm_into_conv(model)
    int8_bytes = 0
    for module in folded.modules():
        if isinstance(module, nn.Conv2d):
            q_w, scale, dequant_w = _quantize_tensor_per_channel_int8(module.weight)
            with torch.no_grad():
                module.weight.copy_(dequant_w)
            int8_bytes += int(q_w.numel() + scale.numel() * 4)
            if module.bias is not None:
                int8_bytes += int(module.bias.numel() * 4)
        elif isinstance(module, nn.Linear):
            int8_bytes += int(module.weight.numel() + module.weight.shape[0] * 4)
            if module.bias is not None:
                int8_bytes += int(module.bias.numel() * 4)

    backend = "torch_per_channel_conv_plus_dynamic_linear_int8"
    previous_engine = torch.backends.quantized.engine
    try:
        available = [
            eng for eng in ("x86", "fbgemm", "qnnpack", "onednn")
            if eng in torch.backends.quantized.supported_engines
        ]
        if available:
            torch.backends.quantized.engine = available[0]
            folded = torch.ao.quantization.quantize_dynamic(
                folded, {nn.Linear}, dtype=torch.qint8
            )
            backend = f"torch_quantize_dynamic_{available[0]}"
    except Exception:
        torch.backends.quantized.engine = previous_engine
    folded.eval()
    return folded, int8_bytes, backend


def calibrate_and_quantize_encoder_static_int8(
    model: CompactSectionEncoder,
    calibration_standardized_inputs: np.ndarray,
    *,
    calibration_split_roles: Sequence[str] | None = None,
    percentile: float = 99.99,
    batch_size: int = 64,
) -> tuple[nn.Module, int, Mapping[str, float]]:
    """Calibrate per-layer static INT8 activation scales strictly on `model_train_source_normal`."""
    _validate_roles(
        calibration_split_roles,
        label="static_int8_activation_calibration",
        allowed_roles=frozenset({"model_train_source_normal"}),
    )
    if calibration_standardized_inputs.ndim != 4 or calibration_standardized_inputs.shape[0] == 0:
        raise ValueError("Static INT8 calibration requires non-empty 4-D standardized tensors")
    if not np.all(np.isfinite(calibration_standardized_inputs)):
        raise ValueError("Static INT8 calibration inputs contain non-finite values")
    if not (90.0 <= percentile <= 100.0):
        raise ValueError("Activation calibration percentile must lie in [90.0, 100.0]")

    folded = fold_batch_norm_into_conv(model)
    observed_maxima: dict[str, list[float]] = {}
    observer_hooks = []

    for name, module in folded.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            observed_maxima[name] = []

            def _make_observer(layer_name: str):
                def _observe(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    if inputs and isinstance(inputs[0], torch.Tensor):
                        peak = float(torch.amax(torch.abs(inputs[0].detach())).item())
                        observed_maxima[layer_name].append(peak)

                return _observe

            observer_hooks.append(module.register_forward_pre_hook(_make_observer(name)))

    try:
        with torch.no_grad():
            for start in range(0, calibration_standardized_inputs.shape[0], batch_size):
                batch = torch.from_numpy(
                    np.ascontiguousarray(
                        calibration_standardized_inputs[start : start + batch_size],
                        dtype=np.float32,
                    )
                )
                folded(batch)
    finally:
        for hook in observer_hooks:
            hook.remove()

    activation_scales: dict[str, float] = {}
    int8_bytes = 0
    for name, module in folded.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            q_w, w_scale, dequant_w = _quantize_tensor_per_channel_int8(module.weight)
            with torch.no_grad():
                module.weight.copy_(dequant_w)
            peaks = observed_maxima[name]
            calibrated_peak = float(np.percentile(peaks, percentile)) if peaks else 1.0
            act_scale = max(calibrated_peak / 127.0, 1.0e-8)
            activation_scales[name] = act_scale
            module.register_forward_pre_hook(_StaticActivationInt8Hook(act_scale))
            # Account for 1B per int8 weight + 4B per channel weight scale + 4B bias + 4B static activation scale
            int8_bytes += int(q_w.numel() + w_scale.numel() * 4 + 4)
            if module.bias is not None:
                int8_bytes += int(module.bias.numel() * 4)

    folded.eval()
    for param in folded.parameters():
        param.requires_grad_(False)
    return folded, int8_bytes, activation_scales


def _embed_torch_module(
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
            out = model(batch)
            emb = out[1] if isinstance(out, tuple) else out
            outputs.append(emb.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outputs, axis=0)


def _score_recordings_by_section(
    window_rows: Sequence[Mapping[str, object]],
    window_scores: np.ndarray,
    threshold: float,
) -> tuple[
    np.ndarray,
    dict[str, float],
    dict[str, float],
    float,
    float,
    float,
    float,
]:
    grouped_rows, records = aggregate_windows_to_recordings(
        window_rows,
        np.arange(len(window_rows)),
        window_scores,
        method="mean",
        method_id="cosine_5nn",
        expected_windows_per_recording=WINDOWS_PER_RECORDING,
    )
    rec_scores = np.asarray([r.score for r in records], dtype=np.float64)
    per_sec_auc: dict[str, float] = {}
    per_sec_pauc: dict[str, float] = {}
    fprs: list[float] = []
    recalls: list[float] = []

    for section in SECTION_TO_CLASS:
        sec_pairs = [
            (int(row["label"]), float(rec.score))
            for row, rec in zip(grouped_rows, records, strict=True)
            if row["section"] == section
        ]
        if not sec_pairs:
            continue
        labels = np.asarray([p[0] for p in sec_pairs], dtype=np.int64)
        scores = np.asarray([p[1] for p in sec_pairs], dtype=np.float64)
        per_sec_auc[section] = float(roc_auc_binary(labels, scores))
        per_sec_pauc[section] = float(
            partial_roc_auc_binary(labels, scores, maximum_false_positive_rate=0.10)[
                "standardized_area"
            ]
        )
        op = threshold_metrics_binary(labels, scores, threshold)
        fprs.append(float(op["false_positive_rate"]))
        recalls.append(float(op["recall"]))

    macro_auc = float(np.mean(list(per_sec_auc.values())))
    macro_pauc = float(np.mean(list(per_sec_pauc.values())))
    macro_fpr = float(np.mean(fprs))
    macro_recall = float(np.mean(recalls))
    return (
        rec_scores,
        per_sec_auc,
        per_sec_pauc,
        macro_auc,
        macro_pauc,
        macro_fpr,
        macro_recall,
    )


def evaluate_cosine_knn_compression_parity(
    model: CompactSectionEncoder,
    spec: CompactCnnSpec,
    fp32_bank: NormalNeighborBank,
    frozen_fp32_threshold: float,
    *,
    static_calibration_inputs: np.ndarray,
    eval_standardized_inputs: np.ndarray,
    eval_window_rows: Sequence[Mapping[str, object]],
    threshold_calibration_inputs: np.ndarray | None = None,
    threshold_calibration_window_rows: Sequence[Mapping[str, object]] | None = None,
    static_calibration_roles: Sequence[str] | None = None,
    eval_roles: Sequence[str] | None = None,
    threshold_calibration_roles: Sequence[str] | None = None,
    maximum_calibration_fpr: float = 0.10,
    limits: QuantizationParityLimits | None = None,
    batch_size: int = 64,
) -> CosineKnnCompressionReport:
    """Compare PyTorch FP32, Exported FP32, Dynamic INT8, Static INT8, and Static INT8 + INT8 Bank.

    Enforces PSD §25:
    - Fixed-input numerical parity on exported FP32;
    - Unchanged-threshold vs normal-only recalibrated-threshold reporting;
    - Strict rejection of all four protected split roles.
    """
    if limits is None:
        limits = QuantizationParityLimits()

    _validate_roles(
        static_calibration_roles,
        label="static_calibration_roles",
        allowed_roles=frozenset({"model_train_source_normal"}),
    )
    _validate_roles(
        eval_roles,
        label="eval_roles",
        allowed_roles=frozenset({"model_selection_source"}),
    )
    _validate_roles(
        threshold_calibration_roles,
        label="threshold_calibration_roles",
        allowed_roles=frozenset({"threshold_calibration_source"}),
    )
    if len(eval_window_rows) != eval_standardized_inputs.shape[0]:
        raise ValueError("eval_window_rows length differs from eval_standardized_inputs")

    model.eval()
    param_count = int(sum(p.numel() for p in model.parameters()))
    fp32_weight_bytes = param_count * 4
    fp32_bank_bytes = int(sum(b.nbytes for b in fp32_bank.by_section))
    fp32_total_bytes = fp32_weight_bytes + fp32_bank_bytes

    int8_bank = QuantizedNormalNeighborBank.from_fp32_bank(fp32_bank)
    int8_bank_bytes = int8_bank.nbytes

    onnx_fp32_bytes, onnx_fp32_info = export_bn_folded_encoder_onnx_bytes(model, spec)
    _, ts_fp32_info = export_bn_folded_encoder_torchscript_bytes(model, spec)
    onnx_int8_bytes, onnx_int8_info = try_quantize_onnx_static_int8_bytes(
        onnx_fp32_bytes, static_calibration_inputs[: min(128, len(static_calibration_inputs))]
    )

    folded_fp32 = fold_batch_norm_into_conv(model)
    folded_fp32_bytes = int(sum(p.numel() * 4 for p in folded_fp32.parameters()))
    dyn_int8_model, dyn_int8_bytes, dyn_backend = quantize_encoder_dynamic_int8(model)
    stat_int8_model, stat_int8_bytes, _ = calibrate_and_quantize_encoder_static_int8(
        model,
        static_calibration_inputs,
        calibration_split_roles=static_calibration_roles,
        batch_size=batch_size,
    )

    # Determine whether real ONNX Runtime CPU execution is available in this Python environment
    ort_fp32_embedder: Callable[[np.ndarray, int], np.ndarray] | None = None
    ort_int8_embedder: Callable[[np.ndarray, int], np.ndarray] | None = None
    try:
        if onnx_fp32_bytes is not None:
            ort_fp32_embedder = make_onnxruntime_embedder(
                onnx_fp32_bytes, cpu_threads=spec.cpu_threads
            )
        if onnx_int8_bytes is not None:
            ort_int8_embedder = make_onnxruntime_embedder(
                onnx_int8_bytes, cpu_threads=spec.cpu_threads
            )
    except Exception:
        ort_fp32_embedder = None
        ort_int8_embedder = None

    eval_sections = np.asarray(
        [SECTION_TO_CLASS[str(row["section"])] for row in eval_window_rows], dtype=np.int64
    )
    cal_sections = (
        np.asarray(
            [SECTION_TO_CLASS[str(row["section"])] for row in threshold_calibration_window_rows],
            dtype=np.int64,
        )
        if threshold_calibration_window_rows is not None
        else None
    )

    # 1. Native PyTorch FP32 reference
    ref_eval_emb = _embed_torch_module(model, eval_standardized_inputs, batch_size)
    ref_win_scores = fp32_bank.scores(ref_eval_emb, eval_sections)
    (
        ref_rec_scores,
        ref_sec_auc,
        ref_sec_pauc,
        ref_auc,
        ref_pauc,
        ref_fpr,
        ref_recall,
    ) = _score_recordings_by_section(eval_window_rows, ref_win_scores, frozen_fp32_threshold)

    arm_specs: list[tuple[str, str, Callable[[np.ndarray], np.ndarray], int, Any, int]] = [
        (
            "pytorch_fp32_reference",
            "torch_fp32",
            lambda x: _embed_torch_module(model, x, batch_size),
            fp32_weight_bytes,
            fp32_bank,
            fp32_bank_bytes,
        ),
        (
            "exported_bn_folded_fp32",
            "onnxruntime_cpu_fp32" if ort_fp32_embedder is not None else "torch_bn_folded_fp32",
            (lambda x: ort_fp32_embedder(x, batch_size))
            if ort_fp32_embedder is not None
            else (lambda x: _embed_torch_module(folded_fp32, x, batch_size)),
            len(onnx_fp32_bytes) if (ort_fp32_embedder is not None and onnx_fp32_bytes) else folded_fp32_bytes,
            fp32_bank,
            fp32_bank_bytes,
        ),
        (
            "dynamic_int8_encoder_fp32_bank",
            dyn_backend,
            lambda x: _embed_torch_module(dyn_int8_model, x, batch_size),
            dyn_int8_bytes,
            fp32_bank,
            fp32_bank_bytes,
        ),
        (
            "static_int8_encoder_fp32_bank",
            "onnxruntime_qdq_int8" if ort_int8_embedder is not None else "calibrated_static_int8",
            (lambda x: ort_int8_embedder(x, batch_size))
            if ort_int8_embedder is not None
            else (lambda x: _embed_torch_module(stat_int8_model, x, batch_size)),
            len(onnx_int8_bytes) if (ort_int8_embedder is not None and onnx_int8_bytes) else stat_int8_bytes,
            fp32_bank,
            fp32_bank_bytes,
        ),
        (
            "static_int8_encoder_int8_bank",
            "onnxruntime_qdq_int8+numpy_int8_bank"
            if ort_int8_embedder is not None
            else "calibrated_static_int8+numpy_int8_bank",
            (lambda x: ort_int8_embedder(x, batch_size))
            if ort_int8_embedder is not None
            else (lambda x: _embed_torch_module(stat_int8_model, x, batch_size)),
            len(onnx_int8_bytes) if (ort_int8_embedder is not None and onnx_int8_bytes) else stat_int8_bytes,
            int8_bank,
            int8_bank_bytes,
        ),
    ]

    variant_results: list[CompressionVariantMetrics] = []
    for variant_id, backend_name, embed_fn, enc_bytes, scorer_bank, bank_bytes in arm_specs:
        emb = (
            ref_eval_emb
            if variant_id == "pytorch_fp32_reference"
            else embed_fn(eval_standardized_inputs)
        )
        cos_vec = _rowwise_cosine_similarity(ref_eval_emb, emb)
        mean_cos = float(np.mean(cos_vec))
        min_cos = float(np.min(cos_vec))
        max_abs_emb = float(np.max(np.abs(ref_eval_emb - emb)))

        win_scores = scorer_bank.scores(emb, eval_sections)
        (
            rec_scores,
            sec_auc,
            sec_pauc,
            macro_auc,
            macro_pauc,
            unchanged_fpr,
            unchanged_recall,
        ) = _score_recordings_by_section(eval_window_rows, win_scores, frozen_fp32_threshold)

        recal_tau: float | None = None
        recal_fpr: float | None = None
        recal_recall: float | None = None
        if (
            threshold_calibration_inputs is not None
            and threshold_calibration_window_rows is not None
            and cal_sections is not None
        ):
            cal_emb = embed_fn(threshold_calibration_inputs)
            cal_win_scores = scorer_bank.scores(cal_emb, cal_sections)
            _, cal_records = aggregate_windows_to_recordings(
                threshold_calibration_window_rows,
                np.arange(len(threshold_calibration_window_rows)),
                cal_win_scores,
                method="mean",
                method_id="cosine_5nn",
                expected_windows_per_recording=WINDOWS_PER_RECORDING,
            )
            fitted = fit_conservative_normal_threshold(cal_records, maximum_calibration_fpr)
            recal_tau = float(fitted["threshold"])
            _, _, _, _, _, recal_fpr, recal_recall = _score_recordings_by_section(
                eval_window_rows, win_scores, recal_tau
            )

        total_bytes = enc_bytes + bank_bytes
        variant_results.append(
            CompressionVariantMetrics(
                variant_id=variant_id,
                runtime_backend=backend_name,
                encoder_weight_bytes=enc_bytes,
                normal_bank_bytes=bank_bytes,
                total_deployment_bytes=total_bytes,
                total_compression_ratio=float(fp32_total_bytes) / float(max(total_bytes, 1)),
                encoder_compression_ratio=float(fp32_weight_bytes) / float(max(enc_bytes, 1)),
                mean_embedding_cosine_similarity=mean_cos,
                min_embedding_cosine_similarity=min_cos,
                max_abs_embedding_error=max_abs_emb,
                max_abs_recording_score_diff=float(np.max(np.abs(ref_rec_scores - rec_scores))),
                macro_roc_auc=macro_auc,
                macro_pauc_at_0_1=macro_pauc,
                roc_auc_drift_vs_fp32=abs(macro_auc - ref_auc),
                pauc_drift_vs_fp32=abs(macro_pauc - ref_pauc),
                unchanged_threshold_fpr=unchanged_fpr,
                unchanged_threshold_recall=unchanged_recall,
                recalibrated_threshold=recal_tau,
                recalibrated_threshold_fpr=recal_fpr,
                recalibrated_threshold_recall=recal_recall,
                per_section_roc_auc=sec_auc,
                per_section_pauc_at_0_1=sec_pauc,
            )
        )

    by_id = {v.variant_id: v for v in variant_results}
    exported_fp32 = by_id["exported_bn_folded_fp32"]
    full_int8 = by_id["static_int8_encoder_int8_bank"]

    violations: list[str] = []
    if not (onnx_fp32_info.export_succeeded or ts_fp32_info.export_succeeded):
        violations.append("Neither ONNX FP32 nor TorchScript FP32 portable graph export succeeded")
    if exported_fp32.mean_embedding_cosine_similarity < limits.min_bn_fold_cosine_similarity:
        violations.append(
            f"Exported FP32 cosine similarity {exported_fp32.mean_embedding_cosine_similarity:.6f} "
            f"< {limits.min_bn_fold_cosine_similarity}"
        )
    if exported_fp32.max_abs_embedding_error > limits.max_bn_fold_abs_error:
        violations.append(
            f"Exported FP32 max abs error {exported_fp32.max_abs_embedding_error:.6e} "
            f"> {limits.max_bn_fold_abs_error:.6e}"
        )
    if full_int8.mean_embedding_cosine_similarity < limits.min_int8_cosine_similarity:
        violations.append(
            f"Static INT8 cosine similarity {full_int8.mean_embedding_cosine_similarity:.6f} "
            f"< {limits.min_int8_cosine_similarity}"
        )
    if full_int8.roc_auc_drift_vs_fp32 > limits.max_roc_auc_drift:
        violations.append(
            f"Static INT8+Bank ROC-AUC drift {full_int8.roc_auc_drift_vs_fp32:.4f} "
            f"> {limits.max_roc_auc_drift:.4f}"
        )
    if full_int8.pauc_drift_vs_fp32 > limits.max_pauc_drift:
        violations.append(
            f"Static INT8+Bank pAUC@0.10 drift {full_int8.pauc_drift_vs_fp32:.4f} "
            f"> {limits.max_pauc_drift:.4f}"
        )
    if full_int8.total_compression_ratio < limits.min_compression_ratio:
        violations.append(
            f"Total deployment compression ratio {full_int8.total_compression_ratio:.2f}x "
            f"< {limits.min_compression_ratio:.2f}x"
        )

    return CosineKnnCompressionReport(
        model_name=model.__class__.__name__,
        parameter_count=param_count,
        calibration_window_count=int(static_calibration_inputs.shape[0]),
        evaluation_recording_count=int(len(ref_rec_scores)),
        onnx_fp32_export=onnx_fp32_info,
        onnx_int8_export=onnx_int8_info,
        torchscript_fp32_export=ts_fp32_info,
        variants=tuple(variant_results),
        gate_passed=(len(violations) == 0),
        gate_violations=tuple(violations),
    )
