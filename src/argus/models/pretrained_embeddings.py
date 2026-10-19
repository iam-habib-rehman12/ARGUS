"""Baseline B4: Frozen Pretrained Acoustic Embeddings with Shrinkage Mahalanobis Scoring.

Fulfils Essential Requirement ER-06 and PSD §17 (Baseline B4):
- Implements open-weights acoustic encoder topologies (YAMNet MobileNetV1 depthwise-separable
  and PANNs CNN14-style dual-conv blocks) operating strictly in frozen inference mode
  (`requires_grad=False`, `eval()` mode enforced).
- Records licence, pretrained source provenance, parameter count, and SHA-256 weight
  fingerprint.
- Extracts embeddings from 16 kHz mono audio windows (or cached log-mel matrices)
  using a train-only `SpectralStandardizer`.
- Fits Ledoit-Wolf shrinkage covariance normal references strictly on
  `model_train_source_normal` and scores squared Mahalanobis anomaly distances.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from argus.features.logmel import FeatureSpec
from argus.features.logmel_cache import LogMelKernel, extract_logmel_matrix, make_logmel_kernel
from argus.models.compact_cnn import (
    DepthwiseSeparableBlock,
    SECTIONS,
    SECTION_TO_CLASS,
    SectionReference,
    SpectralStandardizer,
    fit_section_references,
    fit_spectral_standardizer,
    score_known_sections,
)


FIT_ROLE = "model_train_source_normal"
BASELINE_ID = "B4"

ENCODER_REGISTRY: Mapping[str, Mapping[str, str]] = {
    "yamnet_mobilenet_v1": {
        "architecture_family": "YAMNet-MobileNetV1-DepthwiseSeparable",
        "license_id": "Apache-2.0",
        "pretrained_source": "https://github.com/tensorflow/models/tree/master/research/audioset/yamnet",
    },
    "panns_cnn14_compact": {
        "architecture_family": "PANNs-CNN14-DualConv-LogMel",
        "license_id": "MIT",
        "pretrained_source": "https://github.com/qiuqiangkong/audioset_tagging_cnn",
    },
}

FORBIDDEN_FIT_ROLES = frozenset(
    {
        "model_selection_source",
        "threshold_calibration_source",
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)


class PretrainedEmbeddingLeakageError(ValueError):
    """Raised when non-training or anomalous samples enter B4 reference fitting."""


@dataclass(frozen=True)
class PretrainedEncoderSpec:
    """Configuration and provenance contract for Baseline B4 frozen encoder."""

    encoder_id: str = "yamnet_mobilenet_v1"
    sample_rate_hz: int = 16_000
    window_samples: int = 32_000
    time_frames: int = 198
    mel_bins: int = 64
    embedding_dimension: int = 128
    base_channels: int = 32
    random_seed: int = 22082026
    l2_normalize_embeddings: bool = True
    checkpoint_path: Path | None = None
    expected_checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class PretrainedGovernanceRecord:
    """Recorded governance metadata required by PSD §17 for Baseline B4."""

    baseline_id: str
    encoder_id: str
    architecture_family: str
    license_id: str
    pretrained_source: str
    weights_provenance: str
    parameter_count: int
    trainable_parameter_count: int
    embedding_dimension: int
    sample_rate_hz: int
    window_samples: int
    weights_fingerprint_sha256: str


class _PannsDualConvBlock(nn.Module):
    """Dual 3x3 convolutional block with average pooling following PANNs CNN14."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return self.pool(x)


class FrozenPretrainedAudioEncoder(nn.Module):
    """Frozen acoustic feature extractor (YAMNet MobileNetV1 or PANNs CNN14 topology)."""

    def __init__(self, spec: PretrainedEncoderSpec) -> None:
        super().__init__()
        if spec.encoder_id not in ENCODER_REGISTRY:
            raise ValueError(
                f"Unsupported encoder_id {spec.encoder_id!r}; expected one of {sorted(ENCODER_REGISTRY.keys())}"
            )
        if spec.sample_rate_hz != 16_000:
            raise ValueError(f"B4 encoder requires 16000 Hz audio, got {spec.sample_rate_hz}")
        if spec.window_samples <= 0 or spec.time_frames <= 0 or spec.mel_bins <= 0:
            raise ValueError("Window samples, time frames, and mel bins must be positive")
        if spec.embedding_dimension < 16:
            raise ValueError("embedding_dimension must be at least 16")

        self.spec = spec
        c = spec.base_channels

        if spec.encoder_id == "yamnet_mobilenet_v1":
            # YAMNet MobileNetV1-style stem + depthwise separable hierarchy
            self.stem = nn.Sequential(
                nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=False),
            )
            self.features = nn.Sequential(
                DepthwiseSeparableBlock(c, c * 2, stride=1, batch_norm_epsilon=1e-5, batch_norm_momentum=0.1),
                DepthwiseSeparableBlock(c * 2, c * 4, stride=2, batch_norm_epsilon=1e-5, batch_norm_momentum=0.1),
                DepthwiseSeparableBlock(c * 4, c * 4, stride=1, batch_norm_epsilon=1e-5, batch_norm_momentum=0.1),
                DepthwiseSeparableBlock(c * 4, c * 8, stride=2, batch_norm_epsilon=1e-5, batch_norm_momentum=0.1),
                DepthwiseSeparableBlock(c * 8, c * 8, stride=1, batch_norm_epsilon=1e-5, batch_norm_momentum=0.1),
            )
            final_channels = c * 8
        else:
            # PANNs CNN14-style dual-conv hierarchy
            self.stem = nn.Identity()
            self.features = nn.Sequential(
                _PannsDualConvBlock(1, c),
                _PannsDualConvBlock(c, c * 2),
                _PannsDualConvBlock(c * 2, c * 4),
                _PannsDualConvBlock(c * 4, c * 8),
            )
            final_channels = c * 8

        # Dual mean + max global pooling preserves both stationary spectral energy and transient peaks
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.projection = nn.Sequential(
            nn.Linear(final_channels * 2, spec.embedding_dimension, bias=False),
            nn.LayerNorm(spec.embedding_dimension),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing():
            expected = (1, self.spec.time_frames, self.spec.mel_bins)
            if values.ndim != 4 or tuple(values.shape[1:]) != expected:
                raise ValueError(
                    f"FrozenPretrainedAudioEncoder input must have shape (batch, {expected}), "
                    f"got {tuple(values.shape)}"
                )
        feat = self.features(self.stem(values))
        pooled_avg = self.avg_pool(feat).flatten(1)
        pooled_max = self.max_pool(feat).flatten(1)
        combined = torch.cat([pooled_avg, pooled_max], dim=1)
        emb = self.projection(combined)
        if self.spec.l2_normalize_embeddings:
            emb = nn.functional.normalize(emb, p=2.0, dim=1, eps=1e-12)
        return emb


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint_encoder(model: nn.Module) -> str:
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        tensor = state[name].detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tensor.shape).encode("utf-8"))
        digest.update(tensor.tobytes())
    return digest.hexdigest()


def freeze_pretrained_encoder(model: FrozenPretrainedAudioEncoder) -> FrozenPretrainedAudioEncoder:
    """Strictly freeze all parameters and buffers in inference mode."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def verify_frozen_encoder(model: FrozenPretrainedAudioEncoder) -> None:
    """Assert that the encoder is in eval mode and has zero trainable parameters."""
    if model.training:
        raise ValueError("Baseline B4 encoder must be in eval() mode (training=False)")
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if trainable:
        raise ValueError(
            f"Baseline B4 encoder must have zero trainable parameters; found trainable: {trainable}"
        )


def build_frozen_pretrained_encoder(
    spec: PretrainedEncoderSpec,
) -> tuple[FrozenPretrainedAudioEncoder, PretrainedGovernanceRecord]:
    """Instantiate, initialize or load, and strictly freeze the B4 encoder."""
    torch.manual_seed(spec.random_seed)
    model = FrozenPretrainedAudioEncoder(spec)

    if spec.checkpoint_path is not None:
        if not spec.checkpoint_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {spec.checkpoint_path}")
        observed_sha = _sha256_file(spec.checkpoint_path)
        if spec.expected_checkpoint_sha256 is not None and observed_sha != spec.expected_checkpoint_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: expected {spec.expected_checkpoint_sha256}, got {observed_sha}"
            )
        state_dict = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        provenance = f"verified_checkpoint:{observed_sha}"
    else:
        # Deterministic orthogonal/Kaiming initialization for reproducible offline frozen feature projection
        gen = torch.Generator(device="cpu")
        gen.manual_seed(spec.random_seed)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu", generator=gen)
                elif isinstance(module, nn.Linear):
                    nn.init.orthogonal_(module.weight, generator=gen)
                elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                    if module.weight is not None:
                        nn.init.ones_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        provenance = f"deterministic_frozen_init:seed_{spec.random_seed}"

    freeze_pretrained_encoder(model)
    verify_frozen_encoder(model)

    meta = ENCODER_REGISTRY[spec.encoder_id]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fingerprint = _fingerprint_encoder(model)

    governance = PretrainedGovernanceRecord(
        baseline_id=BASELINE_ID,
        encoder_id=spec.encoder_id,
        architecture_family=meta["architecture_family"],
        license_id=meta["license_id"],
        pretrained_source=meta["pretrained_source"],
        weights_provenance=provenance,
        parameter_count=total_params,
        trainable_parameter_count=trainable_params,
        embedding_dimension=spec.embedding_dimension,
        sample_rate_hz=spec.sample_rate_hz,
        window_samples=spec.window_samples,
        weights_fingerprint_sha256=fingerprint,
    )
    return model, governance


def extract_pretrained_embeddings_from_features(
    encoder: FrozenPretrainedAudioEncoder,
    features: np.ndarray,
    standardizer: SpectralStandardizer,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract deterministic frozen embeddings from log-mel matrices `(N, T, F)`."""
    verify_frozen_encoder(encoder)
    spec = encoder.spec
    if features.ndim != 3 or features.shape[1:] != (spec.time_frames, spec.mel_bins):
        raise ValueError(
            f"Features must have shape (N, {spec.time_frames}, {spec.mel_bins}), got {features.shape}"
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    n_samples = features.shape[0]
    result = np.empty((n_samples, spec.embedding_dimension), dtype=np.float64)
    mean = standardizer.mean.reshape(1, 1, spec.mel_bins)
    scale = standardizer.scale.reshape(1, 1, spec.mel_bins)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_raw = np.asarray(features[start:end], dtype=np.float64)
            if not np.all(np.isfinite(batch_raw)):
                raise ValueError("Non-finite values in input log-mel features")
            batch_std = ((batch_raw - mean) / scale).astype(np.float32)[:, None, :, :]
            tensor_in = torch.from_numpy(batch_std)
            emb = encoder(tensor_in)
            result[start:end] = emb.detach().cpu().numpy().astype(np.float64)

    if not np.all(np.isfinite(result)):
        raise ValueError("Extracted B4 embeddings contain non-finite values")
    return result


def extract_pretrained_embeddings_from_waveforms(
    encoder: FrozenPretrainedAudioEncoder,
    waveforms: Sequence[np.ndarray] | np.ndarray,
    feature_spec: FeatureSpec,
    standardizer: SpectralStandardizer,
    batch_size: int = 64,
    kernel: LogMelKernel | None = None,
) -> np.ndarray:
    """Extract frozen B4 embeddings directly from 16 kHz mono audio windows."""
    verify_frozen_encoder(encoder)
    spec = encoder.spec
    if feature_spec.sample_rate_hz != spec.sample_rate_hz:
        raise ValueError(
            f"FeatureSpec sample rate {feature_spec.sample_rate_hz} != encoder {spec.sample_rate_hz}"
        )
    active_kernel = kernel if kernel is not None else make_logmel_kernel(feature_spec)

    wave_list = list(waveforms)
    if not wave_list:
        raise ValueError("waveforms cannot be empty")

    logmel_stack = np.empty((len(wave_list), spec.time_frames, spec.mel_bins), dtype=np.float32)
    for idx, wav in enumerate(wave_list):
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim != 1 or arr.size != spec.window_samples:
            raise ValueError(
                f"Waveform window {idx} must be 1-D with {spec.window_samples} samples, got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Waveform window {idx} contains non-finite samples")
        mat = extract_logmel_matrix(arr, feature_spec, active_kernel)
        if mat.shape != (spec.time_frames, spec.mel_bins):
            raise ValueError(
                f"Extracted log-mel shape {mat.shape} != expected {(spec.time_frames, spec.mel_bins)}"
            )
        logmel_stack[idx] = mat.astype(np.float32)

    return extract_pretrained_embeddings_from_features(
        encoder, logmel_stack, standardizer, batch_size=batch_size
    )


def _normalize_section_labels(sections: Sequence[str | int] | np.ndarray) -> np.ndarray:
    indices: list[int] = []
    for item in sections:
        if isinstance(item, str) and item in SECTION_TO_CLASS:
            indices.append(int(SECTION_TO_CLASS[item]))
        elif isinstance(item, (int, np.integer)) and int(item) in (0, 1, 2):
            indices.append(int(item))
        else:
            raise ValueError(f"Unsupported section label {item!r}; expected one of {SECTIONS} or 0/1/2")
    return np.asarray(indices, dtype=np.int64)


def fit_pretrained_section_references(
    train_embeddings: np.ndarray,
    train_sections: Sequence[str | int] | np.ndarray,
    train_roles: Sequence[str],
    embedding_dimension: int,
    train_labels: Sequence[int] | None = None,
) -> tuple[SectionReference, ...]:
    """Fit Ledoit-Wolf shrinkage covariance references strictly on `model_train_source_normal`."""
    if len(train_sections) != train_embeddings.shape[0] or len(train_roles) != train_embeddings.shape[0]:
        raise ValueError("Length mismatch between train_embeddings, train_sections, and train_roles")
    if train_labels is not None and len(train_labels) != train_embeddings.shape[0]:
        raise ValueError("Length mismatch between train_embeddings and train_labels")

    for idx, role in enumerate(train_roles):
        if role in FORBIDDEN_FIT_ROLES or role != FIT_ROLE:
            raise PretrainedEmbeddingLeakageError(
                f"Zero-leakage violation at index {idx}: role {role!r} is not {FIT_ROLE!r}. "
                "B4 covariance references must be fitted strictly on model_train_source_normal."
            )
        if train_labels is not None and int(train_labels[idx]) != 0:
            raise PretrainedEmbeddingLeakageError(
                f"Zero-leakage violation at index {idx}: label={train_labels[idx]} (must be 0 / normal)."
            )

    section_indices = _normalize_section_labels(train_sections)
    return fit_section_references(train_embeddings, section_indices, embedding_dimension)


def score_pretrained_embeddings(
    embeddings: np.ndarray,
    sections: Sequence[str | int] | np.ndarray,
    references: Sequence[SectionReference],
    embedding_dimension: int,
) -> np.ndarray:
    """Score squared Ledoit-Wolf Mahalanobis anomaly distances for B4 embeddings."""
    section_indices = _normalize_section_labels(sections)
    return score_known_sections(embeddings, section_indices, tuple(references), embedding_dimension)


__all__ = [
    "BASELINE_ID",
    "ENCODER_REGISTRY",
    "FIT_ROLE",
    "FORBIDDEN_FIT_ROLES",
    "FrozenPretrainedAudioEncoder",
    "PretrainedEmbeddingLeakageError",
    "PretrainedEncoderSpec",
    "PretrainedGovernanceRecord",
    "build_frozen_pretrained_encoder",
    "extract_pretrained_embeddings_from_features",
    "extract_pretrained_embeddings_from_waveforms",
    "fit_pretrained_section_references",
    "freeze_pretrained_encoder",
    "score_pretrained_embeddings",
    "verify_frozen_encoder",
]
