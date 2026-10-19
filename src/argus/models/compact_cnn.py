"""Frozen B5 compact CNN and Day 22 synthetic-only software verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np
import sklearn
from sklearn.covariance import LedoitWolf
import torch
from torch import nn

from argus.evaluation.metrics import roc_auc_binary


EXPECTED_VERSIONS = {
    "numpy": "2.3.5",
    "scikit_learn": "1.9.0",
    "torch": "2.7.1+cpu",
}
SECTIONS = ("00", "01", "02")
SECTION_TO_CLASS = {"00": 0, "01": 1, "02": 2}


@dataclass(frozen=True)
class CompactCnnSpec:
    """Prospectively frozen B5 architecture, training, and scoring contract."""

    repository_root: Path
    config_path: Path
    time_frames: int
    mel_bins: int
    stem_output_channels: int
    block_output_channels: tuple[int, ...]
    block_strides: tuple[tuple[int, int], ...]
    embedding_dimension: int
    class_count: int
    batch_norm_epsilon: float
    batch_norm_momentum: float
    learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    epsilon: float
    batch_size: int
    fixed_epochs: int
    random_seed: int
    cpu_threads: int


@dataclass(frozen=True)
class CompactCnnSmokeSpec:
    """Exact Day 22 synthetic fixture and acceptance contract."""

    repository_root: Path
    config_path: Path
    experiment_id: str
    model_config_path: Path
    model_config_sha256: str
    train_normal_per_section: int
    diagnostic_normal_per_section: int
    diagnostic_shifted_per_section: int
    noise_standard_deviation: float
    shift_mel_bins: int
    shift_strength: float
    data_random_seed: int
    minimum_training_accuracy: float
    minimum_score_ratio: float
    minimum_roc_auc: float
    maximum_parameter_count: int
    report_path: Path


@dataclass(frozen=True)
class SpectralStandardizer:
    """Per-mel statistics fitted from normal training spectrograms only."""

    mean: np.ndarray
    scale: np.ndarray
    zero_scale_mel_count: int

    def transform(
        self, values: np.ndarray, time_frames: int, mel_bins: int
    ) -> np.ndarray:
        matrix = _finite_spectrograms(values, time_frames, mel_bins, "normalizer input")
        standardized = (matrix - self.mean[None, None, :]) / self.scale[None, None, :]
        output = standardized[:, None, :, :].astype(np.float32, copy=False)
        if not np.all(np.isfinite(output)):
            raise ValueError("Spectral standardization produced non-finite values")
        return output


@dataclass(frozen=True)
class TrainedCompactCnn:
    """Fitted encoder plus reproducibility evidence; no serialized model object."""

    model: "CompactSectionEncoder"
    standardizer: SpectralStandardizer
    loss_curve: np.ndarray
    training_accuracy: float
    gradient_finite: bool
    parameter_count: int
    model_fingerprint_sha256: str
    loss_curve_sha256: str
    learned_array_sha256: Mapping[str, str]


@dataclass(frozen=True)
class SectionReference:
    section: str
    class_index: int
    center: np.ndarray
    precision: np.ndarray
    training_embedding_count: int


@dataclass(frozen=True)
class SyntheticSpectrogramData:
    train_normal: np.ndarray
    train_labels: np.ndarray
    diagnostic_normal: np.ndarray
    diagnostic_normal_labels: np.ndarray
    diagnostic_shifted: np.ndarray
    diagnostic_shifted_labels: np.ndarray


class DepthwiseSeparableBlock(nn.Module):
    """One mobile-style depthwise/pointwise block."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        stride: tuple[int, int],
        batch_norm_epsilon: float,
        batch_norm_momentum: float,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                input_channels,
                input_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=input_channels,
                bias=False,
            ),
            nn.BatchNorm2d(
                input_channels,
                eps=batch_norm_epsilon,
                momentum=batch_norm_momentum,
            ),
            nn.ReLU6(inplace=False),
            nn.Conv2d(input_channels, output_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(
                output_channels,
                eps=batch_norm_epsilon,
                momentum=batch_norm_momentum,
            ),
            nn.ReLU6(inplace=False),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class CompactSectionEncoder(nn.Module):
    """Small section-identity encoder that exposes its pre-classifier embedding."""

    def __init__(self, spec: CompactCnnSpec) -> None:
        super().__init__()
        self.time_frames = spec.time_frames
        self.mel_bins = spec.mel_bins
        self.stem = nn.Sequential(
            nn.Conv2d(
                1,
                spec.stem_output_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(
                spec.stem_output_channels,
                eps=spec.batch_norm_epsilon,
                momentum=spec.batch_norm_momentum,
            ),
            nn.ReLU6(inplace=False),
        )
        blocks: list[nn.Module] = []
        input_channels = spec.stem_output_channels
        for output_channels, stride in zip(
            spec.block_output_channels, spec.block_strides, strict=True
        ):
            blocks.append(
                DepthwiseSeparableBlock(
                    input_channels,
                    output_channels,
                    stride,
                    spec.batch_norm_epsilon,
                    spec.batch_norm_momentum,
                )
            )
            input_channels = output_channels
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding = nn.Linear(input_channels, spec.embedding_dimension)
        self.classifier = nn.Linear(spec.embedding_dimension, spec.class_count)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing():
            expected = (1, self.time_frames, self.mel_bins)
            if values.ndim != 4 or tuple(values.shape[1:]) != expected:
                raise ValueError(f"CNN input must have shape (batch, {expected})")
        encoded = self.blocks(self.stem(values))
        pooled = self.pool(encoded).flatten(1)
        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)
        return logits, embedding


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a portable repository-relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must remain inside the repository")
    resolved = (repository_root / candidate).resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} escapes the repository") from error
    return resolved


def _require_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _finite_spectrograms(
    values: np.ndarray, time_frames: int, mel_bins: int, label: str
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 3 or matrix.shape[0] == 0 or matrix.shape[1:] != (
        time_frames,
        mel_bins,
    ):
        raise ValueError(f"{label} must have shape (n, {time_frames}, {mel_bins})")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must contain only finite values")
    return matrix


def _finite_labels(
    values: np.ndarray, count: int, *, require_all_sections: bool = True
) -> np.ndarray:
    labels = np.asarray(values, dtype=np.int64)
    if labels.shape != (count,) or not np.all(np.isin(labels, [0, 1, 2])):
        raise ValueError("Labels must be a one-dimensional 0/1/2 vector")
    if require_all_sections and set(labels.tolist()) != {0, 1, 2}:
        raise ValueError("Every section class must be represented")
    return labels


def _array_sha256(name: str, values: np.ndarray, dtype: str = "<f8") -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _exact_runtime() -> None:
    observed = {
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
    }
    if observed != EXPECTED_VERSIONS:
        raise RuntimeError(
            f"Compact CNN runtime drift: expected {EXPECTED_VERSIONS}, observed {observed}"
        )


def load_compact_cnn_spec(config_path: Path, repository_root: Path) -> CompactCnnSpec:
    """Load and reject any drift from the reviewed B5 contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported compact CNN schema")
    if payload.get("model_config_id") != "argus-compact-cnn-v1":
        raise ValueError("Unreviewed compact CNN identity")
    if payload.get("baseline_id") != "B5" or payload.get("model_family") != (
        "normal_only_depthwise_separable_section_encoder"
    ):
        raise ValueError("Unreviewed B5 model family")
    expected_input = {
        "representation": "frozen_logmel_db",
        "channels": 1,
        "time_frames": 198,
        "mel_bins": 64,
        "dtype": "float32",
        "axis_order": "batch_channel_time_mel",
    }
    if payload.get("input") != expected_input:
        raise ValueError("Compact CNN input contract drifted")
    expected_normalization = {
        "fit_role": "model_train_source_normal",
        "statistic": "per_mel_mean_and_population_standard_deviation_over_training_windows_and_time",
        "zero_scale_fallback": 1.0,
        "apply_before_encoder": True,
    }
    if payload.get("normalization") != expected_normalization:
        raise ValueError("Compact CNN normalization contract drifted")
    expected_architecture = {
        "stem_output_channels": 16,
        "stem_kernel_size": [3, 3],
        "stem_stride": [2, 2],
        "depthwise_separable_output_channels": [24, 32, 48, 64, 96, 128],
        "depthwise_separable_strides": [
            [1, 1],
            [2, 2],
            [1, 1],
            [2, 2],
            [1, 1],
            [2, 2],
        ],
        "depthwise_kernel_size": [3, 3],
        "convolution_bias": False,
        "batch_normalization": True,
        "batch_normalization_epsilon": 0.00001,
        "batch_normalization_momentum": 0.1,
        "activation": "relu6",
        "global_pooling": "adaptive_average_to_1x1",
        "embedding_dimension": 128,
        "embedding_activation": "identity",
        "classifier_class_count": 3,
        "classifier_bias": True,
        "sections": list(SECTIONS),
        "section_to_class": SECTION_TO_CLASS,
    }
    if payload.get("architecture") != expected_architecture:
        raise ValueError("Compact CNN architecture drifted")
    expected_training = {
        "implementation": "torch",
        "device": "cpu",
        "objective": "normal_only_section_identity_cross_entropy",
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "beta_1": 0.9,
        "beta_2": 0.999,
        "epsilon": 0.00000001,
        "batch_size": 64,
        "fixed_epochs": 12,
        "shuffle": True,
        "early_stopping": False,
        "scheduler": "none",
        "gradient_clipping": "none",
        "random_seed": 22082026,
        "cpu_threads": 1,
        "deterministic_algorithms": True,
    }
    if payload.get("training") != expected_training:
        raise ValueError("Compact CNN training contract drifted")
    expected_scoring = {
        "embedding": "pre_classifier_linear_output",
        "reference_fit_role": "model_train_source_normal",
        "reference_model": "section_conditional_ledoit_wolf_covariance",
        "window_score": "squared_mahalanobis_distance_to_known_section_normal_reference",
        "higher_score_more_anomalous": True,
        "recording_aggregation": "arithmetic_mean_over_exactly_five_windows",
        "threshold_fit_role": "threshold_calibration_source_normal_only",
    }
    if payload.get("scoring") != expected_scoring:
        raise ValueError("Compact CNN scoring contract drifted")
    expected_selection = {
        "architecture_search": False,
        "width_search": False,
        "embedding_dimension_search": False,
        "objective_search": False,
        "optimizer_search": False,
        "epoch_search": False,
        "seed_search": False,
        "score_search": False,
        "day22_dataset_training": False,
    }
    if payload.get("selection") != expected_selection:
        raise ValueError("Compact CNN selection contract drifted")
    if payload.get("runtime") != {
        "python_constraint": ">=3.12,<3.13",
        "numpy_version": "2.3.5",
        "scikit_learn_version": "1.9.0",
        "torch_version": "2.7.1+cpu",
    }:
        raise ValueError("Compact CNN runtime contract drifted")
    if payload.get("scope") != {
        "normal_only_training": True,
        "allow_anomalies_in_training": False,
        "allow_target_in_training": False,
        "allow_final_in_training": False,
        "apply_noise_augmentation": False,
        "apply_specaugment": False,
        "apply_mixup": False,
        "apply_domain_balancing": False,
        "apply_domain_adversarial_training": False,
        "apply_arcface": False,
        "claim_edge_ready": False,
        "claim_benchmark_effectiveness": False,
    }:
        raise ValueError("Compact CNN scope contract drifted")
    architecture = payload["architecture"]
    training = payload["training"]
    return CompactCnnSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        time_frames=payload["input"]["time_frames"],
        mel_bins=payload["input"]["mel_bins"],
        stem_output_channels=architecture["stem_output_channels"],
        block_output_channels=tuple(architecture["depthwise_separable_output_channels"]),
        block_strides=tuple(
            tuple(value) for value in architecture["depthwise_separable_strides"]
        ),
        embedding_dimension=architecture["embedding_dimension"],
        class_count=architecture["classifier_class_count"],
        batch_norm_epsilon=architecture["batch_normalization_epsilon"],
        batch_norm_momentum=architecture["batch_normalization_momentum"],
        learning_rate=training["learning_rate"],
        weight_decay=training["weight_decay"],
        betas=(training["beta_1"], training["beta_2"]),
        epsilon=training["epsilon"],
        batch_size=training["batch_size"],
        fixed_epochs=training["fixed_epochs"],
        random_seed=training["random_seed"],
        cpu_threads=training["cpu_threads"],
    )


def load_compact_cnn_smoke_spec(
    config_path: Path, repository_root: Path
) -> CompactCnnSmokeSpec:
    """Load the exact synthetic-only Day 22 experiment."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported compact CNN smoke schema")
    if payload.get("experiment_id") != "day22-compact-cnn-synthetic-smoke-v1":
        raise ValueError("Unreviewed Day 22 experiment identity")
    if payload.get("evidence_type") != "synthetic_software_verification_only":
        raise ValueError("Day 22 cannot be benchmark evidence")
    source = payload.get("source")
    if not isinstance(source, dict) or set(source) != {
        "model_config_path",
        "model_config_sha256",
    }:
        raise ValueError("Day 22 source contract drifted")
    model_path = _repository_path(
        repository_root, source["model_config_path"], "source.model_config_path"
    )
    model_hash = _require_sha256(
        source["model_config_sha256"], "source.model_config_sha256"
    )
    if _sha256_file(model_path) != model_hash:
        raise ValueError("Frozen compact CNN configuration hash mismatch")
    synthetic = payload.get("synthetic")
    expected_synthetic = {
        "section_count": 3,
        "train_normal_per_section": 24,
        "diagnostic_normal_per_section": 8,
        "diagnostic_shifted_per_section": 8,
        "noise_standard_deviation": 0.08,
        "shift_mel_bins": 7,
        "shift_strength": 1.5,
        "data_random_seed": 22082026,
    }
    if synthetic != expected_synthetic:
        raise ValueError("Day 22 synthetic fixture contract drifted")
    if payload.get("training_override") != {
        "batch_size": 12,
        "fixed_epochs": 12,
    }:
        raise ValueError("Day 22 synthetic execution contract drifted")
    acceptance = payload.get("acceptance")
    expected_acceptance = {
        "require_exact_repeat_model_fingerprint": True,
        "require_exact_repeat_loss_curve": True,
        "require_exact_repeat_embeddings": True,
        "require_exact_repeat_scores": True,
        "require_finite_gradients_parameters_losses_embeddings_and_scores": True,
        "require_full_fixed_epochs": 12,
        "minimum_synthetic_training_accuracy": 0.90,
        "require_final_loss_below_initial_loss": True,
        "minimum_shifted_to_normal_mean_score_ratio": 1.10,
        "minimum_synthetic_roc_auc": 0.70,
        "maximum_trainable_parameter_count": 5_000_000,
    }
    if acceptance != expected_acceptance:
        raise ValueError("Day 22 acceptance contract drifted")
    expected_scope = {
        "generate_synthetic_logmel": True,
        "load_dataset_manifest": False,
        "load_audio": False,
        "load_logmel_cache": False,
        "fit_dataset_normalization": False,
        "calculate_mimii_metrics": False,
        "fit_threshold": False,
        "select_architecture": False,
        "select_hyperparameters": False,
        "apply_augmentation": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 22 scope permissions drifted")
    output = payload.get("output")
    if not isinstance(output, dict) or set(output) != {"report_path"}:
        raise ValueError("Day 22 output contract drifted")
    return CompactCnnSmokeSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        experiment_id=payload["experiment_id"],
        model_config_path=model_path,
        model_config_sha256=model_hash,
        train_normal_per_section=synthetic["train_normal_per_section"],
        diagnostic_normal_per_section=synthetic["diagnostic_normal_per_section"],
        diagnostic_shifted_per_section=synthetic["diagnostic_shifted_per_section"],
        noise_standard_deviation=synthetic["noise_standard_deviation"],
        shift_mel_bins=synthetic["shift_mel_bins"],
        shift_strength=synthetic["shift_strength"],
        data_random_seed=synthetic["data_random_seed"],
        minimum_training_accuracy=acceptance["minimum_synthetic_training_accuracy"],
        minimum_score_ratio=acceptance[
            "minimum_shifted_to_normal_mean_score_ratio"
        ],
        minimum_roc_auc=acceptance["minimum_synthetic_roc_auc"],
        maximum_parameter_count=acceptance["maximum_trainable_parameter_count"],
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def fit_spectral_standardizer(
    training_normal: np.ndarray, time_frames: int, mel_bins: int
) -> SpectralStandardizer:
    """Fit one mean and population scale per mel bin from normal training only."""

    matrix = _finite_spectrograms(
        training_normal, time_frames, mel_bins, "training normal spectrograms"
    )
    mean = np.mean(matrix, axis=(0, 1), dtype=np.float64)
    observed_scale = np.std(matrix, axis=(0, 1), ddof=0, dtype=np.float64)
    zero_mask = observed_scale == 0.0
    scale = observed_scale.copy()
    scale[zero_mask] = 1.0
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
        raise ValueError("Training spectral standardizer is non-finite")
    return SpectralStandardizer(
        mean=mean,
        scale=scale,
        zero_scale_mel_count=int(np.sum(zero_mask)),
    )


def _fingerprint_model(
    model: nn.Module, standardizer: SpectralStandardizer, loss_curve: np.ndarray
) -> tuple[str, str, Mapping[str, str]]:
    arrays: list[tuple[str, np.ndarray]] = [
        ("standardizer_mean", standardizer.mean),
        ("standardizer_scale", standardizer.scale),
    ]
    arrays.extend(
        (f"state.{name}", tensor.detach().cpu().numpy())
        for name, tensor in model.state_dict().items()
    )
    learned_hashes = {
        name: _array_sha256(name, values, "<f8") for name, values in arrays
    }
    digest = hashlib.sha256()
    for name in sorted(learned_hashes):
        digest.update(f"{name}={learned_hashes[name]}\n".encode("ascii"))
    return (
        digest.hexdigest(),
        _array_sha256("loss_curve", loss_curve, "<f8"),
        learned_hashes,
    )


def train_compact_cnn(
    training_normal: np.ndarray,
    labels: np.ndarray,
    spec: CompactCnnSpec,
    *,
    batch_size: int | None = None,
    fixed_epochs: int | None = None,
) -> TrainedCompactCnn:
    """Train the reviewed B5 core deterministically on normal section labels."""

    _exact_runtime()
    matrix = _finite_spectrograms(
        training_normal, spec.time_frames, spec.mel_bins, "training spectrograms"
    )
    targets = _finite_labels(labels, matrix.shape[0])
    standardizer = fit_spectral_standardizer(
        matrix, spec.time_frames, spec.mel_bins
    )
    standardized = standardizer.transform(matrix, spec.time_frames, spec.mel_bins)
    actual_batch_size = spec.batch_size if batch_size is None else batch_size
    actual_epochs = spec.fixed_epochs if fixed_epochs is None else fixed_epochs
    if actual_batch_size <= 0 or actual_epochs <= 0:
        raise ValueError("Batch size and fixed epochs must be positive")

    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(spec.random_seed)
        model = CompactSectionEncoder(spec)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=spec.learning_rate,
            weight_decay=spec.weight_decay,
            betas=spec.betas,
            eps=spec.epsilon,
        )
        criterion = nn.CrossEntropyLoss()
        inputs = torch.from_numpy(standardized)
        target_tensor = torch.from_numpy(targets)
        shuffle_generator = torch.Generator(device="cpu")
        shuffle_generator.manual_seed(spec.random_seed + 1)
        epoch_losses: list[float] = []
        finite_gradients = True
        for _ in range(actual_epochs):
            model.train()
            order = torch.randperm(inputs.shape[0], generator=shuffle_generator)
            total_loss = 0.0
            for start in range(0, inputs.shape[0], actual_batch_size):
                indices = order[start : start + actual_batch_size]
                batch = inputs[indices]
                batch_targets = target_tensor[indices]
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(batch)
                loss = criterion(logits, batch_targets)
                if not torch.isfinite(loss):
                    raise ValueError("Compact CNN loss became non-finite")
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None and not torch.all(
                        torch.isfinite(parameter.grad)
                    ):
                        finite_gradients = False
                if not finite_gradients:
                    raise ValueError("Compact CNN gradient became non-finite")
                optimizer.step()
                if any(not torch.all(torch.isfinite(value)) for value in model.parameters()):
                    raise ValueError("Compact CNN parameter became non-finite")
                total_loss += float(loss.detach()) * int(indices.numel())
            epoch_losses.append(total_loss / int(inputs.shape[0]))
        model.eval()
        with torch.no_grad():
            logits, _ = model(inputs)
            accuracy = float(
                torch.mean((torch.argmax(logits, dim=1) == target_tensor).float())
            )
        loss_curve = np.asarray(epoch_losses, dtype=np.float64)
        parameter_count = int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        )
        model_hash, loss_hash, learned_hashes = _fingerprint_model(
            model, standardizer, loss_curve
        )
        return TrainedCompactCnn(
            model=model,
            standardizer=standardizer,
            loss_curve=loss_curve,
            training_accuracy=accuracy,
            gradient_finite=finite_gradients,
            parameter_count=parameter_count,
            model_fingerprint_sha256=model_hash,
            loss_curve_sha256=loss_hash,
            learned_array_sha256=learned_hashes,
        )
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic)


def extract_embeddings(
    trained: TrainedCompactCnn,
    values: np.ndarray,
    spec: CompactCnnSpec,
) -> np.ndarray:
    """Extract finite float64 pre-classifier embeddings."""

    matrix = _finite_spectrograms(
        values, spec.time_frames, spec.mel_bins, "embedding spectrograms"
    )
    standardized = trained.standardizer.transform(
        matrix, spec.time_frames, spec.mel_bins
    )
    trained.model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        tensor = torch.from_numpy(standardized)
        for start in range(0, tensor.shape[0], spec.batch_size):
            _, embedding = trained.model(tensor[start : start + spec.batch_size])
            outputs.append(embedding.detach().cpu().numpy().astype(np.float64))
    result = np.concatenate(outputs, axis=0)
    if result.shape != (matrix.shape[0], spec.embedding_dimension) or not np.all(
        np.isfinite(result)
    ):
        raise ValueError("Compact CNN embedding output is invalid")
    return result


def fit_section_references(
    embeddings: np.ndarray, labels: np.ndarray, embedding_dimension: int
) -> tuple[SectionReference, ...]:
    """Fit one deterministic shrinkage covariance reference per known section."""

    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != embedding_dimension or not np.all(
        np.isfinite(matrix)
    ):
        raise ValueError("Reference embeddings have invalid shape or values")
    targets = _finite_labels(labels, matrix.shape[0])
    references: list[SectionReference] = []
    for section, class_index in SECTION_TO_CLASS.items():
        selected = matrix[targets == class_index]
        if selected.shape[0] < 2:
            raise ValueError("Each section requires at least two normal embeddings")
        estimator = LedoitWolf(assume_centered=False, store_precision=True).fit(selected)
        center = np.asarray(estimator.location_, dtype=np.float64)
        precision = np.asarray(estimator.precision_, dtype=np.float64)
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(precision)):
            raise ValueError("Section reference contains non-finite values")
        references.append(
            SectionReference(
                section=section,
                class_index=class_index,
                center=center,
                precision=precision,
                training_embedding_count=selected.shape[0],
            )
        )
    return tuple(references)


def score_known_sections(
    embeddings: np.ndarray,
    labels: np.ndarray,
    references: Sequence[SectionReference],
    embedding_dimension: int,
) -> np.ndarray:
    """Return squared Mahalanobis distance to each sample's configured section."""

    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != embedding_dimension or not np.all(
        np.isfinite(matrix)
    ):
        raise ValueError("Scoring embeddings have invalid shape or values")
    targets = _finite_labels(
        labels, matrix.shape[0], require_all_sections=False
    )
    by_class = {reference.class_index: reference for reference in references}
    if set(by_class) != {0, 1, 2}:
        raise ValueError("Exactly one reference per section is required")
    scores = np.empty(matrix.shape[0], dtype=np.float64)
    for class_index, reference in by_class.items():
        mask = targets == class_index
        differences = matrix[mask] - reference.center
        scores[mask] = np.einsum(
            "ij,jk,ik->i", differences, reference.precision, differences
        )
    if not np.all(np.isfinite(scores)) or np.any(scores < -1e-8):
        raise ValueError("Section-conditional anomaly scores are invalid")
    return np.maximum(scores, 0.0)


def generate_synthetic_spectrograms(
    smoke: CompactCnnSmokeSpec, model: CompactCnnSpec
) -> SyntheticSpectrogramData:
    """Generate obvious section patterns and an artificial frequency shift."""

    rng = np.random.default_rng(smoke.data_random_seed)
    time_axis = np.linspace(0.0, 1.0, model.time_frames, endpoint=False)
    mel_axis = np.arange(model.mel_bins, dtype=np.float64)
    centers = (11.0, 31.0, 51.0)

    def create(count_per_section: int, shifted: bool) -> tuple[np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        labels: list[int] = []
        for class_index, center in enumerate(centers):
            primary = np.exp(-0.5 * np.square((mel_axis - center) / 2.5))
            harmonic_center = min(center + 8.0, model.mel_bins - 2.0)
            harmonic = 0.45 * np.exp(
                -0.5 * np.square((mel_axis - harmonic_center) / 2.0)
            )
            for _ in range(count_per_section):
                phase = rng.uniform(0.0, 2.0 * np.pi)
                modulation = 1.0 + 0.22 * np.sin(
                    2.0 * np.pi * (class_index + 1) * time_axis + phase
                )
                pattern = modulation[:, None] * (primary + harmonic)[None, :]
                sample = -45.0 + 12.0 * pattern
                sample += rng.normal(
                    0.0,
                    smoke.noise_standard_deviation,
                    size=(model.time_frames, model.mel_bins),
                )
                if shifted:
                    shifted_band = np.roll(primary, smoke.shift_mel_bins)
                    sample += (
                        12.0
                        * smoke.shift_strength
                        * modulation[:, None]
                        * shifted_band[None, :]
                    )
                rows.append(sample)
                labels.append(class_index)
        return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)

    train, train_labels = create(smoke.train_normal_per_section, False)
    normal, normal_labels = create(smoke.diagnostic_normal_per_section, False)
    shifted, shifted_labels = create(smoke.diagnostic_shifted_per_section, True)
    return SyntheticSpectrogramData(
        train_normal=train,
        train_labels=train_labels,
        diagnostic_normal=normal,
        diagnostic_normal_labels=normal_labels,
        diagnostic_shifted=shifted,
        diagnostic_shifted_labels=shifted_labels,
    )


def _reference_fingerprint(references: Sequence[SectionReference]) -> str:
    digest = hashlib.sha256()
    for reference in sorted(references, key=lambda item: item.class_index):
        for name, values in (
            (f"{reference.section}.center", reference.center),
            (f"{reference.section}.precision", reference.precision),
        ):
            digest.update(name.encode("ascii"))
            digest.update(b"=")
            digest.update(_array_sha256(name, values).encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/models/compact_cnn.py",
        "scripts/validate_compact_cnn.py",
        "configs/models/compact_cnn_v1.toml",
        "configs/experiments/day22_compact_cnn_smoke_v1.toml",
        "docs/compact_cnn_protocol.md",
        "requirements-day22-cnn-lock.txt",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
    match = contained and all(
        (repository_root / path).read_bytes() == committed[path]
        for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty_paths = sorted(
        line[3:].split(" -> ")[-1] for line in status if len(line) >= 4
    )
    preserved = [path for path in dirty_paths if path == "LICENSE"]
    expected_day22 = set(builder_paths) | {
        "requirements.txt",
        "requirements-lock.txt",
        "requirements-day22-cnn-lock.txt",
        "pyproject.toml",
        "configs/README.md",
        "tests/models/test_compact_cnn.py",
        "docs/definition_of_done.md",
        "docs/day22_review.md",
        "docs/decision_log.md",
        "docs/issue_tracker.md",
        "project/issues.json",
        "README.md",
        "tests/test_repository_smoke.py",
        "results/checkpoints/day22_compact_cnn_smoke_v1/report.json",
    }
    unexpected = [
        path for path in dirty_paths if path != "LICENSE" and path not in expected_day22
    ]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day22_builders": contained,
        "day22_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path)
            for path in builder_paths
            if (repository_root / path).exists()
        },
    }


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_compact_cnn_smoke(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Train twice on synthetic normal spectrograms and write Day 22 evidence."""

    smoke = load_compact_cnn_smoke_spec(config_path, repository_root)
    spec = load_compact_cnn_spec(smoke.model_config_path, repository_root)
    data = generate_synthetic_spectrograms(smoke, spec)
    first = train_compact_cnn(
        data.train_normal,
        data.train_labels,
        spec,
        batch_size=12,
        fixed_epochs=12,
    )
    second = train_compact_cnn(
        data.train_normal,
        data.train_labels,
        spec,
        batch_size=12,
        fixed_epochs=12,
    )
    first_train_embeddings = extract_embeddings(first, data.train_normal, spec)
    second_train_embeddings = extract_embeddings(second, data.train_normal, spec)
    first_normal_embeddings = extract_embeddings(first, data.diagnostic_normal, spec)
    second_normal_embeddings = extract_embeddings(second, data.diagnostic_normal, spec)
    first_shifted_embeddings = extract_embeddings(first, data.diagnostic_shifted, spec)
    second_shifted_embeddings = extract_embeddings(second, data.diagnostic_shifted, spec)
    first_references = fit_section_references(
        first_train_embeddings, data.train_labels, spec.embedding_dimension
    )
    second_references = fit_section_references(
        second_train_embeddings, data.train_labels, spec.embedding_dimension
    )
    normal_scores = score_known_sections(
        first_normal_embeddings,
        data.diagnostic_normal_labels,
        first_references,
        spec.embedding_dimension,
    )
    shifted_scores = score_known_sections(
        first_shifted_embeddings,
        data.diagnostic_shifted_labels,
        first_references,
        spec.embedding_dimension,
    )
    repeated_normal_scores = score_known_sections(
        second_normal_embeddings,
        data.diagnostic_normal_labels,
        second_references,
        spec.embedding_dimension,
    )
    repeated_shifted_scores = score_known_sections(
        second_shifted_embeddings,
        data.diagnostic_shifted_labels,
        second_references,
        spec.embedding_dimension,
    )
    normal_mean = float(np.mean(normal_scores))
    shifted_mean = float(np.mean(shifted_scores))
    score_ratio = shifted_mean / normal_mean
    labels = np.r_[
        np.zeros(normal_scores.size, dtype=np.int64),
        np.ones(shifted_scores.size, dtype=np.int64),
    ]
    synthetic_auc = roc_auc_binary(labels, np.r_[normal_scores, shifted_scores])
    exact_embeddings = (
        np.array_equal(first_train_embeddings, second_train_embeddings)
        and np.array_equal(first_normal_embeddings, second_normal_embeddings)
        and np.array_equal(first_shifted_embeddings, second_shifted_embeddings)
    )
    checks = {
        "exact_repeat_model_fingerprint": first.model_fingerprint_sha256
        == second.model_fingerprint_sha256,
        "exact_repeat_loss_curve": first.loss_curve_sha256
        == second.loss_curve_sha256,
        "exact_repeat_embeddings": exact_embeddings,
        "exact_repeat_reference": _reference_fingerprint(first_references)
        == _reference_fingerprint(second_references),
        "exact_repeat_scores": np.array_equal(normal_scores, repeated_normal_scores)
        and np.array_equal(shifted_scores, repeated_shifted_scores),
        "finite_gradients_parameters_losses_embeddings_and_scores": bool(
            first.gradient_finite
            and np.all(np.isfinite(first.loss_curve))
            and np.all(np.isfinite(first_train_embeddings))
            and np.all(np.isfinite(normal_scores))
            and np.all(np.isfinite(shifted_scores))
        ),
        "full_fixed_epochs": first.loss_curve.size == spec.fixed_epochs,
        "synthetic_training_accuracy_at_least_minimum": first.training_accuracy
        >= smoke.minimum_training_accuracy,
        "final_loss_below_initial_loss": first.loss_curve[-1] < first.loss_curve[0],
        "shifted_to_normal_mean_score_ratio_at_least_minimum": score_ratio
        >= smoke.minimum_score_ratio,
        "synthetic_roc_auc_at_least_minimum": synthetic_auc >= smoke.minimum_roc_auc,
        "parameter_count_at_most_planning_limit": first.parameter_count
        <= smoke.maximum_parameter_count,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        raise AssertionError(f"Day 22 compact CNN smoke acceptance failed: {checks}")
    builder = _git_builder_state(smoke.repository_root)
    report: dict[str, object] = {
        "schema_version": 1,
        "experiment_id": smoke.experiment_id,
        "evidence_type": "synthetic_software_verification_only",
        "date": "2026-08-25",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_precommit_software_gate"
        ),
        "question": (
            "Does the prospectively frozen B5 compact-CNN training, embedding, "
            "and scoring core execute deterministically before dataset training?"
        ),
        "configuration": {
            "experiment_path": _portable_path(smoke.config_path, smoke.repository_root),
            "experiment_sha256": _sha256_file(smoke.config_path),
            "model_path": _portable_path(smoke.model_config_path, smoke.repository_root),
            "model_sha256": smoke.model_config_sha256,
        },
        "builder": builder,
        "environment": {
            "python": platform.python_version(),
            **EXPECTED_VERSIONS,
            "device": "cpu",
            "deterministic_algorithms": True,
            "cpu_threads": spec.cpu_threads,
        },
        "architecture": {
            "input_shape": [1, spec.time_frames, spec.mel_bins],
            "stem_output_channels": spec.stem_output_channels,
            "block_output_channels": list(spec.block_output_channels),
            "block_strides": [list(value) for value in spec.block_strides],
            "embedding_dimension": spec.embedding_dimension,
            "class_count": spec.class_count,
            "parameter_count": first.parameter_count,
            "maximum_planning_parameter_count": smoke.maximum_parameter_count,
        },
        "training_contract": {
            "role": "synthetic_normal_only",
            "objective": "section_identity_cross_entropy",
            "optimizer": "adamw",
            "batch_size": 12,
            "fixed_epochs": spec.fixed_epochs,
            "random_seed": spec.random_seed,
            "augmentation": "none",
            "normalization_fit_source": "synthetic training normal only",
        },
        "synthetic_fixture": {
            "purpose": "software verification; not a pump fault or realistic noise model",
            "data_random_seed": smoke.data_random_seed,
            "train_normal_shape": list(data.train_normal.shape),
            "diagnostic_normal_shape": list(data.diagnostic_normal.shape),
            "diagnostic_shifted_shape": list(data.diagnostic_shifted.shape),
            "train_normal_sha256": _array_sha256(
                "train_normal", data.train_normal
            ),
            "diagnostic_normal_sha256": _array_sha256(
                "diagnostic_normal", data.diagnostic_normal
            ),
            "diagnostic_shifted_sha256": _array_sha256(
                "diagnostic_shifted", data.diagnostic_shifted
            ),
            "artificial_shift_mel_bins": smoke.shift_mel_bins,
            "artificial_shift_strength": smoke.shift_strength,
        },
        "training_evidence": {
            "epochs_completed": int(first.loss_curve.size),
            "initial_cross_entropy": float(first.loss_curve[0]),
            "final_cross_entropy": float(first.loss_curve[-1]),
            "minimum_cross_entropy": float(np.min(first.loss_curve)),
            "synthetic_training_accuracy": first.training_accuracy,
            "zero_scale_mel_count": first.standardizer.zero_scale_mel_count,
            "model_fingerprint_sha256": first.model_fingerprint_sha256,
            "loss_curve_sha256": first.loss_curve_sha256,
            "learned_array_count": len(first.learned_array_sha256),
            "learned_array_sha256": dict(first.learned_array_sha256),
        },
        "embedding_and_scoring_evidence": {
            "embedding_shape": list(first_train_embeddings.shape),
            "train_embeddings_sha256": _array_sha256(
                "train_embeddings", first_train_embeddings
            ),
            "normal_embeddings_sha256": _array_sha256(
                "normal_embeddings", first_normal_embeddings
            ),
            "shifted_embeddings_sha256": _array_sha256(
                "shifted_embeddings", first_shifted_embeddings
            ),
            "reference_model": "section_conditional_ledoit_wolf_covariance",
            "reference_fingerprint_sha256": _reference_fingerprint(first_references),
            "normal_score_mean": normal_mean,
            "shifted_score_mean": shifted_mean,
            "shifted_to_normal_mean_score_ratio": score_ratio,
            "synthetic_roc_auc": synthetic_auc,
            "normal_scores_sha256": _array_sha256("normal_scores", normal_scores),
            "shifted_scores_sha256": _array_sha256(
                "shifted_scores", shifted_scores
            ),
        },
        "acceptance": {
            "checks": checks,
            "all_checks_passed": True,
            "minimum_synthetic_training_accuracy": smoke.minimum_training_accuracy,
            "minimum_score_ratio": smoke.minimum_score_ratio,
            "minimum_synthetic_roc_auc": smoke.minimum_roc_auc,
        },
        "scope_guard": {
            "synthetic_logmel_generated": True,
            "dataset_manifest_loaded": False,
            "audio_loaded": False,
            "logmel_cache_loaded": False,
            "dataset_normalization_fitted": False,
            "mimii_metrics_calculated": False,
            "threshold_fitted": False,
            "architecture_selected": False,
            "hyperparameters_selected": False,
            "augmentation_applied": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "benchmark_performance_claimed": False,
            "edge_readiness_claimed": False,
        },
        "conclusion": (
            "The fixed B5 compact-CNN core passed synthetic software verification. "
            "This does not establish pump anomaly detection, domain generalisation, "
            "noise robustness, threshold quality, or edge readiness."
        ),
    }
    _atomic_write_json(smoke.report_path, report)
    return report
