"""Frozen Day 23 B5 compact-CNN source-development experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import TYPE_CHECKING, Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np
import sklearn
import torch
from torch import nn

from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.models.compact_cnn import (
    EXPECTED_VERSIONS,
    SECTION_TO_CLASS,
    SECTIONS,
    CompactCnnSpec,
    CompactSectionEncoder,
    SectionReference,
    SpectralStandardizer,
    TrainedCompactCnn,
    _exact_runtime,
    _fingerprint_model,
    _reference_fingerprint,
    fit_section_references,
    load_compact_cnn_spec,
    score_known_sections,
)


if TYPE_CHECKING:
    from argus.models.domain_generalization import SectionCenterCompactnessLoss


METHOD_ID = "compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq"
FIT_ROLE = "model_train_source_normal"
SCORE_ROLES = ("model_selection_source", "threshold_calibration_source")
LINEAGE_COLUMNS = (
    "row_index",
    "artifact_id",
    "parent_day12_artifact_id",
    "parent_file_id",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_split_role",
    "inherited_access_class",
    "section",
    "domain",
    "condition_label",
    "label",
    "window_index",
    "start_sample",
    "end_sample",
    "time_frame_count",
    "mel_band_count",
    "storage_dtype",
)
SCORE_COLUMNS = (
    "method_id",
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "split_role",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_access_class",
    "window_count",
    "score",
)
METRIC_COLUMNS = (
    "method_id",
    "split_role",
    "section",
    "domain",
    "normal_count",
    "anomaly_count",
    "roc_auc",
    "raw_pauc_at_0_1",
    "standardized_pauc_at_0_1",
    "threshold",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "accuracy_non_headline",
    "interpretation_warning",
)
COMPARISON_COLUMNS = (
    "split_role",
    "method_id",
    "method_status",
    "roc_auc",
    "standardized_pauc_at_0_1",
    "false_positive_rate",
    "recall",
    "f1",
    "interpretation",
)


@dataclass(frozen=True)
class CompactCnnDevelopmentSpec:
    repository_root: Path
    config_path: Path
    experiment_id: str
    source_paths: Mapping[str, Path]
    source_hashes: Mapping[str, str]
    expected_cache_shape: tuple[int, int, int]
    expected_cache_dtype: str
    expected_lineage_rows: int
    expected_recordings: int
    windows_per_recording: int
    training_windows: int
    training_windows_per_section: int
    scoring_windows_per_role_per_section: int
    scoring_normal_windows_per_role_per_section: int
    scoring_anomaly_windows_per_role_per_section: int
    normalizer_chunk_size: int
    embedding_batch_size: int
    maximum_false_positive_rate: float
    maximum_normal_false_positive_rate: float
    output_paths: Mapping[str, Path]


@dataclass(frozen=True)
class DevelopmentLineage:
    rows: tuple[Mapping[str, str], ...]
    training_indices: np.ndarray
    training_labels: np.ndarray
    scoring_indices: np.ndarray
    scoring_labels: np.ndarray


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


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or _sha256_file(path) != expected:
        raise ValueError(f"Frozen {label} hash mismatch")


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def load_development_spec(
    config_path: Path, repository_root: Path
) -> CompactCnnDevelopmentSpec:
    """Load and strictly validate the prospectively frozen Day 23 contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 23 schema")
    if payload.get("experiment_id") != "day23-compact-cnn-development-v1":
        raise ValueError("Unreviewed Day 23 experiment identity")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Day 23 must remain source-only")
    if payload.get("baseline_id") != "B5":
        raise ValueError("Day 23 baseline identity changed")
    expected_roles = {
        "model_fit": [FIT_ROLE],
        "ranking_diagnostics": ["model_selection_source"],
        "threshold_fit_and_diagnostics": ["threshold_calibration_source"],
        "prohibited": [
            "normal_validation_source",
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ],
    }
    if payload.get("roles") != expected_roles:
        raise ValueError("Day 23 role permissions drifted")
    expected_execution = {
        "normalizer_streaming_chunk_size": 64,
        "embedding_streaming_batch_size": 64,
        "normalizer_algorithm": (
            "deterministic_chunk_combined_population_moments_float64"
        ),
        "model_state_persisted": False,
        "run_single_predeclared_seed": True,
    }
    if payload.get("execution") != expected_execution:
        raise ValueError("Day 23 execution contract drifted")
    expected_evaluation = {
        "maximum_false_positive_rate": 0.1,
        "maximum_normal_false_positive_rate": 0.1,
        "threshold_comparison": "score_greater_than_or_equal",
        "report_overall_and_sections": True,
        "comparison_methods": [
            "handcrafted_rbf_ocsvm_frozen_day13",
            "all_features_ledoit_wolf_mahalanobis_sq",
            "dense_feature_autoencoder_reconstruction_mse",
            METHOD_ID,
        ],
        "comparison_status": (
            "descriptive_reused_development_roles_no_superiority_claim"
        ),
    }
    if payload.get("evaluation") != expected_evaluation:
        raise ValueError("Day 23 evaluation contract drifted")
    expected_scope = {
        "load_hash_pinned_logmel_cache": True,
        "fit_training_normal_normalizer": True,
        "train_frozen_compact_cnn": True,
        "fit_training_normal_section_references": True,
        "fit_calibration_normal_threshold": True,
        "calculate_source_development_metrics": True,
        "select_architecture": False,
        "select_optimizer": False,
        "select_epochs": False,
        "select_seed": False,
        "select_score": False,
        "select_threshold_policy": False,
        "apply_augmentation": False,
        "access_raw_audio": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
        "claim_final_performance": False,
        "claim_statistical_superiority": False,
        "claim_domain_generalisation": False,
        "claim_noise_robustness": False,
        "claim_edge_readiness": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 23 scope permissions drifted")

    source = payload.get("source")
    source_names = (
        "model_config",
        "day22_gate_report",
        "day21_cache_report",
        "logmel_cache",
        "lineage_csv",
        "frozen_ocsvm_metrics",
        "frozen_mahalanobis_metrics",
        "frozen_autoencoder_metrics",
    )
    if not isinstance(source, dict) or set(source) != {
        item
        for name in source_names
        for item in (f"{name}_path", f"{name}_sha256")
    }:
        raise ValueError("Day 23 frozen source set changed")
    source_paths = {
        name: _repository_path(
            repository_root, source[f"{name}_path"], f"source.{name}_path"
        )
        for name in source_names
    }
    source_hashes = {
        name: _require_sha256(
            source[f"{name}_sha256"], f"source.{name}_sha256"
        )
        for name in source_names
    }
    expected = payload.get("expected")
    exact_expected = {
        "cache_shape": [14700, 198, 64],
        "cache_dtype": "<f4",
        "lineage_rows": 14700,
        "recordings": 2940,
        "windows_per_recording": 5,
        "training_windows": 13500,
        "training_windows_per_section": 4500,
        "scoring_windows_per_role_per_section": 200,
        "scoring_normal_windows_per_role_per_section": 100,
        "scoring_anomaly_windows_per_role_per_section": 100,
    }
    if expected != exact_expected:
        raise ValueError("Day 23 expected dataset structure drifted")
    output = payload.get("output")
    output_names = ("score_csv", "metric_csv", "comparison_csv", "report")
    if not isinstance(output, dict) or set(output) != {
        f"{name}_path" for name in output_names
    }:
        raise ValueError("Day 23 output contract drifted")
    output_paths = {
        name: _repository_path(
            repository_root, output[f"{name}_path"], f"output.{name}_path"
        )
        for name in output_names
    }
    return CompactCnnDevelopmentSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        experiment_id=payload["experiment_id"],
        source_paths=source_paths,
        source_hashes=source_hashes,
        expected_cache_shape=tuple(expected["cache_shape"]),
        expected_cache_dtype=expected["cache_dtype"],
        expected_lineage_rows=expected["lineage_rows"],
        expected_recordings=expected["recordings"],
        windows_per_recording=expected["windows_per_recording"],
        training_windows=expected["training_windows"],
        training_windows_per_section=expected["training_windows_per_section"],
        scoring_windows_per_role_per_section=expected[
            "scoring_windows_per_role_per_section"
        ],
        scoring_normal_windows_per_role_per_section=expected[
            "scoring_normal_windows_per_role_per_section"
        ],
        scoring_anomaly_windows_per_role_per_section=expected[
            "scoring_anomaly_windows_per_role_per_section"
        ],
        normalizer_chunk_size=payload["execution"][
            "normalizer_streaming_chunk_size"
        ],
        embedding_batch_size=payload["execution"][
            "embedding_streaming_batch_size"
        ],
        maximum_false_positive_rate=payload["evaluation"][
            "maximum_false_positive_rate"
        ],
        maximum_normal_false_positive_rate=payload["evaluation"][
            "maximum_normal_false_positive_rate"
        ],
        output_paths=output_paths,
    )


def validate_frozen_inputs(experiment: CompactCnnDevelopmentSpec) -> None:
    for name, path in experiment.source_paths.items():
        _require_hash(path, experiment.source_hashes[name], name.replace("_", " "))
    day22 = json.loads(
        experiment.source_paths["day22_gate_report"].read_text(encoding="utf-8")
    )
    if (
        day22.get("run_status") != "accepted_committed_builder_rerun"
        or not day22.get("acceptance", {}).get("all_checks_passed")
    ):
        raise ValueError("Day 22 gate is not accepted")
    day21 = json.loads(
        experiment.source_paths["day21_cache_report"].read_text(encoding="utf-8")
    )
    if (
        day21.get("run_status") != "accepted_committed_builder_rerun"
        or not day21.get("parity", {}).get("all_checks_passed")
    ):
        raise ValueError("Day 21 cache is not accepted")


def load_and_validate_lineage(
    experiment: CompactCnnDevelopmentSpec,
) -> DevelopmentLineage:
    """Fail closed on every role, parent and window invariant before fitting."""

    with experiment.source_paths["lineage_csv"].open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != LINEAGE_COLUMNS:
            raise ValueError("Day 21 lineage columns changed")
        rows = tuple(dict(row) for row in reader)
    if len(rows) != experiment.expected_lineage_rows:
        raise ValueError("Day 23 lineage row count changed")
    if [int(row["row_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Lineage row indices are not contiguous")
    if len({row["artifact_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate log-mel artifact identity")
    allowed_roles = {FIT_ROLE, *SCORE_ROLES}
    if {row["inherited_split_role"] for row in rows} != allowed_roles:
        raise ValueError("Unexpected or missing Day 23 split role")
    if {row["section"] for row in rows} != set(SECTIONS):
        raise ValueError("Unexpected or missing section")
    if {row["domain"] for row in rows} != {"source"}:
        raise ValueError("Target domain entered Day 23")
    expected_access = {
        FIT_ROLE: "fit",
        "model_selection_source": "development",
        "threshold_calibration_source": "calibration",
    }
    for row in rows:
        role = row["inherited_split_role"]
        if row["inherited_access_class"] != expected_access[role]:
            raise ValueError("Role/access-class inheritance changed")
        if (
            int(row["time_frame_count"]) != experiment.expected_cache_shape[1]
            or int(row["mel_band_count"]) != experiment.expected_cache_shape[2]
            or row["storage_dtype"] != experiment.expected_cache_dtype
        ):
            raise ValueError("Lineage tensor shape or dtype changed")
        if row["condition_label"] not in {"normal", "anomaly"}:
            raise ValueError("Unknown condition label")
        expected_label = "0" if row["condition_label"] == "normal" else "1"
        if row["label"] != expected_label:
            raise ValueError("Condition and binary label disagree")
        if role == FIT_ROLE and (
            row["condition_label"] != "normal" or row["label"] != "0"
        ):
            raise ValueError("Anomaly entered Day 23 model fitting")

    role_counts = Counter(row["inherited_split_role"] for row in rows)
    if role_counts != Counter(
        {FIT_ROLE: 13500, SCORE_ROLES[0]: 600, SCORE_ROLES[1]: 600}
    ):
        raise ValueError("Day 23 role window counts changed")
    for section in SECTIONS:
        training = [
            row
            for row in rows
            if row["inherited_split_role"] == FIT_ROLE
            and row["section"] == section
        ]
        if len(training) != experiment.training_windows_per_section:
            raise ValueError("Section training-window count changed")
        for role in SCORE_ROLES:
            cell = [
                row
                for row in rows
                if row["inherited_split_role"] == role
                and row["section"] == section
            ]
            if len(cell) != experiment.scoring_windows_per_role_per_section:
                raise ValueError("Diagnostic role/section count changed")
            counts = Counter(row["condition_label"] for row in cell)
            if counts != Counter(
                {
                    "normal": experiment.scoring_normal_windows_per_role_per_section,
                    "anomaly": experiment.scoring_anomaly_windows_per_role_per_section,
                }
            ):
                raise ValueError("Diagnostic class balance changed")

    by_recording: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        by_recording[row["parent_file_id"]].append(row)
    if len(by_recording) != experiment.expected_recordings:
        raise ValueError("Day 23 recording count changed")
    invariant_fields = (
        "parent_file_sha256",
        "parent_recording_lineage",
        "inherited_split_role",
        "inherited_access_class",
        "section",
        "domain",
        "condition_label",
        "label",
    )
    for record_id, members in by_recording.items():
        if len(members) != experiment.windows_per_recording:
            raise ValueError(f"Recording {record_id} does not have five windows")
        if sorted(int(row["window_index"]) for row in members) != list(
            range(experiment.windows_per_recording)
        ):
            raise ValueError("Recording window indices changed")
        for field in invariant_fields:
            if len({row[field] for row in members}) != 1:
                raise ValueError(f"Recording parent metadata changed: {field}")

    training_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["inherited_split_role"] == FIT_ROLE],
        dtype=np.int64,
    )
    scoring_indices = np.asarray(
        [int(row["row_index"]) for row in rows if row["inherited_split_role"] in SCORE_ROLES],
        dtype=np.int64,
    )
    if training_indices.size != experiment.training_windows:
        raise ValueError("Day 23 training count changed")
    return DevelopmentLineage(
        rows=rows,
        training_indices=training_indices,
        training_labels=np.asarray(
            [SECTION_TO_CLASS[rows[index]["section"]] for index in training_indices],
            dtype=np.int64,
        ),
        scoring_indices=scoring_indices,
        scoring_labels=np.asarray(
            [SECTION_TO_CLASS[rows[index]["section"]] for index in scoring_indices],
            dtype=np.int64,
        ),
    )


def load_cache(
    experiment: CompactCnnDevelopmentSpec,
) -> np.memmap:
    cache = np.load(experiment.source_paths["logmel_cache"], mmap_mode="r")
    if not isinstance(cache, np.memmap):
        raise ValueError("Day 23 cache must remain memory-mappable")
    if cache.shape != experiment.expected_cache_shape or cache.dtype.str != (
        experiment.expected_cache_dtype
    ):
        raise ValueError("Day 23 cache shape or dtype changed")
    return cache


def fit_streaming_standardizer(
    cache: np.ndarray,
    indices: np.ndarray,
    *,
    chunk_size: int,
    mel_bins: int,
) -> SpectralStandardizer:
    """Combine deterministic float64 population moments without loading the cache."""

    selected = np.asarray(indices, dtype=np.int64)
    if selected.ndim != 1 or selected.size == 0 or chunk_size <= 0:
        raise ValueError("Normalizer indices and chunk size must be valid")
    mean = np.zeros(mel_bins, dtype=np.float64)
    m2 = np.zeros(mel_bins, dtype=np.float64)
    count = 0
    for start in range(0, selected.size, chunk_size):
        block = np.asarray(cache[selected[start : start + chunk_size]], dtype=np.float64)
        if block.ndim != 3 or block.shape[2] != mel_bins or not np.all(np.isfinite(block)):
            raise ValueError("Normalizer cache block is invalid")
        block_count = block.shape[0] * block.shape[1]
        block_mean = np.mean(block, axis=(0, 1), dtype=np.float64)
        block_m2 = np.sum(np.square(block - block_mean[None, None, :]), axis=(0, 1))
        total = count + block_count
        delta = block_mean - mean
        m2 += block_m2 + np.square(delta) * count * block_count / total
        mean += delta * block_count / total
        count = total
    scale = np.sqrt(np.maximum(m2 / count, 0.0))
    zero_mask = scale == 0.0
    scale[zero_mask] = 1.0
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
        raise ValueError("Day 23 normalizer is non-finite")
    return SpectralStandardizer(mean, scale, int(np.sum(zero_mask)))


def _standardized_batch(
    cache: np.ndarray,
    indices: np.ndarray,
    standardizer: SpectralStandardizer,
    spec: CompactCnnSpec,
) -> np.ndarray:
    raw = np.asarray(cache[indices])
    return _standardized_values(raw, standardizer, spec)


def _standardized_values(
    values: np.ndarray,
    standardizer: SpectralStandardizer,
    spec: CompactCnnSpec,
) -> np.ndarray:
    """Apply the fixed clean-training normalizer to raw log-mel matrices."""

    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (spec.time_frames, spec.mel_bins):
        raise ValueError("Streaming cache batch shape changed")
    values = (raw - standardizer.mean[None, None, :]) / standardizer.scale[None, None, :]
    result = values[:, None, :, :].astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("Streaming standardization produced non-finite values")
    return result


def train_streaming_compact_cnn(
    cache: np.ndarray,
    training_indices: np.ndarray,
    training_labels: np.ndarray,
    standardizer: SpectralStandardizer,
    spec: CompactCnnSpec,
    *,
    progress: Callable[[int, float], None] | None = None,
    epoch_training_features: Callable[[int], np.ndarray] | None = None,
    compactness_objective: SectionCenterCompactnessLoss | None = None,
) -> TrainedCompactCnn:
    """Train B5 from the frozen cache or one role-checked feature matrix per epoch.

    ``epoch_training_features`` is reserved for controlled waveform treatments
    such as DUE/DEMAND augmentation. It must return only the clean cache's
    ``training_indices`` in the same order. The clean cache remains the source
    for normalization and post-training diagnostics.

    The clean Model P ablation may supply a fresh compactness objective whose
    learnable centers are optimized alongside the encoder during fitting.
    """

    if compactness_objective is not None and epoch_training_features is not None:
        raise ValueError("The clean compactness ablation cannot use an epoch feature provider")
    _exact_runtime()
    indices = np.asarray(training_indices, dtype=np.int64)
    labels = np.asarray(training_labels, dtype=np.int64)
    if indices.ndim != 1 or labels.shape != indices.shape or set(labels.tolist()) != {0, 1, 2}:
        raise ValueError("Day 23 training labels are invalid")
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(spec.random_seed)
        model = CompactSectionEncoder(spec)
        parameters = tuple(model.parameters())
        if compactness_objective is not None:
            parameters += tuple(compactness_objective.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=spec.learning_rate,
            weight_decay=spec.weight_decay,
            betas=spec.betas,
            eps=spec.epsilon,
        )
        criterion = nn.CrossEntropyLoss()
        shuffle = torch.Generator(device="cpu")
        shuffle.manual_seed(spec.random_seed + 1)
        loss_curve: list[float] = []
        finite_gradients = True
        for epoch in range(spec.fixed_epochs):
            model.train()
            epoch_features = None
            if epoch_training_features is not None:
                epoch_features = np.asarray(epoch_training_features(epoch))
                if epoch_features.shape != (
                    indices.size,
                    spec.time_frames,
                    spec.mel_bins,
                ) or not np.all(np.isfinite(epoch_features)):
                    raise ValueError("Epoch training feature provider returned invalid data")
            order = torch.randperm(indices.size, generator=shuffle).numpy()
            total_loss = 0.0
            for start in range(0, indices.size, spec.batch_size):
                local = order[start : start + spec.batch_size]
                if epoch_features is None:
                    batch_indices = indices[local]
                    batch_values = _standardized_batch(
                        cache, batch_indices, standardizer, spec
                    )
                else:
                    batch_values = _standardized_values(
                        epoch_features[local], standardizer, spec
                    )
                inputs = torch.from_numpy(batch_values)
                targets = torch.from_numpy(labels[local])
                optimizer.zero_grad(set_to_none=True)
                logits, embeddings = model(inputs)
                if compactness_objective is None:
                    loss = criterion(logits, targets)
                else:
                    loss, _ = compactness_objective(logits, embeddings, targets)
                if not torch.isfinite(loss):
                    raise ValueError("Day 23 training loss became non-finite")
                loss.backward()
                for parameter in parameters:
                    if parameter.grad is not None and not torch.all(
                        torch.isfinite(parameter.grad)
                    ):
                        finite_gradients = False
                if not finite_gradients:
                    raise ValueError("Day 23 training gradient became non-finite")
                optimizer.step()
                if any(not torch.all(torch.isfinite(value)) for value in parameters):
                    raise ValueError("Day 23 model parameter became non-finite")
                total_loss += float(loss.detach()) * len(local)
            epoch_loss = total_loss / indices.size
            loss_curve.append(epoch_loss)
            if progress is not None:
                progress(epoch + 1, epoch_loss)
        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, indices.size, spec.batch_size):
                batch_indices = indices[start : start + spec.batch_size]
                logits, _ = model(
                    torch.from_numpy(
                        _standardized_batch(cache, batch_indices, standardizer, spec)
                    )
                )
                expected = torch.from_numpy(labels[start : start + spec.batch_size])
                correct += int(torch.sum(torch.argmax(logits, dim=1) == expected))
        losses = np.asarray(loss_curve, dtype=np.float64)
        model_hash, loss_hash, learned_hashes = _fingerprint_model(
            model, standardizer, losses
        )
        return TrainedCompactCnn(
            model=model,
            standardizer=standardizer,
            loss_curve=losses,
            training_accuracy=correct / indices.size,
            gradient_finite=finite_gradients,
            parameter_count=int(sum(value.numel() for value in model.parameters())),
            model_fingerprint_sha256=model_hash,
            loss_curve_sha256=loss_hash,
            learned_array_sha256=learned_hashes,
        )
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic)


def extract_streaming_embeddings(
    trained: TrainedCompactCnn,
    cache: np.ndarray,
    indices: np.ndarray,
    spec: CompactCnnSpec,
    batch_size: int,
) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    if selected.ndim != 1 or selected.size == 0 or batch_size <= 0:
        raise ValueError("Embedding selection is invalid")
    trained.model.eval()
    result = np.empty((selected.size, spec.embedding_dimension), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, selected.size, batch_size):
            batch_indices = selected[start : start + batch_size]
            _, embeddings = trained.model(
                torch.from_numpy(
                    _standardized_batch(
                        cache, batch_indices, trained.standardizer, spec
                    )
                )
            )
            result[start : start + len(batch_indices)] = (
                embeddings.detach().cpu().numpy().astype(np.float64)
            )
    if not np.all(np.isfinite(result)):
        raise ValueError("Day 23 embeddings are non-finite")
    return result


def aggregate_recording_scores(
    lineage: DevelopmentLineage,
    window_scores: np.ndarray,
    expected_windows: int,
) -> tuple[Mapping[str, object], ...]:
    scores = np.asarray(window_scores, dtype=np.float64)
    if scores.shape != (lineage.scoring_indices.size,) or not np.all(np.isfinite(scores)):
        raise ValueError("Day 23 window scores do not align with lineage")
    grouped: dict[str, list[tuple[Mapping[str, str], float]]] = defaultdict(list)
    for index, score in zip(lineage.scoring_indices, scores, strict=True):
        row = lineage.rows[int(index)]
        grouped[row["parent_file_id"]].append((row, float(score)))
    rows: list[Mapping[str, object]] = []
    for record_id, members in sorted(grouped.items()):
        if len(members) != expected_windows:
            raise ValueError(f"Recording {record_id} has an unexpected score count")
        first = members[0][0]
        rows.append(
            {
                "method_id": METHOD_ID,
                "record_id": record_id,
                "section": first["section"],
                "domain": first["domain"],
                "condition_label": first["condition_label"],
                "label": int(first["label"]),
                "split_role": first["inherited_split_role"],
                "parent_file_sha256": first["parent_file_sha256"],
                "parent_recording_lineage": first["parent_recording_lineage"],
                "inherited_access_class": first["inherited_access_class"],
                "window_count": len(members),
                "score": float(np.mean([score for _, score in members])),
            }
        )
    result = tuple(
        sorted(rows, key=lambda row: (str(row["split_role"]), str(row["section"]), str(row["record_id"])))
    )
    if len(result) != 240:
        raise ValueError("Day 23 must produce exactly 240 recording scores")
    return result


def fit_threshold(
    score_rows: Sequence[Mapping[str, object]], maximum_normal_fpr: float
) -> Mapping[str, object]:
    records = [
        ScoreRecord(
            record_id=str(row["record_id"]),
            fixture_partition="threshold_calibration",
            domain=str(row["domain"]),
            section=str(row["section"]),
            condition_label=str(row["condition_label"]),
            label=int(row["label"]),
            score=float(row["score"]),
            data_role=str(row["split_role"]),
        )
        for row in score_rows
        if row["split_role"] == "threshold_calibration_source"
        and row["condition_label"] == "normal"
        and int(row["label"]) == 0
    ]
    if len(records) != 60 or any(record.domain != "source" for record in records):
        raise ValueError("Threshold fit must contain 60 source calibration normals")
    return fit_conservative_normal_threshold(records, maximum_normal_fpr)


def evaluate_scores(
    score_rows: Sequence[Mapping[str, object]],
    experiment: CompactCnnDevelopmentSpec,
) -> tuple[tuple[Mapping[str, object], ...], Mapping[str, object]]:
    threshold_fit = fit_threshold(
        score_rows, experiment.maximum_normal_false_positive_rate
    )
    threshold = float(threshold_fit["threshold"])
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        role_rows = [row for row in score_rows if row["split_role"] == role]
        warning = (
            "reused ranking diagnostic; not an unbiased estimate"
            if role == "model_selection_source"
            else "threshold-fit diagnostic; not final performance"
        )
        for section in ("overall", *SECTIONS):
            group = role_rows if section == "overall" else [row for row in role_rows if row["section"] == section]
            labels = [int(row["label"]) for row in group]
            scores = [float(row["score"]) for row in group]
            pauc = partial_roc_auc_binary(
                labels, scores, experiment.maximum_false_positive_rate
            )
            fixed = threshold_metrics_binary(labels, scores, threshold)
            confusion = fixed["confusion_matrix"]
            rows.append(
                {
                    "method_id": METHOD_ID,
                    "split_role": role,
                    "section": section,
                    "domain": "source",
                    "normal_count": sum(label == 0 for label in labels),
                    "anomaly_count": sum(label == 1 for label in labels),
                    "roc_auc": roc_auc_binary(labels, scores),
                    "raw_pauc_at_0_1": float(pauc["raw_area"]),
                    "standardized_pauc_at_0_1": float(pauc["standardized_area"]),
                    "threshold": threshold,
                    "true_negative": confusion["true_negative"],
                    "false_positive": confusion["false_positive"],
                    "false_negative": confusion["false_negative"],
                    "true_positive": confusion["true_positive"],
                    "precision": fixed["precision"],
                    "recall": fixed["recall"],
                    "f1": fixed["f1"],
                    "false_positive_rate": fixed["false_positive_rate"],
                    "accuracy_non_headline": fixed["accuracy_non_headline"],
                    "interpretation_warning": warning,
                }
            )
    if len(rows) != 8:
        raise AssertionError("Day 23 must retain eight metric rows")
    return tuple(rows), threshold_fit


def _read_overall_rows(path: Path, expected_hash: str) -> tuple[Mapping[str, str], ...]:
    _require_hash(path, expected_hash, "frozen comparison metric table")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    overall = tuple(row for row in rows if row.get("section") == "overall")
    if len(overall) != 2:
        raise ValueError("Frozen metric table must contain two overall role rows")
    return overall


def build_comparison_rows(
    metric_rows: Sequence[Mapping[str, object]],
    experiment: CompactCnnDevelopmentSpec,
) -> tuple[Mapping[str, object], ...]:
    sources = (
        (
            "handcrafted_rbf_ocsvm_frozen_day13",
            _read_overall_rows(
                experiment.source_paths["frozen_ocsvm_metrics"],
                experiment.source_hashes["frozen_ocsvm_metrics"],
            ),
        ),
        (
            "all_features_ledoit_wolf_mahalanobis_sq",
            _read_overall_rows(
                experiment.source_paths["frozen_mahalanobis_metrics"],
                experiment.source_hashes["frozen_mahalanobis_metrics"],
            ),
        ),
        (
            "dense_feature_autoencoder_reconstruction_mse",
            _read_overall_rows(
                experiment.source_paths["frozen_autoencoder_metrics"],
                experiment.source_hashes["frozen_autoencoder_metrics"],
            ),
        ),
    )
    rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        candidates: list[tuple[str, Mapping[str, object], str]] = []
        for method_id, source_rows in sources:
            matches = [row for row in source_rows if row["split_role"] == role]
            if len(matches) != 1:
                raise ValueError("Frozen baseline role alignment changed")
            candidates.append((method_id, matches[0], "frozen_reference"))
        current = [
            row
            for row in metric_rows
            if row["split_role"] == role and row["section"] == "overall"
        ]
        if len(current) != 1:
            raise ValueError("Day 23 overall metric alignment changed")
        candidates.append((METHOD_ID, current[0], "day23_predeclared_single_seed"))
        for method_id, row, status in candidates:
            rows.append(
                {
                    "split_role": role,
                    "method_id": method_id,
                    "method_status": status,
                    "roc_auc": float(row["roc_auc"]),
                    "standardized_pauc_at_0_1": float(row["standardized_pauc_at_0_1"]),
                    "false_positive_rate": float(row["false_positive_rate"]),
                    "recall": float(row["recall"]),
                    "f1": "" if row.get("f1") in (None, "") else float(row["f1"]),
                    "interpretation": "development evidence only; no selection or superiority claim",
                }
            )
    return tuple(rows)


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    builder_paths = (
        "src/argus/models/compact_cnn_development.py",
        "scripts/run_compact_cnn_baseline.py",
        "configs/models/compact_cnn_v1.toml",
        "configs/experiments/day23_compact_cnn_development_v1.toml",
        "docs/compact_cnn_development_protocol.md",
        "requirements-day22-cnn-lock.txt",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=repository_root, check=False, capture_output=True
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
    match = contained and all(
        (repository_root / path).read_bytes() == committed[path] for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty_paths = sorted(line[3:].split(" -> ")[-1] for line in status if len(line) >= 4)
    expected_day23 = set(builder_paths) | {
        "README.md",
        "configs/README.md",
        "docs/day23_review.md",
        "docs/decision_log.md",
        "docs/definition_of_done.md",
        "docs/issue_tracker.md",
        "project/issues.json",
        "tests/models/test_compact_cnn_development.py",
        "tests/test_repository_smoke.py",
        "results/baselines/day23_compact_cnn_development_v1/development_scores.csv",
        "results/baselines/day23_compact_cnn_development_v1/section_metrics.csv",
        "results/baselines/day23_compact_cnn_development_v1/frozen_baseline_comparison.csv",
        "results/baselines/day23_compact_cnn_development_v1/report.json",
    }
    unexpected = [
        path for path in dirty_paths if path != "LICENSE" and path not in expected_day23
    ]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day23_builders": contained,
        "day23_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": [path for path in dirty_paths if path == "LICENSE"],
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path)
            for path in builder_paths
            if (repository_root / path).exists()
        },
    }


def run_compact_cnn_development(
    config_path: Path,
    repository_root: Path,
    *,
    progress: Callable[[int, float], None] | None = None,
) -> Mapping[str, object]:
    """Run the single frozen B5 source-development experiment and retain evidence."""

    _exact_runtime()
    experiment = load_development_spec(config_path, repository_root)
    validate_frozen_inputs(experiment)
    model_spec = load_compact_cnn_spec(
        experiment.source_paths["model_config"], repository_root
    )
    lineage = load_and_validate_lineage(experiment)
    cache = load_cache(experiment)
    standardizer = fit_streaming_standardizer(
        cache,
        lineage.training_indices,
        chunk_size=experiment.normalizer_chunk_size,
        mel_bins=model_spec.mel_bins,
    )
    trained = train_streaming_compact_cnn(
        cache,
        lineage.training_indices,
        lineage.training_labels,
        standardizer,
        model_spec,
        progress=progress,
    )
    training_embeddings = extract_streaming_embeddings(
        trained,
        cache,
        lineage.training_indices,
        model_spec,
        experiment.embedding_batch_size,
    )
    references = fit_section_references(
        training_embeddings, lineage.training_labels, model_spec.embedding_dimension
    )
    scoring_embeddings = extract_streaming_embeddings(
        trained,
        cache,
        lineage.scoring_indices,
        model_spec,
        experiment.embedding_batch_size,
    )
    window_scores = score_known_sections(
        scoring_embeddings,
        lineage.scoring_labels,
        references,
        model_spec.embedding_dimension,
    )
    score_rows = aggregate_recording_scores(
        lineage, window_scores, experiment.windows_per_recording
    )
    metric_rows, threshold_fit = evaluate_scores(score_rows, experiment)
    comparison_rows = build_comparison_rows(metric_rows, experiment)
    score_text = _csv_text(score_rows, SCORE_COLUMNS)
    metric_text = _csv_text(metric_rows, METRIC_COLUMNS)
    comparison_text = _csv_text(comparison_rows, COMPARISON_COLUMNS)
    _atomic_write_text(experiment.output_paths["score_csv"], score_text)
    _atomic_write_text(experiment.output_paths["metric_csv"], metric_text)
    _atomic_write_text(experiment.output_paths["comparison_csv"], comparison_text)
    overall = {
        role: next(
            row for row in metric_rows if row["split_role"] == role and row["section"] == "overall"
        )
        for role in SCORE_ROLES
    }
    builder = _git_builder_state(repository_root)
    report = {
        "schema_version": 1,
        "date": "2026-08-25",
        "evidence_type": "source_development_compact_cnn_baseline",
        "experiment_id": experiment.experiment_id,
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_pending_committed_builder_rerun"
        ),
        "question": "Does frozen B5 provide useful source-development anomaly evidence relative to frozen B1-B3?",
        "builder": builder,
        "inputs": {
            "experiment_config_path": _portable_path(config_path, repository_root),
            "experiment_config_sha256": _sha256_file(config_path),
            **{
                f"{name}_sha256": digest
                for name, digest in experiment.source_hashes.items()
            },
        },
        "lineage_validation": {
            "row_count": len(lineage.rows),
            "recording_count": len({row["parent_file_id"] for row in lineage.rows}),
            "role_window_counts": dict(sorted(Counter(row["inherited_split_role"] for row in lineage.rows).items())),
            "section_window_counts": dict(sorted(Counter(row["section"] for row in lineage.rows).items())),
            "domain_counts": dict(sorted(Counter(row["domain"] for row in lineage.rows).items())),
            "protected_recording_count": 0,
        },
        "method_policy": {
            "method_id": METHOD_ID,
            "input_shape": [1, model_spec.time_frames, model_spec.mel_bins],
            "embedding_dimension": model_spec.embedding_dimension,
            "parameter_count": trained.parameter_count,
            "training_role": FIT_ROLE,
            "training_window_count": lineage.training_indices.size,
            "fixed_epochs": model_spec.fixed_epochs,
            "random_seed": model_spec.random_seed,
            "per_mel_training_only_normalization": True,
            "section_identity_pretext": True,
            "section_conditional_ledoit_wolf_reference": True,
            "recording_aggregation": "arithmetic_mean_of_exactly_five_windows",
            "model_state_persisted": False,
            "selection_performed": False,
        },
        "training_evidence": {
            "epochs_completed": trained.loss_curve.size,
            "initial_cross_entropy_loss": float(trained.loss_curve[0]),
            "final_cross_entropy_loss": float(trained.loss_curve[-1]),
            "minimum_cross_entropy_loss": float(np.min(trained.loss_curve)),
            "training_section_accuracy_non_headline": trained.training_accuracy,
            "finite_gradients": trained.gradient_finite,
            "normalizer_zero_scale_mel_count": trained.standardizer.zero_scale_mel_count,
            "normalizer_mean_sha256": trained.learned_array_sha256["standardizer_mean"],
            "normalizer_scale_sha256": trained.learned_array_sha256["standardizer_scale"],
            "model_fingerprint_sha256": trained.model_fingerprint_sha256,
            "loss_curve_sha256": trained.loss_curve_sha256,
            "learned_array_count": len(trained.learned_array_sha256),
            "reference_fingerprint_sha256": _reference_fingerprint(references),
            "reference_training_counts": {
                reference.section: reference.training_embedding_count for reference in references
            },
        },
        "threshold_fit": threshold_fit,
        "development_results": overall,
        "artifacts": {
            "score_csv_path": _portable_path(experiment.output_paths["score_csv"], repository_root),
            "score_csv_sha256": hashlib.sha256(score_text.encode("utf-8")).hexdigest(),
            "metric_csv_path": _portable_path(experiment.output_paths["metric_csv"], repository_root),
            "metric_csv_sha256": hashlib.sha256(metric_text.encode("utf-8")).hexdigest(),
            "comparison_csv_path": _portable_path(experiment.output_paths["comparison_csv"], repository_root),
            "comparison_csv_sha256": hashlib.sha256(comparison_text.encode("utf-8")).hexdigest(),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "cpu_threads": model_spec.cpu_threads,
            "normalizer_calculation_dtype": "float64",
            "cache_storage_dtype": experiment.expected_cache_dtype,
        },
        "scope_guard": {
            "hash_pinned_logmel_cache_loaded": True,
            "training_normal_normalization_fitted": True,
            "frozen_model_trained": True,
            "training_normal_references_fitted": True,
            "calibration_normal_threshold_fitted": True,
            "source_development_metrics_calculated": True,
            "raw_audio_accessed": False,
            "augmentation_applied": False,
            "architecture_selected": False,
            "optimizer_selected": False,
            "epochs_selected": False,
            "seed_selected": False,
            "score_selected": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "final_performance_claimed": False,
            "statistical_superiority_claimed": False,
            "domain_generalisation_claimed": False,
            "noise_robustness_claimed": False,
            "edge_readiness_claimed": False,
        },
        "limitations": [
            "Both scored roles are reused source-domain development data.",
            "Only one prospectively fixed training seed was run.",
            "No target-domain, final-test, noise-robustness or edge result was calculated.",
            "Point estimates do not establish statistical superiority over B1-B3.",
            "Section identity is a training pretext, not a pump fault label.",
        ],
        "interpretation": "This is B5 source-development evidence; all outcomes are retained without post-hoc model change or winner selection.",
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(experiment.output_paths["report"], report_text)
    return report
