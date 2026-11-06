"""MIMII DUE + DEMAND paired source-development experiment for compact CNN B5.

Implements the Day 37 comparison protocol:
- Arm 1 (Control): Unaugmented B5 trained on frozen Day 21 log-mel cache.
- Arm 2 (Treatment): DEMAND-augmented B5 trained via DueDemandEpochLogMelProvider.
- Dual evaluation: Unaugmented development audio + held-out DEMAND evaluation conditions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gc
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import tomllib
from typing import Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np
import sklearn
import torch
from torch import nn

from argus.audio.due_demand_augmentation import (
    DueDemandArchiveRoleSpec,
    DueDemandTrainingDataset,
    DueTrainingRecording,
    _array_sha256,
    _keyed_rng,
    _load_verified_demand,
    load_due_demand_archive_role_spec,
    load_due_demand_training_noise_pool,
)
from argus.audio.mimii_demand_dataset import (
    EVAL_NOISE_ROLE,
    TRAIN_NOISE_ROLE,
    DemandNoiseRecording,
    load_demand_noise_pool,
)
from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.audio.noise_lineage import verify_demand_noise_pool_lineage
from argus.audio.waveform import (
    WaveformSpec,
    _load_audit,
    decode_verified_waveform,
    load_waveform_spec,
)
from argus.data.leakage import (
    RecordingIdentity,
    load_and_validate_recordings,
    load_leakage_spec,
)
from argus.data.manifest import sha256_file
from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.evaluation.temporal_aggregation import build_recording_window_score_rows
from argus.features.logmel import FeatureSpec, load_feature_spec
from argus.features.logmel_cache import (
    LogMelKernel,
    extract_logmel_matrix,
    make_logmel_kernel,
)
from argus.models.compact_cnn import (
    CompactCnnSpec,
    CompactSectionEncoder,
    SectionReference,
    SpectralStandardizer,
    TrainedCompactCnn,
    _exact_runtime,
    _fingerprint_model,
    fit_section_references,
    load_compact_cnn_spec,
    score_known_sections,
    SECTIONS,
    SECTION_TO_CLASS,
)
from argus.models.compact_cnn_development import (
    DevelopmentLineage,
    FIT_ROLE,
    SCORE_ROLES,
    _standardized_batch,
    _standardized_values,
    aggregate_recording_scores,
    extract_streaming_embeddings,
    fit_streaming_standardizer,
    load_and_validate_lineage,
    load_cache,
    train_streaming_compact_cnn,
)


METHOD_ID = "compact_cnn_section_encoder_ledoit_wolf_mahalanobis_sq"
EXPECTED_EXPERIMENT_ID = "due-demand-b5-augmentation-v1"
CONTROL_ID = "due-b5-unaugmented-v1"
TREATMENT_ID = "due-b5-demand-augmented-v1"

SCORE_COLUMNS = (
    "seed",
    "arm_id",
    "condition",
    "evaluation_condition",
    "snr_db",
    "split_role",
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "parent_file_sha256",
    "score",
)

WINDOW_SCORE_COLUMNS = (
    "seed",
    "arm_id",
    "condition",
    "evaluation_condition",
    "snr_db",
    "method_id",
    "record_id",
    "section",
    "domain",
    "condition_label",
    "label",
    "split_role",
    "parent_file_sha256",
    "window_count",
    "window_0_score",
    "window_1_score",
    "window_2_score",
    "window_3_score",
    "window_4_score",
    "score",
)

SECTION_METRIC_COLUMNS = (
    "seed",
    "arm_id",
    "condition",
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

SNR_DEGRADATION_COLUMNS = (
    "seed",
    "arm_id",
    "condition",
    "split_role",
    "evaluation_condition",
    "snr_db",
    "section",
    "normal_count",
    "anomaly_count",
    "roc_auc",
    "standardized_pauc_at_0_1",
    "threshold",
    "false_positive_rate",
    "recall",
    "precision",
    "f1",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError(f"{field} must be a 64-char lowercase SHA-256")
    return text


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class DueDemandEpochLogMelProvider:
    """Create augmented B5 training features from source-normal parents only.

    The rows supplied at construction must be the B5 lineage rows selected by
    ``training_indices`` and therefore define the exact order expected by the
    trainer. One augmented waveform is decoded per parent and epoch, then all
    inherited fixed windows are featurized from that same view.
    """

    def __init__(
        self,
        dataset: DueDemandTrainingDataset,
        training_window_rows: Sequence[Mapping[str, str]],
        feature_spec: FeatureSpec,
        *,
        window_samples: int,
        hop_samples: int,
        expected_time_frames: int,
        expected_mel_bins: int,
        clean_features: np.ndarray | None = None,
    ) -> None:
        if dataset.mode != "demand_augmented_train":
            raise ValueError("Epoch log-mel provider requires DEMAND-augmented training mode")
        if not training_window_rows or window_samples <= 0 or hop_samples <= 0:
            raise ValueError("Training windows and fixed window sizes are required")
        if expected_time_frames <= 0 or expected_mel_bins <= 0:
            raise ValueError("Expected log-mel shape must be positive")
        if feature_spec.sample_rate_hz != dataset.waveform_spec.target_sample_rate_hz:
            raise ValueError("Feature and waveform sample rates differ")
        if feature_spec.mel_band_count != expected_mel_bins:
            raise ValueError("Feature mel-band count differs from the frozen B5 model")

        self.dataset = dataset
        self.rows = tuple(dict(row) for row in training_window_rows)
        self.feature_spec = feature_spec
        self.window_samples = int(window_samples)
        self.hop_samples = int(hop_samples)
        self.expected_shape = (int(expected_time_frames), int(expected_mel_bins))
        self.kernel = make_logmel_kernel(feature_spec)
        self.last_provenance_rows: tuple[Mapping[str, object], ...] = ()
        self.clean_features = clean_features
        if clean_features is not None:
            if clean_features.shape != (len(self.rows), *self.expected_shape):
                raise ValueError("clean_features shape must match expected training shape")

        record_by_id = {item.recording.file_id: item for item in dataset.records}
        if len(record_by_id) != len(dataset.records):
            raise ValueError("DUE dataset contains duplicate source recording IDs")
        row_indices: dict[tuple[str, int], int] = {}
        windows_by_parent: dict[str, dict[int, int]] = {}
        role_counts: Counter[str] = Counter()
        for position, row in enumerate(self.rows):
            parent_id = str(row.get("parent_file_id", ""))
            role = str(row.get("inherited_split_role", ""))
            domain = str(row.get("domain", ""))
            condition = str(row.get("condition_label", ""))
            if role != "model_train_source_normal" or domain != "source" or condition != "normal":
                raise ValueError("Augmented B5 windows must inherit source-normal fit role")
            if parent_id not in record_by_id:
                raise ValueError("B5 training window has no matching DUE training parent")
            try:
                window_index = int(row["window_index"])
                start_sample = int(row["start_sample"])
                end_sample = int(row["end_sample"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("B5 training window bounds are incomplete") from error
            key = (parent_id, window_index)
            if window_index < 0 or key in row_indices:
                raise ValueError("B5 training windows have duplicate/invalid parent indices")
            if start_sample != window_index * self.hop_samples:
                raise ValueError("B5 training window start differs from the frozen hop")
            if end_sample - start_sample != self.window_samples:
                raise ValueError("B5 training window length differs from the frozen window")
            parent_samples = int(record_by_id[parent_id].audit_row["frame_count"])
            if end_sample > parent_samples:
                raise ValueError("B5 training window exceeds its parent recording")
            row_indices[key] = position
            windows_by_parent.setdefault(parent_id, {})[window_index] = position
            role_counts[parent_id] += 1

        if set(role_counts) != set(record_by_id):
            raise ValueError("B5 lineage does not cover exactly the DUE training parents")
        expected_per_parent = {
            max(0, 1 + (int(item.audit_row["frame_count"]) - self.window_samples) // self.hop_samples)
            for item in dataset.records
        }
        if len(expected_per_parent) != 1 or next(iter(expected_per_parent)) <= 0:
            raise ValueError("DUE training recordings do not share the fixed window count")
        expected_count = next(iter(expected_per_parent))
        if any(count != expected_count for count in role_counts.values()):
            raise ValueError("B5 lineage has missing or extra windows for a DUE parent")
        for parent_id in record_by_id:
            if set(windows_by_parent[parent_id]) != set(range(expected_count)):
                raise ValueError("B5 window lineage is not a complete fixed-window set")
        self.row_indices = row_indices
        self.windows_by_parent = windows_by_parent

    def __call__(self, epoch: int) -> np.ndarray:
        """Return ``[training_window, time, mel]`` float32 features for an epoch."""

        if epoch < 0:
            raise ValueError("Epoch number must be non-negative")
        self.dataset.set_epoch(epoch)
        values = np.empty(
            (len(self.rows), *self.expected_shape), dtype=np.dtype("<f4")
        )
        provenance: list[Mapping[str, object]] = []
        for dataset_index, item in enumerate(self.dataset.records):
            parent_id = item.recording.file_id
            sample = self.dataset[dataset_index]
            metadata = sample["provenance"]
            if not isinstance(metadata, Mapping):
                raise ValueError("DUE augmented view omitted provenance")
            if (
                metadata.get("parent_file_id") != parent_id
                or metadata.get("inherited_split_role") != "model_train_source_normal"
                or metadata.get("domain") != "source"
                or metadata.get("condition_label") != "normal"
                or metadata.get("epoch") != epoch
            ):
                raise ValueError("DUE augmented view provenance differs from fit scope")
            provenance.append(dict(metadata))

            if not metadata.get("augmentation_applied") and self.clean_features is not None:
                for window_index, position in self.windows_by_parent[parent_id].items():
                    values[position] = self.clean_features[position]
            else:
                waveform_tensor = sample["waveform"]
                if not hasattr(waveform_tensor, "detach"):
                    raise ValueError("DUE waveform view is not a tensor")
                waveform = waveform_tensor.detach().cpu().numpy()
                if waveform.ndim != 1:
                    raise ValueError("DUE waveform view must be mono")
                for window_index, position in self.windows_by_parent[parent_id].items():
                    start = window_index * self.hop_samples
                    end = start + self.window_samples
                    if end > waveform.size:
                        raise ValueError("DUE waveform view is shorter than its lineage window")
                    matrix = extract_logmel_matrix(
                        waveform[start:end], self.feature_spec, self.kernel
                    )
                    if matrix.shape != self.expected_shape or not np.all(np.isfinite(matrix)):
                        raise ValueError("DUE augmented log-mel feature shape/value is invalid")
                    values[position] = matrix.astype(np.float32)

        if not np.all(np.isfinite(values)):
            raise ValueError("DUE epoch log-mel batch contains non-finite values")
        self.last_provenance_rows = tuple(provenance)
        return values


def extract_embeddings_from_features(
    trained: TrainedCompactCnn,
    features: np.ndarray,
    standardizer: SpectralStandardizer,
    spec: CompactCnnSpec,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract embeddings from arbitrary precomputed (unstandardized) log-mel features."""
    trained.model.eval()
    count = features.shape[0]
    result = np.empty((count, spec.embedding_dimension), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            batch = features[start:end]
            standardized = _standardized_values(batch, standardizer, spec)
            _, embeddings = trained.model(torch.from_numpy(standardized))
            result[start:end] = embeddings.detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("Extracted embeddings are non-finite")
    return result


@dataclass
class DueDemandTrainingContext:
    config: Mapping[str, object]
    repository_root: Path
    config_path: Path
    waveform_spec: WaveformSpec
    feature_spec: FeatureSpec
    model_spec: CompactCnnSpec
    due_training_records: tuple[DueTrainingRecording, ...]
    training_window_rows: tuple[Mapping[str, str], ...]
    development_lineage: DevelopmentLineage
    clean_cache: np.memmap
    clean_training_features: np.ndarray
    standardizer: SpectralStandardizer
    base_waveforms: np.ndarray | None
    base_waveform_hashes: tuple[str, ...] | None
    train_noise_pool: tuple[DemandNoiseRecording, ...]
    eval_noise_pool: tuple[DemandNoiseRecording, ...]
    scoring_records: tuple[RecordingIdentity, ...]
    scoring_audit: Mapping[str, Mapping[str, str]]
    scoring_waveforms: Mapping[str, np.ndarray]
    temp_dir: tempfile.TemporaryDirectory | None = None

    def close(self) -> None:
        if self.temp_dir is not None:
            self.base_waveforms = None
            gc.collect()
            try:
                self.temp_dir.cleanup()
            except Exception:
                pass
            self.temp_dir = None


def load_due_demand_training_context(
    config_path: Path,
    repository_root: Path,
    *,
    predecode_audio: bool = True,
    progress: Callable[[str], None] | None = None,
) -> DueDemandTrainingContext:
    """Validate all data contracts, lineage, DEMAND noise pools, and return execution context."""
    root = repository_root.resolve()
    config_file = config_path.resolve()
    config_file.relative_to(root)
    payload = tomllib.loads(config_file.read_text(encoding="utf-8"))

    if payload.get("schema_version") != 1 or payload.get("experiment_id") != EXPECTED_EXPERIMENT_ID:
        raise ValueError(f"Unreviewed experiment identity: {payload.get('experiment_id')}")

    inputs = payload.get("inputs", {})
    required_inputs = (
        "manifest_csv", "audio_audit_csv", "split_csv",
        "model_config", "feature_config",
        "demand_audit_manifest", "demand_archive_roles",
    )
    for name in required_inputs:
        path_key = f"{name}_path"
        sha_key = f"{name}_sha256"
        if path_key not in inputs or sha_key not in inputs:
            raise ValueError(f"Missing input field in config: {name}")
        p = root / Path(inputs[path_key])
        expected_hash = _require_sha256(inputs[sha_key], sha_key)
        observed_hash = _sha256_file(p)
        if observed_hash != expected_hash:
            raise ValueError(f"Hash mismatch on {name}: expected {expected_hash}, got {observed_hash}")

    waveform_config_path = root / "configs/preprocessing/mimii_due_pump_waveform_v1.toml"
    waveform_spec = load_waveform_spec(waveform_config_path, root)
    feature_config_path = root / Path(inputs["feature_config_path"])
    feature_spec = load_feature_spec(feature_config_path, root)
    model_config_path = root / Path(inputs["model_config_path"])
    model_spec = load_compact_cnn_spec(model_config_path, root)

    leakage_config_path = root / "configs/leakage/mimii_due_pump_primary_v1.toml"
    leakage_spec = load_leakage_spec(leakage_config_path, root)
    recordings, _, _ = load_and_validate_recordings(leakage_spec)
    audit_by_id, _ = _load_audit(waveform_spec)

    role_counts = Counter(r.split_role for r in recordings)
    expected_split_counts = {
        "model_train_source_normal": 2700,
        "normal_validation_source": 300,
        "model_selection_source": 120,
        "threshold_calibration_source": 120,
        "final_source_test": 360,
        "reserved_target_adaptation_normal": 9,
        "final_target_test": 600,
    }
    for role, expected_count in expected_split_counts.items():
        if role_counts[role] != expected_count:
            raise ValueError(f"Split role count mismatch for {role}: expected {expected_count}, observed {role_counts[role]}")

    section_train_counts = Counter(r.section for r in recordings if r.split_role == "model_train_source_normal")
    if section_train_counts != Counter({"00": 900, "01": 900, "02": 900}):
        raise ValueError(f"Training recordings per section must be exactly 900 each, observed: {section_train_counts}")

    cache_lineage_path = root / "outputs/representations/day21_logmel_cache_v1/lineage.csv"
    with cache_lineage_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        lineage_rows = tuple(dict(r) for r in reader)

    if len(lineage_rows) != 14700:
        raise ValueError(f"Day 21 cache lineage must have 14700 rows, observed: {len(lineage_rows)}")

    lineage_role_counts = Counter(r["inherited_split_role"] for r in lineage_rows)
    if lineage_role_counts != Counter({"model_train_source_normal": 13500, "model_selection_source": 600, "threshold_calibration_source": 600}):
        raise ValueError(f"Day 21 lineage role window counts changed: {lineage_role_counts}")

    training_lineage_rows = tuple(r for r in lineage_rows if r["inherited_split_role"] == "model_train_source_normal")
    if len(training_lineage_rows) != 13500:
        raise ValueError(f"Expected 13500 training lineage rows, observed: {len(training_lineage_rows)}")

    demand_roles_path = root / Path(inputs["demand_archive_roles_path"])
    archive_roles = load_due_demand_archive_role_spec(demand_roles_path, root)
    if len(archive_roles.training_archive_sha256s) != 10:
        raise ValueError("Expected 10 DEMAND training archive groups")
    if len(archive_roles.evaluation_archive_sha256s) != 7:
        raise ValueError("Expected 7 DEMAND evaluation archive groups")

    train_noise_pool = load_due_demand_training_noise_pool(
        archive_roles, root, authorization_reference="project-owner-authorized-demand-use-2026-10-03"
    )
    eval_noise_pool = load_demand_noise_pool(
        root,
        archive_roles.audit_manifest_path,
        archive_sha256s=archive_roles.evaluation_archive_sha256s,
        pool_role=EVAL_NOISE_ROLE,
        authorization_reference="project-owner-authorized-demand-use-2026-10-03",
        reject_unusable_candidates=True,
    )
    verify_demand_noise_pool_lineage(train_noise_pool, eval_noise_pool)

    train_recordings = [r for r in recordings if r.split_role == "model_train_source_normal"]
    train_record_by_id = {r.file_id: r for r in train_recordings}
    due_training_records = tuple(
        DueTrainingRecording(recording=r, audit_row=audit_by_id[r.file_id])
        for r in train_recordings
    )

    day23_config_path = root / "configs/experiments/day23_compact_cnn_development_v1.toml"
    from argus.models.compact_cnn_development import load_development_spec
    day23_spec = load_development_spec(day23_config_path, root)
    development_lineage = load_and_validate_lineage(day23_spec)
    clean_cache = load_cache(day23_spec)

    clean_training_features = np.asarray(clean_cache[development_lineage.training_indices])
    standardizer = fit_streaming_standardizer(
        clean_cache,
        development_lineage.training_indices,
        chunk_size=day23_spec.normalizer_chunk_size,
        mel_bins=model_spec.mel_bins,
    )

    scoring_roles = ("model_selection_source", "threshold_calibration_source")
    scoring_record_list = [r for r in recordings if r.split_role in scoring_roles]
    if len(scoring_record_list) != 240:
        raise ValueError(f"Expected 240 scoring recordings, got {len(scoring_record_list)}")
    scoring_records = tuple(scoring_record_list)

    temp_dir = None
    base_waveforms = None
    base_waveform_hashes = None
    scoring_waveforms: dict[str, np.ndarray] = {}

    if predecode_audio:
        if progress:
            progress("Pre-decoding and verifying 2,700 source-normal training waveforms...")
        temp_dir = tempfile.TemporaryDirectory()
        temp_memmap_path = Path(temp_dir.name) / "train_waveforms.dat"
        base_waveforms = np.memmap(str(temp_memmap_path), dtype="<f4", mode="w+", shape=(2700, 160000))
        hashes: list[str] = []
        for i, item in enumerate(due_training_records):
            decoded = decode_verified_waveform(waveform_spec, item.recording, item.audit_row)
            base = np.asarray(decoded.samples, dtype=np.float32)
            base_waveforms[i] = base
            hashes.append(_array_sha256(base))
            if progress and (i + 1) % 500 == 0:
                progress(f"Decoded {i + 1}/2700 training waveforms...")
        base_waveforms.flush()
        base_waveform_hashes = tuple(hashes)

        if progress:
            progress("Pre-decoding and verifying 240 development scoring waveforms...")
        for i, r in enumerate(scoring_records):
            decoded = decode_verified_waveform(waveform_spec, r, audit_by_id[r.file_id])
            scoring_waveforms[r.file_id] = np.asarray(decoded.samples, dtype=np.float32)

    return DueDemandTrainingContext(
        config=payload,
        repository_root=root,
        config_path=config_file,
        waveform_spec=waveform_spec,
        feature_spec=feature_spec,
        model_spec=model_spec,
        due_training_records=due_training_records,
        training_window_rows=training_lineage_rows,
        development_lineage=development_lineage,
        clean_cache=clean_cache,
        clean_training_features=clean_training_features,
        standardizer=standardizer,
        base_waveforms=base_waveforms,
        base_waveform_hashes=base_waveform_hashes,
        train_noise_pool=train_noise_pool,
        eval_noise_pool=eval_noise_pool,
        scoring_records=scoring_records,
        scoring_audit=audit_by_id,
        scoring_waveforms=scoring_waveforms,
        temp_dir=temp_dir,
    )


def _condition_window_rows(
    lineage: DevelopmentLineage,
    window_scores: np.ndarray,
    record_rows: Sequence[Mapping[str, object]],
    *,
    seed: int,
    arm_id: str,
    condition: str,
    evaluation_condition: str,
    snr_db: object,
) -> list[dict[str, object]]:
    """Build K=5 window-score rows for one seed/arm/condition and verify mean parity.

    The recording-level `score` written to `development_scores.csv` is the arithmetic
    mean of the five window scores. This helper re-builds the window rows and asserts
    that their mean reproduces the already-computed recording score exactly.
    """
    window_rows = build_recording_window_score_rows(
        lineage.rows,
        lineage.scoring_indices,
        window_scores,
        method_id=METHOD_ID,
    )
    record_by_id = {str(row["record_id"]): row for row in record_rows}
    if len(record_by_id) != len(record_rows):
        raise ValueError("Duplicate record_id in B5 recording scores")
    if len(record_by_id) != len(window_rows):
        raise ValueError(
            f"Window/record count mismatch: {len(window_rows)} windows vs {len(record_by_id)} records"
        )

    merged: list[dict[str, object]] = []
    for window_row in window_rows:
        record_id = str(window_row["record_id"])
        if record_id not in record_by_id:
            raise ValueError(f"Window row {record_id!r} has no recording score")
        record_score = float(record_by_id[record_id]["score"])
        window_score = float(window_row["score"])
        if abs(window_score - record_score) > 1e-12:
            raise ValueError(
                f"Window-mean parity failure for {record_id!r}: "
                f"{window_score:.17g} != {record_score:.17g}"
            )
        merged.append(
            {
                "seed": seed,
                "arm_id": arm_id,
                "condition": condition,
                "evaluation_condition": evaluation_condition,
                "snr_db": snr_db,
                **window_row,
            }
        )
    return merged


def _train_window_rows(
    lineage: DevelopmentLineage,
    window_scores: np.ndarray,
    *,
    seed: int,
    arm_id: str,
    condition: str,
) -> list[dict[str, object]]:
    """Build K=5 window rows for `model_train_source_normal` (fit-role export)."""
    window_rows = build_recording_window_score_rows(
        lineage.rows,
        lineage.training_indices,
        window_scores,
        method_id=METHOD_ID,
    )
    if len(window_rows) != 2700:
        raise ValueError(f"Expected 2,700 training recordings, got {len(window_rows)}")
    merged: list[dict[str, object]] = []
    for window_row in window_rows:
        if window_row["split_role"] != "model_train_source_normal":
            raise ValueError(
                f"Training window export encountered role {window_row['split_role']!r}"
            )
        if int(window_row["label"]) != 0:
            raise ValueError(
                f"Training window export encountered label {window_row['label']!r}"
            )
        merged.append(
            {
                "seed": seed,
                "arm_id": arm_id,
                "condition": condition,
                "evaluation_condition": "train_normal",
                "snr_db": "none",
                **window_row,
            }
        )
    return merged


def _fit_normal_threshold(score_rows: Sequence[Mapping[str, object]], max_fpr: float = 0.1) -> float:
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
    if len(records) != 60:
        raise ValueError(f"Threshold fit requires exactly 60 calibration normals, got {len(records)}")
    fit = fit_conservative_normal_threshold(records, max_fpr)
    return float(fit["threshold"])


def _evaluate_condition_scores(
    score_rows: Sequence[Mapping[str, object]],
    threshold: float,
    max_fpr: float = 0.1,
) -> list[dict[str, object]]:
    metric_rows: list[dict[str, object]] = []
    for role in SCORE_ROLES:
        role_rows = [r for r in score_rows if r["split_role"] == role]
        warning = (
            "reused ranking diagnostic; not an unbiased estimate"
            if role == "model_selection_source"
            else "threshold-fit diagnostic; not final performance"
        )
        for section in ("overall", *SECTIONS):
            group = role_rows if section == "overall" else [r for r in role_rows if r["section"] == section]
            labels = [int(r["label"]) for r in group]
            scores = [float(r["score"]) for r in group]
            pauc = partial_roc_auc_binary(labels, scores, max_fpr)
            fixed = threshold_metrics_binary(labels, scores, threshold)
            confusion = fixed["confusion_matrix"]
            metric_rows.append({
                "split_role": role,
                "section": section,
                "domain": "source",
                "normal_count": sum(l == 0 for l in labels),
                "anomaly_count": sum(l == 1 for l in labels),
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
            })
    return metric_rows


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        commit = "unknown"
    return {
        "git_commit_at_run": commit,
        "clean_working_tree_policy": "clean-working-tree required for accepted replays",
    }


def run_due_demand_b5_comparison(
    config_path: Path,
    repository_root: Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Mapping[str, object]:
    """Execute the full 3-seed paired DUE + DEMAND B5 experiment and write artifacts."""
    _exact_runtime()
    context = load_due_demand_training_context(config_path, repository_root, progress=progress)

    try:
        config = context.config
        training_cfg = config.get("training", {})
        seeds = tuple(int(s) for s in training_cfg.get("paired_seeds", [22082026, 22082027, 22082028]))
        fixed_epochs = int(training_cfg.get("fixed_epochs", 12))
        prob = float(training_cfg.get("augmentation_training_probability", 0.5))
        train_snrs = tuple(float(v) for v in training_cfg.get("augmentation_snr_db_values", [-6.0, 0.0, 6.0, 12.0]))
        eval_cfg = config.get("evaluation", {})
        eval_snrs = tuple(float(v) for v in eval_cfg.get("derived_noise_snr_db_values", [12.0, 6.0, 0.0, -6.0]))

        output_cfg = config.get("output", {})
        output_dir = context.repository_root / Path(output_cfg.get("output_directory", "results/checkpoints/day37_due_demand_b5_v1"))
        score_csv_path = context.repository_root / Path(output_cfg.get("score_csv_path", output_dir / "development_scores.csv"))
        snr_metric_csv_path = context.repository_root / Path(output_cfg.get("snr_metric_csv_path", output_dir / "snr_degradation_metrics.csv"))
        section_metric_csv_path = context.repository_root / Path(output_cfg.get("section_metric_csv_path", output_dir / "section_metrics.csv"))
        window_score_csv_path = context.repository_root / Path(
            output_cfg.get("window_score_csv_path", output_dir / "development_window_scores.csv")
        )
        train_window_score_csv_path = context.repository_root / Path(
            output_cfg.get("train_window_score_csv_path", output_dir / "train_normal_window_scores.csv")
        )
        report_json_path = context.repository_root / Path(output_cfg.get("report_json_path", output_dir / "report.json"))

        all_score_rows: list[dict[str, object]] = []
        all_section_metric_rows: list[dict[str, object]] = []
        all_snr_metric_rows: list[dict[str, object]] = []
        all_window_rows: list[dict[str, object]] = []
        all_train_window_rows: list[dict[str, object]] = []
        seed_summaries: list[dict[str, object]] = []

        lineage = context.development_lineage
        kernel = make_logmel_kernel(context.feature_spec)

        for seed_idx, seed in enumerate(seeds):
            if progress:
                progress(f"\n======================================================\nExecuting Paired Seed {seed_idx + 1}/{len(seeds)}: {seed}\n======================================================")

            from dataclasses import replace
            spec_seed = replace(context.model_spec, random_seed=seed, fixed_epochs=fixed_epochs)

            # -----------------------------------------------------------------
            # Arm 1: Control (Unaugmented B5)
            # -----------------------------------------------------------------
            if progress:
                progress(f"[{seed}] Training Arm 1 (Control: Unaugmented B5)...")

            def train_progress_ctrl(epoch: int, loss: float) -> None:
                if progress:
                    progress(f"  [Arm 1 Control - Seed {seed}] Epoch {epoch:02d}/{fixed_epochs} loss={loss:.6f}")

            trained_ctrl = train_streaming_compact_cnn(
                context.clean_cache,
                lineage.training_indices,
                lineage.training_labels,
                context.standardizer,
                spec_seed,
                progress=train_progress_ctrl,
            )

            train_embeddings_ctrl = extract_streaming_embeddings(
                trained_ctrl,
                context.clean_cache,
                lineage.training_indices,
                spec_seed,
                batch_size=64,
            )
            references_ctrl = fit_section_references(
                train_embeddings_ctrl, lineage.training_labels, spec_seed.embedding_dimension
            )
            train_window_scores_ctrl = score_known_sections(
                train_embeddings_ctrl,
                lineage.training_labels,
                references_ctrl,
                spec_seed.embedding_dimension,
            )
            all_train_window_rows.extend(
                _train_window_rows(
                    lineage,
                    train_window_scores_ctrl,
                    seed=seed,
                    arm_id=CONTROL_ID,
                    condition="unaugmented_control",
                )
            )

            # -----------------------------------------------------------------
            # Arm 2: Treatment (DEMAND-Augmented B5)
            # -----------------------------------------------------------------
            if progress:
                progress(f"[{seed}] Training Arm 2 (Treatment: DEMAND-Augmented B5)...")

            dataset_aug = DueDemandTrainingDataset(
                context.due_training_records,
                waveform_spec=context.waveform_spec,
                mode="demand_augmented_train",
                seed=seed,
                noise_records=context.train_noise_pool,
                snr_db_values=train_snrs,
                augmentation_probability=prob,
                base_waveforms=context.base_waveforms,
                base_waveform_hashes=context.base_waveform_hashes,
            )

            provider = DueDemandEpochLogMelProvider(
                dataset=dataset_aug,
                training_window_rows=context.training_window_rows,
                feature_spec=context.feature_spec,
                window_samples=32000,
                hop_samples=32000,
                expected_time_frames=context.model_spec.time_frames,
                expected_mel_bins=context.model_spec.mel_bins,
                clean_features=context.clean_training_features,
            )

            def train_progress_aug(epoch: int, loss: float) -> None:
                if progress:
                    progress(f"  [Arm 2 Treatment - Seed {seed}] Epoch {epoch:02d}/{fixed_epochs} loss={loss:.6f}")

            trained_aug = train_streaming_compact_cnn(
                context.clean_cache,
                lineage.training_indices,
                lineage.training_labels,
                context.standardizer,
                spec_seed,
                progress=train_progress_aug,
                epoch_training_features=provider,
            )

            if progress:
                progress(f"[{seed}] Extracting deterministic post-epoch-12 features for Arm 2 covariance reference...")
            ref_features_aug = provider(12)
            train_embeddings_aug = extract_embeddings_from_features(
                trained_aug,
                ref_features_aug,
                context.standardizer,
                spec_seed,
                batch_size=64,
            )
            references_aug = fit_section_references(
                train_embeddings_aug, lineage.training_labels, spec_seed.embedding_dimension
            )
            train_window_scores_aug = score_known_sections(
                train_embeddings_aug,
                lineage.training_labels,
                references_aug,
                spec_seed.embedding_dimension,
            )
            all_train_window_rows.extend(
                _train_window_rows(
                    lineage,
                    train_window_scores_aug,
                    seed=seed,
                    arm_id=TREATMENT_ID,
                    condition="demand_augmented_treatment",
                )
            )

            # -----------------------------------------------------------------
            # Evaluation Condition 1: Clean (Unaugmented) Development Audio
            # -----------------------------------------------------------------
            if progress:
                progress(f"[{seed}] Evaluating clean development condition...")

            clean_scoring_embeddings_ctrl = extract_streaming_embeddings(
                trained_ctrl, context.clean_cache, lineage.scoring_indices, spec_seed, batch_size=64
            )
            clean_window_scores_ctrl = score_known_sections(
                clean_scoring_embeddings_ctrl, lineage.scoring_labels, references_ctrl, spec_seed.embedding_dimension
            )
            clean_record_scores_ctrl = aggregate_recording_scores(lineage, clean_window_scores_ctrl, 5)
            threshold_ctrl = _fit_normal_threshold(clean_record_scores_ctrl, max_fpr=0.1)
            all_window_rows.extend(
                _condition_window_rows(
                    lineage,
                    clean_window_scores_ctrl,
                    clean_record_scores_ctrl,
                    seed=seed,
                    arm_id=CONTROL_ID,
                    condition="unaugmented_control",
                    evaluation_condition="clean",
                    snr_db="none",
                )
            )

            clean_scoring_embeddings_aug = extract_streaming_embeddings(
                trained_aug, context.clean_cache, lineage.scoring_indices, spec_seed, batch_size=64
            )
            clean_window_scores_aug = score_known_sections(
                clean_scoring_embeddings_aug, lineage.scoring_labels, references_aug, spec_seed.embedding_dimension
            )
            clean_record_scores_aug = aggregate_recording_scores(lineage, clean_window_scores_aug, 5)
            threshold_aug = _fit_normal_threshold(clean_record_scores_aug, max_fpr=0.1)
            all_window_rows.extend(
                _condition_window_rows(
                    lineage,
                    clean_window_scores_aug,
                    clean_record_scores_aug,
                    seed=seed,
                    arm_id=TREATMENT_ID,
                    condition="demand_augmented_treatment",
                    evaluation_condition="clean",
                    snr_db="none",
                )
            )

            for row in clean_record_scores_ctrl:
                all_score_rows.append({
                    "seed": seed,
                    "arm_id": CONTROL_ID,
                    "condition": "unaugmented_control",
                    "evaluation_condition": "clean",
                    "snr_db": "none",
                    "split_role": row["split_role"],
                    "record_id": row["record_id"],
                    "section": row["section"],
                    "domain": row["domain"],
                    "condition_label": row["condition_label"],
                    "label": row["label"],
                    "parent_file_sha256": row["parent_file_sha256"],
                    "score": row["score"],
                })

            for row in clean_record_scores_aug:
                all_score_rows.append({
                    "seed": seed,
                    "arm_id": TREATMENT_ID,
                    "condition": "demand_augmented_treatment",
                    "evaluation_condition": "clean",
                    "snr_db": "none",
                    "split_role": row["split_role"],
                    "record_id": row["record_id"],
                    "section": row["section"],
                    "domain": row["domain"],
                    "condition_label": row["condition_label"],
                    "label": row["label"],
                    "parent_file_sha256": row["parent_file_sha256"],
                    "score": row["score"],
                })

            clean_metrics_ctrl = _evaluate_condition_scores(clean_record_scores_ctrl, threshold_ctrl, max_fpr=0.1)
            for m in clean_metrics_ctrl:
                all_section_metric_rows.append({
                    "seed": seed,
                    "arm_id": CONTROL_ID,
                    "condition": "unaugmented_control",
                    **m,
                })
                all_snr_metric_rows.append({
                    "seed": seed,
                    "arm_id": CONTROL_ID,
                    "condition": "unaugmented_control",
                    "split_role": m["split_role"],
                    "evaluation_condition": "clean",
                    "snr_db": "none",
                    "section": m["section"],
                    "normal_count": m["normal_count"],
                    "anomaly_count": m["anomaly_count"],
                    "roc_auc": m["roc_auc"],
                    "standardized_pauc_at_0_1": m["standardized_pauc_at_0_1"],
                    "threshold": threshold_ctrl,
                    "false_positive_rate": m["false_positive_rate"],
                    "recall": m["recall"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                })

            clean_metrics_aug = _evaluate_condition_scores(clean_record_scores_aug, threshold_aug, max_fpr=0.1)
            for m in clean_metrics_aug:
                all_section_metric_rows.append({
                    "seed": seed,
                    "arm_id": TREATMENT_ID,
                    "condition": "demand_augmented_treatment",
                    **m,
                })
                all_snr_metric_rows.append({
                    "seed": seed,
                    "arm_id": TREATMENT_ID,
                    "condition": "demand_augmented_treatment",
                    "split_role": m["split_role"],
                    "evaluation_condition": "clean",
                    "snr_db": "none",
                    "section": m["section"],
                    "normal_count": m["normal_count"],
                    "anomaly_count": m["anomaly_count"],
                    "roc_auc": m["roc_auc"],
                    "standardized_pauc_at_0_1": m["standardized_pauc_at_0_1"],
                    "threshold": threshold_aug,
                    "false_positive_rate": m["false_positive_rate"],
                    "recall": m["recall"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                })

            # -----------------------------------------------------------------
            # Evaluation Condition 2: Held-out DEMAND Evaluation Noise Conditions
            # -----------------------------------------------------------------
            scoring_window_positions: dict[tuple[str, int], int] = {}
            for pos, row_idx in enumerate(lineage.scoring_indices):
                row = lineage.rows[int(row_idx)]
                key = (str(row["parent_file_id"]), int(row["window_index"]))
                scoring_window_positions[key] = pos

            for snr_idx, snr_db in enumerate(eval_snrs):
                cond_name = f"demand_snr_{snr_db:+g}db"
                if progress:
                    progress(f"[{seed}] Evaluating held-out DEMAND condition: {cond_name}...")

                noisy_windows = np.empty((240 * 5, context.model_spec.time_frames, context.model_spec.mel_bins), dtype=np.float32)

                for rec in context.scoring_records:
                    base_wave = context.scoring_waveforms[rec.file_id]
                    rng_eval = _keyed_rng(seed, snr_idx + 100, rec.file_id, 0)
                    noise_choice = context.eval_noise_pool[int(rng_eval.integers(0, len(context.eval_noise_pool)))]
                    noise_wave = _load_verified_demand(
                        str(noise_choice.path),
                        noise_choice.file_sha256,
                        noise_choice.sample_rate_hz,
                        noise_choice.frame_count,
                        context.waveform_spec.hash_chunk_bytes,
                    )
                    max_start = noise_wave.size - base_wave.size
                    start = int(rng_eval.integers(0, max_start + 1)) if max_start else 0
                    noise_segment = np.asarray(noise_wave[start : start + base_wave.size], dtype=np.float32)
                    mixed = mix_waveforms_at_snr(base_wave, noise_segment, snr_db, peak_limit=0.99, remove_noise_mean=True)

                    for w_idx in range(5):
                        w_start = w_idx * 32000
                        w_end = w_start + 32000
                        window_matrix = extract_logmel_matrix(mixed.mixture[w_start:w_end], context.feature_spec, kernel)
                        target_pos = scoring_window_positions[(rec.file_id, w_idx)]
                        noisy_windows[target_pos] = window_matrix.astype(np.float32)

                noisy_scoring_embeddings_ctrl = extract_embeddings_from_features(
                    trained_ctrl, noisy_windows, context.standardizer, spec_seed, batch_size=64
                )
                noisy_window_scores_ctrl = score_known_sections(
                    noisy_scoring_embeddings_ctrl, lineage.scoring_labels, references_ctrl, spec_seed.embedding_dimension
                )
                noisy_record_scores_ctrl = aggregate_recording_scores(lineage, noisy_window_scores_ctrl, 5)
                all_window_rows.extend(
                    _condition_window_rows(
                        lineage,
                        noisy_window_scores_ctrl,
                        noisy_record_scores_ctrl,
                        seed=seed,
                        arm_id=CONTROL_ID,
                        condition="unaugmented_control",
                        evaluation_condition=cond_name,
                        snr_db=snr_db,
                    )
                )

                noisy_scoring_embeddings_aug = extract_embeddings_from_features(
                    trained_aug, noisy_windows, context.standardizer, spec_seed, batch_size=64
                )
                noisy_window_scores_aug = score_known_sections(
                    noisy_scoring_embeddings_aug, lineage.scoring_labels, references_aug, spec_seed.embedding_dimension
                )
                noisy_record_scores_aug = aggregate_recording_scores(lineage, noisy_window_scores_aug, 5)
                all_window_rows.extend(
                    _condition_window_rows(
                        lineage,
                        noisy_window_scores_aug,
                        noisy_record_scores_aug,
                        seed=seed,
                        arm_id=TREATMENT_ID,
                        condition="demand_augmented_treatment",
                        evaluation_condition=cond_name,
                        snr_db=snr_db,
                    )
                )

                for row in noisy_record_scores_ctrl:
                    all_score_rows.append({
                        "seed": seed,
                        "arm_id": CONTROL_ID,
                        "condition": "unaugmented_control",
                        "evaluation_condition": cond_name,
                        "snr_db": snr_db,
                        "split_role": row["split_role"],
                        "record_id": row["record_id"],
                        "section": row["section"],
                        "domain": row["domain"],
                        "condition_label": row["condition_label"],
                        "label": row["label"],
                        "parent_file_sha256": row["parent_file_sha256"],
                        "score": row["score"],
                    })

                for row in noisy_record_scores_aug:
                    all_score_rows.append({
                        "seed": seed,
                        "arm_id": TREATMENT_ID,
                        "condition": "demand_augmented_treatment",
                        "evaluation_condition": cond_name,
                        "snr_db": snr_db,
                        "split_role": row["split_role"],
                        "record_id": row["record_id"],
                        "section": row["section"],
                        "domain": row["domain"],
                        "condition_label": row["condition_label"],
                        "label": row["label"],
                        "parent_file_sha256": row["parent_file_sha256"],
                        "score": row["score"],
                    })

                noisy_metrics_ctrl = _evaluate_condition_scores(noisy_record_scores_ctrl, threshold_ctrl, max_fpr=0.1)
                for m in noisy_metrics_ctrl:
                    all_snr_metric_rows.append({
                        "seed": seed,
                        "arm_id": CONTROL_ID,
                        "condition": "unaugmented_control",
                        "split_role": m["split_role"],
                        "evaluation_condition": cond_name,
                        "snr_db": snr_db,
                        "section": m["section"],
                        "normal_count": m["normal_count"],
                        "anomaly_count": m["anomaly_count"],
                        "roc_auc": m["roc_auc"],
                        "standardized_pauc_at_0_1": m["standardized_pauc_at_0_1"],
                        "threshold": threshold_ctrl,
                        "false_positive_rate": m["false_positive_rate"],
                        "recall": m["recall"],
                        "precision": m["precision"],
                        "f1": m["f1"],
                    })

                noisy_metrics_aug = _evaluate_condition_scores(noisy_record_scores_aug, threshold_aug, max_fpr=0.1)
                for m in noisy_metrics_aug:
                    all_snr_metric_rows.append({
                        "seed": seed,
                        "arm_id": TREATMENT_ID,
                        "condition": "demand_augmented_treatment",
                        "split_role": m["split_role"],
                        "evaluation_condition": cond_name,
                        "snr_db": snr_db,
                        "section": m["section"],
                        "normal_count": m["normal_count"],
                        "anomaly_count": m["anomaly_count"],
                        "roc_auc": m["roc_auc"],
                        "standardized_pauc_at_0_1": m["standardized_pauc_at_0_1"],
                        "threshold": threshold_aug,
                        "false_positive_rate": m["false_positive_rate"],
                        "recall": m["recall"],
                        "precision": m["precision"],
                        "f1": m["f1"],
                    })

            sel_ctrl = next(m for m in clean_metrics_ctrl if m["split_role"] == "model_selection_source" and m["section"] == "overall")
            sel_aug = next(m for m in clean_metrics_aug if m["split_role"] == "model_selection_source" and m["section"] == "overall")

            seed_summaries.append({
                "seed": seed,
                "control": {
                    "training_accuracy": trained_ctrl.training_accuracy,
                    "final_loss": float(trained_ctrl.loss_curve[-1]),
                    "threshold": threshold_ctrl,
                    "clean_selection_roc_auc": sel_ctrl["roc_auc"],
                    "clean_selection_pauc": sel_ctrl["standardized_pauc_at_0_1"],
                },
                "treatment": {
                    "training_accuracy": trained_aug.training_accuracy,
                    "final_loss": float(trained_aug.loss_curve[-1]),
                    "threshold": threshold_aug,
                    "clean_selection_roc_auc": sel_aug["roc_auc"],
                    "clean_selection_pauc": sel_aug["standardized_pauc_at_0_1"],
                },
            })

            if progress:
                progress(f"[{seed}] Complete. Clean Selection ROC-AUC: Control={sel_ctrl['roc_auc']:.4f}, Treatment={sel_aug['roc_auc']:.4f}")

        # ---------------------------------------------------------------------
        # Persist Output Artifacts
        # ---------------------------------------------------------------------
        output_dir.mkdir(parents=True, exist_ok=True)
        score_text = _csv_text(all_score_rows, SCORE_COLUMNS)
        section_text = _csv_text(all_section_metric_rows, SECTION_METRIC_COLUMNS)
        snr_text = _csv_text(all_snr_metric_rows, SNR_DEGRADATION_COLUMNS)
        window_text = _csv_text(all_window_rows, WINDOW_SCORE_COLUMNS)
        train_window_text = _csv_text(all_train_window_rows, WINDOW_SCORE_COLUMNS)

        _atomic_write_text(score_csv_path, score_text)
        _atomic_write_text(section_metric_csv_path, section_text)
        _atomic_write_text(snr_metric_csv_path, snr_text)
        _atomic_write_text(window_score_csv_path, window_text)
        _atomic_write_text(train_window_score_csv_path, train_window_text)

        builder = _git_builder_state(context.repository_root)
        report = {
            "schema_version": 1,
            "experiment_id": EXPECTED_EXPERIMENT_ID,
            "status": "executed_source_development_paired_b5_v1",
            "evidence_type": "paired_source_development_real_demand_experiment",
            "research_question": "Does training-only DEMAND augmentation improve the frozen MIMII DUE pump source-to-target detector?",
            "builder": builder,
            "configuration": {
                "paired_seeds": list(seeds),
                "fixed_epochs": fixed_epochs,
                "augmentation_probability": prob,
                "augmentation_snr_db_values": list(train_snrs),
                "derived_noise_snr_db_values": list(eval_snrs),
                "control_id": CONTROL_ID,
                "treatment_id": TREATMENT_ID,
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "torch": torch.__version__,
                "device": "cpu",
                "deterministic_algorithms": True,
            },
            "data_governance": {
                "training_parents_count": 2700,
                "training_windows_count": 13500,
                "scoring_parents_count": 240,
                "scoring_windows_count": 1200,
                "normal_validation_source_accessed": False,
                "reserved_target_adaptation_normal_accessed": False,
                "final_source_test_accessed": False,
                "final_target_test_accessed": False,
                "demand_training_archive_groups": 10,
                "demand_evaluation_archive_groups": 7,
                "demand_split_leakage_detected": False,
            },
            "seed_summaries": seed_summaries,
            "artifacts": {
                "development_scores_csv_path": str(score_csv_path.relative_to(context.repository_root).as_posix()),
                "development_scores_csv_sha256": _sha256_file(score_csv_path),
                "section_metrics_csv_path": str(section_metric_csv_path.relative_to(context.repository_root).as_posix()),
                "section_metrics_csv_sha256": _sha256_file(section_metric_csv_path),
                "snr_degradation_metrics_csv_path": str(snr_metric_csv_path.relative_to(context.repository_root).as_posix()),
                "snr_degradation_metrics_csv_sha256": _sha256_file(snr_metric_csv_path),
                "development_window_scores_csv_path": str(window_score_csv_path.relative_to(context.repository_root).as_posix()),
                "development_window_scores_csv_sha256": _sha256_file(window_score_csv_path),
                "train_normal_window_scores_csv_path": str(train_window_score_csv_path.relative_to(context.repository_root).as_posix()),
                "train_normal_window_scores_csv_sha256": _sha256_file(train_window_score_csv_path),
            },
        }

        report["artifacts"]["report_json_path"] = str(report_json_path.relative_to(context.repository_root).as_posix())
        report_json_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        report_json_path.write_bytes(report_json_bytes)
        report["artifacts"]["report_json_sha256"] = _sha256_file(report_json_path)

        return report
    finally:
        context.close()


__all__ = [
    "DueDemandEpochLogMelProvider",
    "DueDemandTrainingContext",
    "load_due_demand_training_context",
    "run_due_demand_b5_comparison",
    "extract_embeddings_from_features",
]
