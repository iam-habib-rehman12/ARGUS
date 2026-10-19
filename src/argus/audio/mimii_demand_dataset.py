"""Machine-scoped PyTorch datasets with deterministic DEMAND SNR mixing.

The dataset returns the original MIMII waveform as ``base_waveform`` and a
separate ``waveform`` view. The DCASE 2020 MIMII recordings already contain
environmental noise, so ``base_waveform`` intentionally does not mean
noise-free audio.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.data.mimii_dcase2020 import (
    MimiiRecording,
    read_verified_mono_pcm16,
    sha256_file,
)


TRAIN_NOISE_ROLE = "augmentation_noise_train_only"
EVAL_NOISE_ROLE = "augmentation_noise_eval_only"
NoiseRole = Literal["augmentation_noise_train_only", "augmentation_noise_eval_only"]
DatasetMode = Literal[
    "unaugmented_train",
    "demand_augmented_train",
    "unaugmented_eval",
    "demand_noisy_eval",
]


@dataclass(frozen=True)
class DemandNoiseRecording:
    noise_id: str
    path: Path
    relative_path: str
    file_sha256: str
    archive_sha256: str
    sample_rate_hz: int
    frame_count: int
    pool_role: NoiseRole
    authorization_reference: str
    historical_candidate_status: str
    near_full_scale_candidate: bool


def _safe_repo_file(repository_root: Path, relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("manifest paths must be repository-relative and traversal-free")
    root = repository_root.resolve()
    unresolved = root / candidate
    if unresolved.is_symlink():
        raise ValueError("manifest file cannot be a symlink")
    path = unresolved.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("manifest path resolves outside repository root") from error
    if path.is_symlink() or not path.is_file():
        raise ValueError("noise source must be a regular, non-symlink file")
    return path


def load_demand_noise_pool(
    repository_root: Path,
    manifest_csv: Path,
    *,
    archive_sha256s: Iterable[str],
    pool_role: NoiseRole,
    authorization_reference: str,
    reject_unusable_candidates: bool = False,
) -> tuple[DemandNoiseRecording, ...]:
    """Load only explicitly assigned DEMAND archive groups from the audit CSV.

    ``authorization_reference`` records the project owner's use decision; this
    function does not interpret or independently verify legal terms. The old
    audit rows remain unchanged and retain their historical candidate status.
    Archive groups, rather than sibling channel files, are the selection unit.
    """

    if pool_role not in {TRAIN_NOISE_ROLE, EVAL_NOISE_ROLE}:
        raise ValueError("pool_role must be an explicit train-only or eval-only role")
    if not authorization_reference.strip():
        raise ValueError("A recorded user authorization reference is required")
    requested_archives = tuple(str(value).lower() for value in archive_sha256s)
    if not requested_archives or len(set(requested_archives)) != len(requested_archives):
        raise ValueError("Explicit unique DEMAND archive SHA-256 groups are required")
    if any(not re_full_sha256(value) for value in requested_archives):
        raise ValueError("DEMAND archive selectors must be SHA-256 values")

    root = repository_root.resolve()
    if manifest_csv.is_symlink():
        raise ValueError("noise manifest cannot be a symlink")
    manifest_path = manifest_csv.resolve(strict=True)
    try:
        manifest_path.relative_to(root)
    except ValueError as error:
        raise ValueError("noise manifest must be inside the repository") from error
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "file_id", "relative_path", "observed_file_sha256", "archive_sha256",
            "integrity_status", "decode_status", "observed_size_bytes",
            "sample_rate_hz", "channel_count", "sample_width_bytes", "frame_count",
            "silent_candidate", "digital_endpoint_hit", "near_full_scale_candidate",
            "is_exact_duplicate", "candidate_status",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("DEMAND audit manifest is missing required identity fields")
        all_rows = list(reader)

    selected = [row for row in all_rows if row["archive_sha256"].lower() in requested_archives]
    observed_archives = {row["archive_sha256"].lower() for row in selected}
    if observed_archives != set(requested_archives):
        missing = sorted(set(requested_archives) - observed_archives)
        raise ValueError(f"DEMAND manifest has no rows for requested archives: {missing}")

    result: list[DemandNoiseRecording] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for row in selected:
        if row["integrity_status"] != "verified" or row["decode_status"] != "ok":
            raise ValueError(f"DEMAND row failed its historical audit: {row['file_id']}")
        if row["silent_candidate"].lower() != "false":
            if reject_unusable_candidates:
                continue
            raise ValueError(f"Silent/unknown DEMAND candidate cannot be used: {row['file_id']}")
        if row["digital_endpoint_hit"].lower() != "false":
            if reject_unusable_candidates:
                continue
            raise ValueError(f"Digital-endpoint DEMAND candidate needs separate review: {row['file_id']}")
        if row["is_exact_duplicate"].lower() != "false":
            if reject_unusable_candidates:
                continue
            raise ValueError(f"Duplicate DEMAND candidate cannot be used: {row['file_id']}")
        if int(row["channel_count"]) != 1 or int(row["sample_width_bytes"]) != 2:
            raise ValueError(f"DEMAND row is not mono PCM16: {row['file_id']}")
        sample_rate = int(row["sample_rate_hz"])
        frame_count = int(row["frame_count"])
        if sample_rate <= 0 or frame_count <= 0:
            raise ValueError(f"Invalid DEMAND audio dimensions: {row['file_id']}")
        path = _safe_repo_file(root, row["relative_path"])
        if path.stat().st_size != int(row["observed_size_bytes"]):
            raise ValueError(f"DEMAND file size changed after audit: {row['file_id']}")
        file_hash = sha256_file(path)
        if file_hash != row["observed_file_sha256"].lower():
            raise ValueError(f"DEMAND file SHA-256 changed after audit: {row['file_id']}")
        if file_hash in seen_hashes:
            raise ValueError("Duplicate audio bytes appear in selected DEMAND pool")
        if row["file_id"] in seen_ids:
            raise ValueError("Duplicate DEMAND file ID in audit manifest")
        seen_hashes.add(file_hash)
        seen_ids.add(row["file_id"])
        result.append(
            DemandNoiseRecording(
                noise_id=row["file_id"],
                path=path,
                relative_path=row["relative_path"],
                file_sha256=file_hash,
                archive_sha256=row["archive_sha256"].lower(),
                sample_rate_hz=sample_rate,
                frame_count=frame_count,
                pool_role=pool_role,
                authorization_reference=authorization_reference,
                historical_candidate_status=row["candidate_status"],
                near_full_scale_candidate=row["near_full_scale_candidate"].lower() == "true",
            )
        )
    return tuple(result)


def re_full_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def require_disjoint_demand_pools(
    training_pool: Sequence[DemandNoiseRecording],
    evaluation_pool: Sequence[DemandNoiseRecording],
) -> None:
    """Reject file- or archive-level overlap between train and evaluation noise."""

    if not training_pool or not evaluation_pool:
        raise ValueError("Both DEMAND pools must be non-empty before comparison")
    train_ids = {row.noise_id for row in training_pool}
    eval_ids = {row.noise_id for row in evaluation_pool}
    train_hashes = {row.file_sha256 for row in training_pool}
    eval_hashes = {row.file_sha256 for row in evaluation_pool}
    train_archives = {row.archive_sha256 for row in training_pool}
    eval_archives = {row.archive_sha256 for row in evaluation_pool}
    if train_ids & eval_ids or train_hashes & eval_hashes or train_archives & eval_archives:
        raise ValueError("DEMAND training and evaluation pools must be archive-disjoint")
    if any(row.pool_role != TRAIN_NOISE_ROLE for row in training_pool):
        raise ValueError("Training DEMAND pool contains a non-training role")
    if any(row.pool_role != EVAL_NOISE_ROLE for row in evaluation_pool):
        raise ValueError("Evaluation DEMAND pool contains a non-evaluation role")


@lru_cache(maxsize=12)
def _cached_audio(path: str, expected_sha256: str, sample_rate_hz: int) -> np.ndarray:
    return read_verified_mono_pcm16(
        Path(path),
        expected_sha256=expected_sha256,
        expected_sample_rate_hz=sample_rate_hz,
    )


def _keyed_rng(seed: int, epoch: int, file_id: str, view_index: int) -> np.random.Generator:
    material = f"{seed}\0{epoch}\0{file_id}\0{view_index}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))


class MachineScopedMimiiDemandDataset(Dataset[dict[str, object]]):
    """PyTorch Dataset that creates unaugmented or SNR-mixed views for one ID.

    ``mode='demand_augmented_train'`` accepts normal train files only and
    applies a seeded probability/SNR draw. ``mode='demand_noisy_eval'`` keeps
    the original waveform separate and always returns a derived noisy view at
    exactly one declared SNR. Evaluation pools must be archive-disjoint from
    training pools when both are used. No train/test split is created here.
    """

    def __init__(
        self,
        records: Sequence[MimiiRecording],
        *,
        machine_id: str,
        mode: DatasetMode,
        seed: int,
        sample_rate_hz: int,
        noise_records: Sequence[DemandNoiseRecording] = (),
        snr_db_values: Sequence[float] = (),
        augmentation_probability: float | None = None,
        view_index: int = 0,
        peak_limit: float = 0.99,
    ) -> None:
        normalized_id = machine_id.strip().lower().removeprefix("id_")
        if not re_full_machine_id(normalized_id):
            raise ValueError(f"Invalid machine ID: {machine_id!r}")
        if not records or any(row.machine_id != normalized_id for row in records):
            raise ValueError("A MachineScopedMimiiDemandDataset may contain one ID only")
        if mode not in {
            "unaugmented_train", "demand_augmented_train",
            "unaugmented_eval", "demand_noisy_eval",
        }:
            raise ValueError(f"Unsupported dataset mode: {mode!r}")
        expected_partition = "train" if mode.endswith("train") else "test"
        if any(row.partition != expected_partition for row in records):
            raise ValueError(f"{mode} accepts only the official {expected_partition} partition")
        if expected_partition == "train" and any(row.condition != "normal" for row in records):
            raise ValueError("Anomaly recordings are prohibited in training datasets")
        if sample_rate_hz <= 0 or not math.isfinite(float(peak_limit)) or not 0.0 < peak_limit <= 1.0:
            raise ValueError("Invalid sample rate or shared-gain peak limit")
        if view_index < 0:
            raise ValueError("view_index must be non-negative")

        self.records = tuple(records)
        self.machine_id = normalized_id
        self.mode = mode
        self.seed = int(seed)
        self.sample_rate_hz = int(sample_rate_hz)
        self.noise_records = tuple(noise_records)
        self.snr_db_values = tuple(float(value) for value in snr_db_values)
        self.augmentation_probability = augmentation_probability
        self.view_index = int(view_index)
        self.peak_limit = float(peak_limit)
        self.epoch = 0

        if mode == "demand_augmented_train":
            self._validate_noise_parameters(TRAIN_NOISE_ROLE)
            if augmentation_probability is None or not math.isfinite(float(augmentation_probability)):
                raise ValueError("Training augmentation requires an explicit probability")
            if not 0.0 <= float(augmentation_probability) <= 1.0:
                raise ValueError("augmentation_probability must be between 0 and 1")
        elif mode == "demand_noisy_eval":
            self._validate_noise_parameters(EVAL_NOISE_ROLE)
            if len(self.snr_db_values) != 1:
                raise ValueError("Noisy evaluation requires exactly one explicit SNR per dataset")
            if augmentation_probability is not None:
                raise ValueError("Evaluation derivation is always applied; probability is not used")
        else:
            if noise_records or snr_db_values or augmentation_probability is not None:
                raise ValueError("Unaugmented datasets cannot receive noise settings")

    def _validate_noise_parameters(self, expected_role: NoiseRole) -> None:
        if not self.noise_records:
            raise ValueError("Noise mixing requires a non-empty explicit DEMAND pool")
        if any(row.pool_role != expected_role for row in self.noise_records):
            raise ValueError(f"Noise pool role must be {expected_role}")
        references = {row.authorization_reference for row in self.noise_records}
        if len(references) != 1 or not next(iter(references)).strip():
            raise ValueError("Noise pool requires one recorded user authorization reference")
        if not self.snr_db_values or not all(math.isfinite(value) for value in self.snr_db_values):
            raise ValueError("Noise mixing requires explicit finite SNR value(s)")
        if len(set(self.snr_db_values)) != len(self.snr_db_values):
            raise ValueError("SNR values must be unique")
        if any(row.sample_rate_hz != self.sample_rate_hz for row in self.noise_records):
            raise ValueError("DEMAND and MIMII sample rates differ; resampling is not implicit")

    def set_epoch(self, epoch: int) -> None:
        if self.mode != "demand_augmented_train":
            raise ValueError("Only training augmentation has an epoch-keyed transform")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _noise_view(
        self, base: np.ndarray, record: MimiiRecording, rng: np.random.Generator, snr_db: float
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected_index = int(rng.integers(0, len(self.noise_records)))
        noise_record = self.noise_records[selected_index]
        noise = _cached_audio(
            str(noise_record.path), noise_record.file_sha256, noise_record.sample_rate_hz
        )
        if noise.size < base.size:
            raise ValueError(
                f"DEMAND clip is shorter than MIMII recording: {noise_record.noise_id}"
            )
        max_start = noise.size - base.size
        start = int(rng.integers(0, max_start + 1)) if max_start else 0
        segment = np.asarray(noise[start : start + base.size], dtype=np.float32)
        result = mix_waveforms_at_snr(
            base,
            segment,
            snr_db,
            peak_limit=self.peak_limit,
            remove_noise_mean=True,
        )
        metadata: dict[str, object] = {
            "augmentation_applied": True,
            "requested_snr_db": float(snr_db),
            "achieved_snr_db": result.achieved_snr_db,
            "snr_error_db": result.absolute_snr_error_db,
            "noise_source_id": noise_record.noise_id,
            "noise_source_sha256": noise_record.file_sha256,
            "noise_archive_sha256": noise_record.archive_sha256,
            "noise_source_role": noise_record.pool_role,
            "noise_authorization_reference": noise_record.authorization_reference,
            "noise_near_full_scale_candidate": noise_record.near_full_scale_candidate,
            "noise_segment_start_sample": start,
            "noise_segment_end_sample": start + base.size,
            "base_waveform_sha256": _array_sha256(base),
            "derived_waveform_sha256": _array_sha256(result.mixture),
            "parent_file_id": record.file_id,
            "parent_file_sha256": record.file_sha256,
        }
        return result.mixture, metadata

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        base = _cached_audio(str(record.path), record.file_sha256, self.sample_rate_hz)
        rng = _keyed_rng(self.seed, self.epoch, record.file_id, self.view_index)
        waveform = base
        metadata: dict[str, object] = {
            "augmentation_applied": False,
            "requested_snr_db": "not_applied",
            "achieved_snr_db": "not_applied",
            "snr_error_db": "not_applied",
            "noise_source_id": "not_applied",
            "noise_source_sha256": "not_applied",
            "noise_archive_sha256": "not_applied",
            "noise_source_role": "not_applied",
            "noise_authorization_reference": "not_applied",
            "noise_near_full_scale_candidate": "not_applied",
            "noise_segment_start_sample": "not_applied",
            "noise_segment_end_sample": "not_applied",
            "base_waveform_sha256": _array_sha256(base),
            "derived_waveform_sha256": _array_sha256(base),
            "parent_file_id": record.file_id,
            "parent_file_sha256": record.file_sha256,
            "dataset_seed": self.seed,
            "epoch": self.epoch,
            "view_index": self.view_index,
        }

        if self.mode == "demand_augmented_train":
            probability_draw = float(rng.random())
            metadata["augmentation_probability"] = float(self.augmentation_probability)
            metadata["augmentation_probability_draw"] = probability_draw
            if probability_draw < float(self.augmentation_probability):
                snr_db = self.snr_db_values[int(rng.integers(0, len(self.snr_db_values)))]
                waveform, mixed_metadata = self._noise_view(base, record, rng, snr_db)
                metadata.update(mixed_metadata)
        elif self.mode == "demand_noisy_eval":
            waveform, mixed_metadata = self._noise_view(
                base, record, rng, self.snr_db_values[0]
            )
            metadata.update(mixed_metadata)
            metadata["evaluation_condition"] = f"demand_snr_{self.snr_db_values[0]:g}db"

        return {
            "waveform": torch.from_numpy(np.asarray(waveform, dtype=np.float32).copy()),
            "base_waveform": torch.from_numpy(np.asarray(base, dtype=np.float32).copy()),
            "label": torch.tensor(0 if record.condition == "normal" else 1, dtype=torch.long),
            "machine_id": f"id_{record.machine_id}",
            "machine_type": record.machine_type,
            "partition": record.partition,
            "condition": record.condition,
            "recording_index": record.recording_index,
            "file_id": record.file_id,
            "relative_path": record.relative_path,
            "sample_rate_hz": record.sample_rate_hz,
            "provenance": metadata,
        }


def _array_sha256(samples: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(samples, dtype="<f4"))
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(b"\n<f4\n")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def collate_mimii_variable_length(
    batch: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Keep variable-length waveform tensors as lists; stack only scalar labels.

    This deliberately avoids implicit padding. A model/preprocessing layer must
    choose and record any windowing or padding policy.
    """

    if not batch:
        raise ValueError("Cannot collate an empty MIMII batch")
    keys = batch[0].keys()
    if any(item.keys() != keys for item in batch):
        raise ValueError("MIMII batch items have inconsistent fields")
    return {
        "waveform": [item["waveform"] for item in batch],
        "base_waveform": [item["base_waveform"] for item in batch],
        "label": torch.stack([item["label"] for item in batch]),
        **{
            key: [item[key] for item in batch]
            for key in keys
            if key not in {"waveform", "base_waveform", "label"}
        },
    }


def re_full_machine_id(value: str) -> bool:
    return len(value) == 2 and value.isdigit()


__all__ = [
    "DemandNoiseRecording",
    "EVAL_NOISE_ROLE",
    "MachineScopedMimiiDemandDataset",
    "TRAIN_NOISE_ROLE",
    "collate_mimii_variable_length",
    "load_demand_noise_pool",
    "require_disjoint_demand_pools",
]
