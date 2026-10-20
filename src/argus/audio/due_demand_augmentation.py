"""Source-only MIMII DUE waveform views with optional DEMAND augmentation.

This module deliberately stops at waveform generation. It does not select
SNRs, fit a model, access final-test roles, or turn Day 30 synthetic fixtures
into research settings.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import tomllib
from typing import Literal, Mapping, Sequence
import wave

import numpy as np
import torch
from torch.utils.data import Dataset

from argus.audio.mimii_demand_dataset import (
    TRAIN_NOISE_ROLE,
    DemandNoiseRecording,
    load_demand_noise_pool,
)
from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.audio.waveform import (
    DecodedWaveform,
    WaveformSpec,
    decode_verified_waveform,
)
from argus.data.leakage import RecordingIdentity
from argus.data.manifest import sha256_file


DueTrainingMode = Literal["unaugmented_train", "demand_augmented_train"]
TRAINING_ROLE = "model_train_source_normal"
_DATASET_NAME = "MIMII DUE pump"
_SHA256_HEX = frozenset("0123456789abcdef")
_HASH_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class DueTrainingRecording:
    """One DUE identity joined to its accepted decoded-audio audit row."""

    recording: RecordingIdentity
    audit_row: Mapping[str, str]


@dataclass(frozen=True)
class DueDemandArchiveRoleSpec:
    """Hash-pinned, archive-level division of the audited DEMAND inventory."""

    config_path: Path
    config_sha256: str
    audit_manifest_path: Path
    audit_manifest_sha256: str
    seed: str
    training_archive_sha256s: tuple[str, ...]
    evaluation_archive_sha256s: tuple[str, ...]


def _repo_file(repository_root: Path, relative_value: object, field: str) -> Path:
    candidate = Path(str(relative_value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative and traversal-free")
    root = repository_root.resolve()
    unresolved = root / candidate
    if unresolved.is_symlink():
        raise ValueError(f"{field} cannot be a symlink")
    resolved = unresolved.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{field} must remain inside the repository") from error
    if not resolved.is_file():
        raise ValueError(f"{field} must be a regular file")
    return resolved


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_sha256(value: object) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in _SHA256_HEX for character in text)


def load_due_demand_archive_role_spec(
    config_path: Path, repository_root: Path
) -> DueDemandArchiveRoleSpec:
    """Validate the deterministic archive split without opening any audio."""

    root = repository_root.resolve()
    try:
        config_relative = config_path.resolve(strict=True).relative_to(root).as_posix()
    except (OSError, ValueError) as error:
        raise ValueError("DUE/DEMAND role config must exist inside repository root") from error
    config = _repo_file(root, config_relative, "role configuration")
    payload = tomllib.loads(config.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("config_id") != "due-demand-archive-roles-v1":
        raise ValueError("Unsupported or unreviewed DUE/DEMAND archive-role configuration")

    source = payload.get("source")
    assignment = payload.get("assignment")
    groups = payload.get("archive_groups")
    if not isinstance(source, dict) or not isinstance(assignment, dict) or not isinstance(groups, dict):
        raise ValueError("Archive-role config is missing required sections")
    manifest = _repo_file(root, source.get("audit_manifest_csv"), "DEMAND audit manifest")
    expected_manifest_hash = str(source.get("audit_manifest_sha256", "")).lower()
    observed_manifest_hash = sha256_file(manifest, _HASH_CHUNK_BYTES)
    if not _is_sha256(expected_manifest_hash) or observed_manifest_hash != expected_manifest_hash:
        raise ValueError("DEMAND audit manifest does not match the pinned archive-role receipt")

    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "archive_sha256" not in reader.fieldnames:
            raise ValueError("DEMAND audit manifest lacks archive_sha256")
        inventory = {str(row["archive_sha256"]).lower() for row in reader}
    if not inventory or any(not _is_sha256(value) for value in inventory):
        raise ValueError("DEMAND audit manifest has an empty or invalid archive identity")

    training = tuple(str(value).lower() for value in groups.get("training", ()))
    evaluation = tuple(str(value).lower() for value in groups.get("evaluation", ()))
    expected_total = int(source.get("expected_archive_group_count", -1))
    training_count = int(assignment.get("training_group_count", -1))
    evaluation_count = int(assignment.get("evaluation_group_count", -1))
    seed = str(assignment.get("seed", ""))
    algorithm = "sha256(seed + NUL + archive_sha256), ascending digest"
    if assignment.get("algorithm") != algorithm:
        raise ValueError("Archive assignment algorithm is not the reviewed deterministic rule")
    if not seed.strip():
        raise ValueError("Archive-role assignment requires a non-empty frozen seed")
    if len(inventory) != expected_total or training_count + evaluation_count != expected_total:
        raise ValueError("DEMAND archive-group counts differ from the reviewed inventory")
    if (
        len(training) != training_count
        or len(evaluation) != evaluation_count
        or len(set(training)) != len(training)
        or len(set(evaluation)) != len(evaluation)
        or set(training) & set(evaluation)
        or set(training) | set(evaluation) != inventory
    ):
        raise ValueError("Training/evaluation archive roles do not partition the exact inventory")
    if any(not _is_sha256(value) for value in (*training, *evaluation)):
        raise ValueError("Archive-role selectors must be SHA-256 values")
    if assignment.get("evaluation_access") != "final_noise_evaluation_only_after_frozen_batch":
        raise ValueError("Held-out DEMAND archive groups must remain final-evaluation only")

    ranked = tuple(
        sorted(
            inventory,
            key=lambda archive: (_sha256_text(f"{seed}\0{archive}"), archive),
        )
    )
    if training != ranked[:training_count] or evaluation != ranked[training_count:]:
        raise ValueError("Archive roles do not match the pinned seed-derived assignment")

    return DueDemandArchiveRoleSpec(
        config_path=config,
        config_sha256=sha256_file(config, _HASH_CHUNK_BYTES),
        audit_manifest_path=manifest,
        audit_manifest_sha256=observed_manifest_hash,
        seed=seed,
        training_archive_sha256s=training,
        evaluation_archive_sha256s=evaluation,
    )


def _revalidate_archive_role_receipts(
    roles: DueDemandArchiveRoleSpec,
    repository_root: Path,
) -> None:
    root = repository_root.resolve()
    for path, expected_hash, field in (
        (roles.config_path, roles.config_sha256, "archive-role configuration"),
        (roles.audit_manifest_path, roles.audit_manifest_sha256, "DEMAND audit manifest"),
    ):
        if path.is_symlink():
            raise ValueError(f"{field} cannot be a symlink")
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError(f"{field} must remain inside the repository") from error
        if not resolved.is_file() or sha256_file(resolved, _HASH_CHUNK_BYTES) != expected_hash:
            raise ValueError(f"{field} changed after archive-role validation")


def load_due_demand_training_noise_pool(
    roles: DueDemandArchiveRoleSpec,
    repository_root: Path,
    *,
    authorization_reference: str,
) -> tuple[DemandNoiseRecording, ...]:
    """Load only the training DEMAND groups; never touch held-out groups here."""

    if not authorization_reference.strip():
        raise ValueError("A recorded project-owner authorization reference is required")
    root = repository_root.resolve()
    _revalidate_archive_role_receipts(roles, root)
    training = load_demand_noise_pool(
        root,
        roles.audit_manifest_path,
        archive_sha256s=roles.training_archive_sha256s,
        pool_role=TRAIN_NOISE_ROLE,
        authorization_reference=authorization_reference,
    )
    if {row.archive_sha256 for row in training} != set(roles.training_archive_sha256s):
        raise ValueError("Loaded DEMAND training pool differs from its archive-role config")
    return training


def _keyed_rng(seed: int, epoch: int, file_id: str, view_index: int) -> np.random.Generator:
    material = f"{seed}\0{epoch}\0{file_id}\0{view_index}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))


def _array_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(values, dtype="<f4")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def apply_safe_gain_variation(
    waveform: np.ndarray,
    gain_db: float,
    *,
    peak_limit: float = 0.99,
) -> tuple[np.ndarray, float, bool]:
    """Apply deterministic dB gain scaling with peak-ceiling anti-clipping protection.

    Implements PSD §19 Noise Ladder Step 4 (random SNR + random gain variation with
    clipping prevention). Returns `(scaled_waveform_f32, achieved_gain_db, clipping_prevented)`.
    """
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Gain input waveform must be a non-empty finite 1D array")
    if not math.isfinite(float(gain_db)):
        raise ValueError("gain_db must be finite")
    if not (0.0 < float(peak_limit) <= 1.0):
        raise ValueError("peak_limit must be in (0, 1]")

    input_peak = float(np.max(np.abs(arr)))
    if input_peak == 0.0:
        raise ValueError("Cannot apply gain variation to a silent all-zero waveform")

    requested_linear = 10.0 ** (float(gain_db) / 20.0)
    candidate_peak = input_peak * requested_linear
    clipping_prevented = False
    if candidate_peak > float(peak_limit):
        effective_linear = float(peak_limit) / input_peak
        clipping_prevented = True
    else:
        effective_linear = requested_linear

    scaled = (arr * effective_linear).astype(np.float32)
    # Guard against float32 rounding pushing slightly above peak_limit
    for _ in range(2):
        f32_peak = float(np.max(np.abs(scaled)))
        if f32_peak <= float(peak_limit):
            break
        effective_linear *= (float(peak_limit) / f32_peak) * (1.0 - 1.0e-7)
        scaled = np.asarray(arr * effective_linear, dtype=np.float32)
        clipping_prevented = True

    achieved_gain_db = 20.0 * math.log10(float(np.max(np.abs(scaled))) / input_peak)
    return scaled, float(achieved_gain_db), clipping_prevented


@lru_cache(maxsize=512)
def _load_verified_demand(
    path_text: str,
    expected_sha256: str,
    expected_sample_rate_hz: int,
    expected_frame_count: int,
    hash_chunk_bytes: int,
) -> np.ndarray:
    path = Path(path_text)
    if path.is_symlink() or not path.is_file():
        raise ValueError("DEMAND audio must remain a regular, non-symlink file")
    if sha256_file(path, hash_chunk_bytes) != expected_sha256:
        raise ValueError("DEMAND audio SHA-256 changed after audit")
    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            sample_width = stream.getsampwidth()
            sample_rate = stream.getframerate()
            frame_count = stream.getnframes()
            compression = stream.getcomptype()
            if (channels, sample_width, sample_rate, frame_count, compression) != (
                1,
                2,
                expected_sample_rate_hz,
                expected_frame_count,
                "NONE",
            ):
                raise ValueError("DEMAND WAV header changed after its accepted audit")
            payload = stream.readframes(frame_count)
            if len(payload) != frame_count * channels * sample_width:
                raise ValueError("DEMAND PCM payload length differs from its header")
    except wave.Error as error:
        raise ValueError("DEMAND audio is no longer a readable WAV") from error
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("DEMAND waveform is empty or non-finite")
    if not np.any(samples):
        raise ValueError("Silent DEMAND audio cannot be used for mixing")
    samples.setflags(write=False)
    return samples


class DueDemandTrainingDataset(Dataset[dict[str, object]]):
    """Return verified full-recording DUE views for a source-only B5 input.

    The dataset accepts only normal `model_train_source_normal` recordings.
    `unaugmented_train` is the control. `demand_augmented_train` applies a
    reproducible probability/SNR draw to the same parents after split
    assignment. Downstream code may then create the existing fixed windows
    and log-mel features. Validation and final roles are rejected here.
    """

    def __init__(
        self,
        records: Sequence[DueTrainingRecording],
        *,
        waveform_spec: WaveformSpec,
        mode: DueTrainingMode,
        seed: int,
        noise_records: Sequence[DemandNoiseRecording] = (),
        snr_db_values: Sequence[float] = (),
        augmentation_probability: float | None = None,
        view_index: int = 0,
        peak_limit: float = 0.99,
        maximum_snr_error_db: float = 1.0e-4,
        gain_db_range: tuple[float, float] | None = None,
        base_waveforms: Mapping[str, np.ndarray] | Sequence[np.ndarray] | None = None,
        base_waveform_hashes: Mapping[str, str] | Sequence[str] | None = None,
    ) -> None:
        if not records:
            raise ValueError("DUE training records cannot be empty")
        if mode not in {"unaugmented_train", "demand_augmented_train"}:
            raise ValueError(f"Unsupported DUE dataset mode: {mode!r}")
        if view_index < 0:
            raise ValueError("view_index must be non-negative")
        if not (0.0 < float(peak_limit) <= 1.0):
            raise ValueError("peak_limit must be in (0, 1]")
        if not math.isfinite(float(maximum_snr_error_db)) or maximum_snr_error_db < 0:
            raise ValueError("maximum_snr_error_db must be finite and non-negative")

        ids: set[str] = set()
        hashes: set[str] = set()
        for item in records:
            row = item.recording
            if row.file_id in ids or row.file_sha256 in hashes:
                raise ValueError("DUE training inputs contain duplicate IDs or bytes")
            if row.split_role != TRAINING_ROLE:
                raise ValueError("DUE noise training accepts model-train source-normal only")
            if row.domain != "source" or row.condition_label != "normal":
                raise ValueError("DUE model fitting must use source-domain normal audio")
            if row.provided_partition != "train" or row.task_role != "train":
                raise ValueError("DUE model fitting accepts only supplied source training rows")
            if row.access_class != "fit":
                raise ValueError("DUE recording access class does not authorize fitting")
            if row.exact_duplicate_group_id != "none":
                raise ValueError("Exact-duplicate DUE recordings cannot enter model fitting")
            if item.audit_row.get("file_id") != row.file_id:
                raise ValueError("DUE audio audit row and split recording ID differ")
            if item.audit_row.get("relative_path") != row.relative_path:
                raise ValueError("DUE audio audit row and split recording path differ")
            if item.audit_row.get("integrity_status") != "verified" or item.audit_row.get(
                "decode_status"
            ) != "ok":
                raise ValueError("DUE recording lacks an accepted decoded-audio audit")
            ids.add(row.file_id)
            hashes.add(row.file_sha256)

        self.records = tuple(records)
        self.waveform_spec = waveform_spec
        self.mode = mode
        self.seed = int(seed)
        self.noise_records = tuple(noise_records)
        self.snr_db_values = tuple(float(value) for value in snr_db_values)
        self.augmentation_probability = augmentation_probability
        self.view_index = int(view_index)
        self.peak_limit = float(peak_limit)
        self.maximum_snr_error_db = float(maximum_snr_error_db)
        self.gain_db_range = (
            (float(gain_db_range[0]), float(gain_db_range[1]))
            if gain_db_range is not None
            else None
        )
        self.base_waveforms = base_waveforms
        self.base_waveform_hashes = base_waveform_hashes
        self.epoch = 0

        if mode == "unaugmented_train":
            if (
                self.noise_records
                or self.snr_db_values
                or augmentation_probability is not None
                or self.gain_db_range is not None
            ):
                raise ValueError("Unaugmented DUE control cannot receive noise settings")
        else:
            if self.gain_db_range is not None:
                min_gain_db, max_gain_db = self.gain_db_range
                if (
                    not math.isfinite(min_gain_db)
                    or not math.isfinite(max_gain_db)
                    or min_gain_db > max_gain_db
                ):
                    raise ValueError(
                        "gain_db_range must be a finite (min_db, max_db) pair with min_db <= max_db"
                    )
            if not self.noise_records:
                raise ValueError("DEMAND training requires an explicit audited noise pool")
            if any(item.pool_role != TRAIN_NOISE_ROLE for item in self.noise_records):
                raise ValueError("DUE training received a non-training DEMAND pool")
            if len({item.authorization_reference for item in self.noise_records}) != 1 or not all(
                item.authorization_reference.strip() for item in self.noise_records
            ):
                raise ValueError("DEMAND training pool needs one recorded authorization")
            if not self.snr_db_values or any(not math.isfinite(value) for value in self.snr_db_values):
                raise ValueError("DEMAND training requires explicit finite SNR values")
            if len(set(self.snr_db_values)) != len(self.snr_db_values):
                raise ValueError("DEMAND training SNR values must be unique")
            if augmentation_probability is None or not math.isfinite(
                float(augmentation_probability)
            ):
                raise ValueError("DEMAND training requires an explicit probability")
            if not 0.0 <= float(augmentation_probability) <= 1.0:
                raise ValueError("augmentation_probability must be between 0 and 1")
            if any(
                item.sample_rate_hz != waveform_spec.target_sample_rate_hz
                for item in self.noise_records
            ):
                raise ValueError("DEMAND and DUE sample rates differ; resampling is not implicit")
            repository_root = waveform_spec.repository_root.resolve()
            for item in self.noise_records:
                if item.path.is_symlink():
                    raise ValueError("DEMAND audio cannot be a symlink")
                resolved = item.path.resolve(strict=True)
                try:
                    relative = resolved.relative_to(repository_root).as_posix()
                except ValueError as error:
                    raise ValueError("DEMAND audio must remain inside the repository") from error
                if not resolved.is_file() or relative != item.relative_path:
                    raise ValueError("DEMAND audio path differs from its governed manifest path")

    def set_epoch(self, epoch: int) -> None:
        if self.mode != "demand_augmented_train":
            raise ValueError("Only the augmented DUE treatment has an epoch-keyed transform")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _decode(self, item: DueTrainingRecording) -> DecodedWaveform:
        return decode_verified_waveform(
            self.waveform_spec, item.recording, item.audit_row
        )

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.records[index]
        recording = item.recording
        if self.base_waveforms is not None:
            if isinstance(self.base_waveforms, Mapping):
                base = np.asarray(self.base_waveforms[recording.file_id], dtype=np.float32).copy()
            else:
                base = np.asarray(self.base_waveforms[index], dtype=np.float32).copy()
            sample_rate_hz = self.waveform_spec.target_sample_rate_hz
            if self.base_waveform_hashes is not None:
                if isinstance(self.base_waveform_hashes, Mapping):
                    base_hash = str(self.base_waveform_hashes[recording.file_id])
                else:
                    base_hash = str(self.base_waveform_hashes[index])
            else:
                base_hash = _array_sha256(base)
        else:
            decoded = self._decode(item)
            base = np.asarray(decoded.samples, dtype=np.float32).copy()
            sample_rate_hz = decoded.sample_rate_hz
            base_hash = _array_sha256(base)

        rng = _keyed_rng(self.seed, self.epoch, recording.file_id, self.view_index)
        waveform = base.copy()
        provenance: dict[str, object] = {
            "dataset": _DATASET_NAME,
            "dataset_seed": self.seed,
            "epoch": self.epoch,
            "view_index": self.view_index,
            "parent_file_id": recording.file_id,
            "parent_file_sha256": recording.file_sha256,
            "parent_recording_lineage": recording.parent_recording_lineage,
            "inherited_split_role": recording.split_role,
            "domain": recording.domain,
            "section": recording.section,
            "condition_label": recording.condition_label,
            "sample_rate_hz": sample_rate_hz,
            "base_waveform_sha256": base_hash,
            "augmentation_applied": False,
            "augmentation_probability": (
                float(self.augmentation_probability)
                if self.mode == "demand_augmented_train"
                else "not_applicable"
            ),
            "noise_source_id": "not_applied",
            "noise_source_sha256": "not_applied",
            "noise_archive_sha256": "not_applied",
            "noise_source_role": "not_applied",
            "noise_authorization_reference": "not_applied",
            "noise_segment_start_sample": "not_applied",
            "noise_segment_end_sample": "not_applied",
            "requested_snr_db": "not_applied",
            "achieved_snr_db": "not_applied",
            "augmentation_draw": "not_applied",
        }

        if self.mode == "demand_augmented_train":
            assert self.augmentation_probability is not None
            draw = float(rng.random())
            provenance["augmentation_draw"] = draw
            if draw < float(self.augmentation_probability):
                noise_record = self.noise_records[int(rng.integers(0, len(self.noise_records)))]
                noise = _load_verified_demand(
                    str(noise_record.path),
                    noise_record.file_sha256,
                    noise_record.sample_rate_hz,
                    noise_record.frame_count,
                    self.waveform_spec.hash_chunk_bytes,
                )
                if noise.size < base.size:
                    raise ValueError(
                        f"DEMAND file is shorter than DUE recording: {noise_record.noise_id}"
                    )
                max_start = noise.size - base.size
                start = int(rng.integers(0, max_start + 1)) if max_start else 0
                segment = np.asarray(noise[start : start + base.size], dtype=np.float32)
                snr_db = self.snr_db_values[int(rng.integers(0, len(self.snr_db_values)))]
                mixed = mix_waveforms_at_snr(
                    base,
                    segment,
                    snr_db,
                    peak_limit=self.peak_limit,
                    remove_noise_mean=True,
                )
                if mixed.absolute_snr_error_db > self.maximum_snr_error_db:
                    raise ValueError("Achieved DUE/DEMAND mix SNR exceeds configured tolerance")
                waveform = mixed.mixture.copy()
                if self.gain_db_range is not None:
                    min_gain_db, max_gain_db = self.gain_db_range
                    requested_gain_db = (
                        min_gain_db
                        if min_gain_db == max_gain_db
                        else float(rng.uniform(min_gain_db, max_gain_db))
                    )
                    waveform, achieved_gain_db, gain_clipping_prevented = (
                        apply_safe_gain_variation(
                            waveform,
                            requested_gain_db,
                            peak_limit=self.peak_limit,
                        )
                    )
                    provenance.update(
                        {
                            "requested_gain_db": float(requested_gain_db),
                            "achieved_gain_db": float(achieved_gain_db),
                            "gain_clipping_prevented": bool(gain_clipping_prevented),
                        }
                    )
                provenance.update(
                    {
                        "augmentation_applied": True,
                        "noise_source_id": noise_record.noise_id,
                        "noise_source_sha256": noise_record.file_sha256,
                        "noise_archive_sha256": noise_record.archive_sha256,
                        "noise_source_role": noise_record.pool_role,
                        "noise_authorization_reference": noise_record.authorization_reference,
                        "noise_near_full_scale_candidate": noise_record.near_full_scale_candidate,
                        "noise_segment_start_sample": start,
                        "noise_segment_end_sample": start + base.size,
                        "requested_snr_db": float(snr_db),
                        "achieved_snr_db": mixed.achieved_snr_db,
                        "snr_error_db": mixed.absolute_snr_error_db,
                        "derived_waveform_sha256": _array_sha256(waveform),
                    }
                )
        if "derived_waveform_sha256" not in provenance:
            provenance["derived_waveform_sha256"] = _array_sha256(waveform)

        return {
            "waveform": torch.from_numpy(waveform),
            "base_waveform": torch.from_numpy(base),
            "file_id": recording.file_id,
            "section": recording.section,
            "provenance": provenance,
        }


__all__ = [
    "DueDemandArchiveRoleSpec",
    "DueDemandTrainingDataset",
    "DueTrainingRecording",
    "DueTrainingMode",
    "apply_safe_gain_variation",
    "load_due_demand_archive_role_spec",
    "load_due_demand_training_noise_pool",
]
