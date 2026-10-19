"""Parent-safe lineage and isolation enforcement for environmental noise splits.

Prevents room coloration and adjacent-window acoustic leakage across training-augmentation
and evaluation-stress splits by ensuring that:
1. Long ambient recordings are partitioned strictly at the parent recording / archive level;
2. Sliced noise windows strictly inherit their parent's assigned split role;
3. Zero parent recordings, file hashes, or session archive groups overlap between
   training-augmentation and evaluation splits.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable, Sequence

from argus.audio.mimii_demand_dataset import (
    EVAL_NOISE_ROLE,
    TRAIN_NOISE_ROLE,
    DemandNoiseRecording,
    NoiseRole,
)


class NoiseLineageLeakageError(ValueError):
    """Raised when noise recordings or windows violate parent-safe split boundaries."""


@dataclass(frozen=True)
class ParentNoiseRecording:
    """One immutable parent ambient noise recording before windowing."""

    noise_id: str
    file_sha256: str
    archive_group_id: str
    sample_rate_hz: int
    total_samples: int
    assigned_role: NoiseRole


@dataclass(frozen=True)
class NoiseWindowIdentity:
    """One fixed window sliced from a verified parent noise recording."""

    window_id: str
    parent_file_sha256: str
    archive_group_id: str
    window_index: int
    start_sample: int
    end_sample: int
    inherited_role: NoiseRole


def slice_parent_safe_noise_windows(
    parent: ParentNoiseRecording,
    window_samples: int = 32000,
) -> tuple[NoiseWindowIdentity, ...]:
    """Slice a parent recording into fixed windows, preserving parent role and lineage.

    Incomplete tails smaller than `window_samples` are strictly discarded to avoid
    variable-length artifacts.
    """
    if window_samples <= 0:
        raise ValueError(f"window_samples must be positive, got {window_samples}")
    if parent.total_samples < window_samples:
        return ()

    window_count = parent.total_samples // window_samples
    windows: list[NoiseWindowIdentity] = []

    for idx in range(window_count):
        start = idx * window_samples
        end = start + window_samples

        # Deterministic window hash
        hasher = hashlib.sha256()
        hasher.update(parent.file_sha256.encode("ascii"))
        hasher.update(f":{idx}:{start}:{end}".encode("ascii"))
        window_id = f"nw-{hasher.hexdigest()[:16]}"

        windows.append(
            NoiseWindowIdentity(
                window_id=window_id,
                parent_file_sha256=parent.file_sha256,
                archive_group_id=parent.archive_group_id,
                window_index=idx,
                start_sample=start,
                end_sample=end,
                inherited_role=parent.assigned_role,
            )
        )

    return tuple(windows)


def verify_noise_split_isolation(
    train_windows: Sequence[NoiseWindowIdentity],
    eval_windows: Sequence[NoiseWindowIdentity],
) -> None:
    """Verify that training and evaluation noise windows share zero parents or archive groups."""
    train_parents = {w.parent_file_sha256 for w in train_windows}
    eval_parents = {w.parent_file_sha256 for w in eval_windows}

    parent_overlap = train_parents.intersection(eval_parents)
    if parent_overlap:
        raise NoiseLineageLeakageError(
            f"Parent-safe noise leakage detected! {len(parent_overlap)} parent file(s) "
            f"have windows in both training and evaluation splits: {sorted(parent_overlap)}"
        )

    train_archives = {w.archive_group_id for w in train_windows}
    eval_archives = {w.archive_group_id for w in eval_windows}

    archive_overlap = train_archives.intersection(eval_archives)
    if archive_overlap:
        raise NoiseLineageLeakageError(
            f"Archive group noise leakage detected! {len(archive_overlap)} archive group(s) "
            f"span both training and evaluation splits: {sorted(archive_overlap)}"
        )

    # Check that roles are strictly maintained
    for w in train_windows:
        if w.inherited_role != TRAIN_NOISE_ROLE:
            raise NoiseLineageLeakageError(
                f"Window {w.window_id} in train split has mismatched role {w.inherited_role!r}"
            )
    for w in eval_windows:
        if w.inherited_role != EVAL_NOISE_ROLE:
            raise NoiseLineageLeakageError(
                f"Window {w.window_id} in eval split has mismatched role {w.inherited_role!r}"
            )


def verify_demand_noise_pool_lineage(
    train_pool: Sequence[DemandNoiseRecording],
    eval_pool: Sequence[DemandNoiseRecording],
) -> None:
    """Verify that DEMAND training and evaluation noise pools are strictly disjoint."""
    train_files = {r.file_sha256 for r in train_pool}
    eval_files = {r.file_sha256 for r in eval_pool}

    file_overlap = train_files.intersection(eval_files)
    if file_overlap:
        raise NoiseLineageLeakageError(
            f"DEMAND noise file leakage detected! {len(file_overlap)} file(s) appear "
            f"in both train and eval pools: {sorted(file_overlap)}"
        )

    train_archives = {r.archive_sha256 for r in train_pool}
    eval_archives = {r.archive_sha256 for r in eval_pool}

    archive_overlap = train_archives.intersection(eval_archives)
    if archive_overlap:
        raise NoiseLineageLeakageError(
            f"DEMAND archive leakage detected! {len(archive_overlap)} archive(s) appear "
            f"in both train and eval pools: {sorted(archive_overlap)}"
        )
