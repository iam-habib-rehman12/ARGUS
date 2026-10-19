"""Strict metadata and WAV readers for the DCASE 2020 MIMII pump layout.

This is deliberately separate from the repository's existing MIMII DUE
manifest. DCASE 2020 filenames encode condition, machine ID and index; MIMII
DUE filenames do not use that contract.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import wave
from typing import Iterable, Mapping

import numpy as np


DEFAULT_PUMP_MACHINE_IDS = ("00", "02", "04", "06")
_FILENAME = re.compile(
    r"^(?P<condition>normal|anomaly)_id_(?P<machine_id>\d{2})_(?P<index>\d+)\.wav$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedMimiiFilename:
    condition: str
    machine_id: str
    recording_index: int


@dataclass(frozen=True)
class MimiiRecording:
    file_id: str
    path: Path
    relative_path: str
    partition: str
    condition: str
    machine_type: str
    machine_id: str
    recording_index: int
    file_sha256: str
    file_size_bytes: int
    sample_rate_hz: int
    channel_count: int
    sample_width_bytes: int
    frame_count: int


def parse_mimii_filename(filename: str | Path) -> ParsedMimiiFilename:
    """Parse exactly ``normal_id_00_00000000.wav``-style basenames."""

    basename = Path(filename).name
    match = _FILENAME.fullmatch(basename)
    if match is None:
        raise ValueError(f"Not a supported DCASE 2020 MIMII filename: {basename!r}")
    return ParsedMimiiFilename(
        condition=match.group("condition").lower(),
        machine_id=match.group("machine_id"),
        recording_index=int(match.group("index")),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_machine_ids(machine_ids: Iterable[str]) -> tuple[str, ...]:
    values: list[str] = []
    for value in machine_ids:
        text = str(value).strip().lower()
        if text.startswith("id_"):
            text = text[3:]
        if not re.fullmatch(r"\d{2}", text):
            raise ValueError(f"Invalid machine ID: {value!r}")
        values.append(text)
    result = tuple(values)
    if not result or len(set(result)) != len(result):
        raise ValueError("machine_ids must be non-empty and unique")
    return result


def _wav_header(path: Path) -> tuple[int, int, int, int]:
    try:
        with wave.open(str(path), "rb") as stream:
            if stream.getcomptype() != "NONE":
                raise ValueError(f"Compressed WAV is unsupported: {path.name}")
            return (
                stream.getframerate(),
                stream.getnchannels(),
                stream.getsampwidth(),
                stream.getnframes(),
            )
    except wave.Error as error:
        raise ValueError(f"Unreadable WAV header: {path}") from error


def scan_dcase2020_pump(
    pump_root: Path,
    *,
    machine_ids: Iterable[str] = DEFAULT_PUMP_MACHINE_IDS,
    expected_sample_rate_hz: int = 16_000,
    expected_channels: int = 1,
    expected_sample_width_bytes: int = 2,
) -> tuple[MimiiRecording, ...]:
    """Index the official ``pump/train`` and ``pump/test`` tree without splitting.

    The supplied train/test directories are preserved: training must contain
    normal-only files, while test may contain normal and anomaly files. One
    model/data-loader instance can then be built for each individual machine
    ID. No random or window-level split is created here.
    """

    if pump_root.is_symlink():
        raise ValueError("pump_root cannot be a symlink")
    root = pump_root.resolve()
    if root.name.casefold() != "pump" or not root.is_dir():
        raise ValueError("pump_root must be a real directory named 'pump'")
    requested_ids = _normalise_machine_ids(machine_ids)
    if expected_sample_rate_hz <= 0 or expected_channels <= 0 or expected_sample_width_bytes <= 0:
        raise ValueError("Expected WAV format values must be positive")

    for partition in ("train", "test"):
        directory = root / partition
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(
                f"Missing DCASE 2020 '{partition}' folder under {root}; "
                "MIMII DUE section-based data is not accepted by this scanner"
            )

    records: list[MimiiRecording] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    seen_partition_keys: set[tuple[str, str, str, int]] = set()
    observed_by_partition: dict[str, set[str]] = {"train": set(), "test": set()}

    for partition in ("train", "test"):
        files = sorted((root / partition).glob("*.wav"), key=lambda path: path.name.casefold())
        if not files:
            raise ValueError(f"No WAV files found in {root / partition}")
        for path in files:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Non-regular WAV candidate: {path}")
            parsed = parse_mimii_filename(path.name)
            if parsed.machine_id not in requested_ids:
                raise ValueError(
                    f"Unexpected machine id id_{parsed.machine_id} in {path.name}; "
                    f"configured IDs are {requested_ids}"
                )
            if partition == "train" and parsed.condition != "normal":
                raise ValueError(f"Anomalous file is prohibited in train: {path.name}")
            sample_rate, channels, sample_width, frames = _wav_header(path)
            if sample_rate != expected_sample_rate_hz:
                raise ValueError(
                    f"Unexpected sample rate in {path.name}: {sample_rate} Hz "
                    f"(expected {expected_sample_rate_hz})"
                )
            if channels != expected_channels or sample_width != expected_sample_width_bytes:
                raise ValueError(
                    f"Unexpected WAV format in {path.name}: {channels} channel(s), "
                    f"{sample_width * 8}-bit (expected {expected_channels} channel(s), "
                    f"{expected_sample_width_bytes * 8}-bit)"
                )
            relative_path = path.relative_to(root).as_posix()
            key = (partition, parsed.condition, parsed.machine_id, parsed.recording_index)
            if key in seen_partition_keys:
                raise ValueError(f"Duplicate parsed recording identity: {key}")
            seen_partition_keys.add(key)
            file_hash = sha256_file(path)
            if file_hash in seen_hashes:
                raise ValueError(
                    f"Exact WAV duplicate across dataset inventory: {path.name} "
                    f"and {seen_hashes[file_hash]}"
                )
            seen_hashes[file_hash] = relative_path
            file_id = (
                f"pump:{partition}:{parsed.condition}:id_{parsed.machine_id}:"
                f"{parsed.recording_index:08d}"
            )
            if file_id in seen_ids:
                raise ValueError(f"Duplicate file ID: {file_id}")
            seen_ids.add(file_id)
            observed_by_partition[partition].add(parsed.machine_id)
            records.append(
                MimiiRecording(
                    file_id=file_id,
                    path=path,
                    relative_path=relative_path,
                    partition=partition,
                    condition=parsed.condition,
                    machine_type="pump",
                    machine_id=parsed.machine_id,
                    recording_index=parsed.recording_index,
                    file_sha256=file_hash,
                    file_size_bytes=path.stat().st_size,
                    sample_rate_hz=sample_rate,
                    channel_count=channels,
                    sample_width_bytes=sample_width,
                    frame_count=frames,
                )
            )

    for partition in ("train", "test"):
        missing = set(requested_ids) - observed_by_partition[partition]
        if missing:
            raise ValueError(
                f"{partition} is missing configured machine IDs: "
                f"{sorted(missing)}"
            )
    for machine_id in requested_ids:
        test_conditions = {
            row.condition
            for row in records
            if row.partition == "test" and row.machine_id == machine_id
        }
        if test_conditions != {"normal", "anomaly"}:
            raise ValueError(
                f"test partition for id_{machine_id} must contain normal and anomaly files"
            )
    return tuple(records)


def records_for_machine(
    records: Iterable[MimiiRecording], machine_id: str
) -> tuple[MimiiRecording, ...]:
    """Return one machine's records and fail if any other ID entered the group."""

    normalized = _normalise_machine_ids((machine_id,))[0]
    selected = tuple(row for row in records if row.machine_id == normalized)
    if not selected:
        raise ValueError(f"No recordings found for machine id_{normalized}")
    if any(row.machine_id != normalized for row in selected):
        raise AssertionError("Machine grouping invariant failed")
    return selected


def read_verified_mono_pcm16(
    path: Path,
    *,
    expected_sha256: str,
    expected_sample_rate_hz: int,
) -> np.ndarray:
    """Load one hash-verified, mono, uncompressed PCM16 WAV as float32 [-1, 1)."""

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"WAV must be a regular non-symlink file: {path}")
    actual_hash = sha256_file(path)
    if actual_hash != expected_sha256:
        raise ValueError(f"WAV SHA-256 changed after indexing: {path.name}")
    try:
        with wave.open(str(path), "rb") as stream:
            if stream.getcomptype() != "NONE":
                raise ValueError("Compressed WAV is unsupported")
            if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                raise ValueError("WAV reader requires mono PCM16 audio")
            if stream.getframerate() != expected_sample_rate_hz:
                raise ValueError("WAV sample rate differs from the declared pipeline rate")
            frame_count = stream.getnframes()
            payload = stream.readframes(frame_count)
            if len(payload) != frame_count * 2:
                raise ValueError("WAV data length differs from its declared frame count")
    except wave.Error as error:
        raise ValueError(f"WAV decoder error: {path}") from error
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("WAV waveform must be non-empty and finite")
    return samples


def write_mimii_machine_manifest(
    records: Iterable[MimiiRecording],
    *,
    pump_root: Path,
    output_csv: Path,
) -> str:
    """Write a portable, hash-bearing inventory without overwriting an artifact."""

    rows = tuple(records)
    if not rows:
        raise ValueError("Cannot write an empty MIMII inventory")
    root = pump_root.resolve(strict=True)
    destination = output_csv.resolve(strict=False)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {destination}")
    columns = (
        "file_id", "relative_path", "partition", "condition", "machine_type",
        "machine_id", "recording_index", "file_sha256", "file_size_bytes",
        "sample_rate_hz", "channel_count", "sample_width_bytes", "frame_count",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Refusing to overwrite temporary file: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                path = row.path.resolve(strict=True)
                try:
                    path.relative_to(root)
                except ValueError as error:
                    raise ValueError("MIMII recording path is outside pump_root") from error
                if sha256_file(path) != row.file_sha256:
                    raise ValueError(f"MIMII audio changed after indexing: {row.file_id}")
                writer.writerow({
                    "file_id": row.file_id,
                    "relative_path": row.relative_path,
                    "partition": row.partition,
                    "condition": row.condition,
                    "machine_type": row.machine_type,
                    "machine_id": row.machine_id,
                    "recording_index": row.recording_index,
                    "file_sha256": row.file_sha256,
                    "file_size_bytes": row.file_size_bytes,
                    "sample_rate_hz": row.sample_rate_hz,
                    "channel_count": row.channel_count,
                    "sample_width_bytes": row.sample_width_bytes,
                    "frame_count": row.frame_count,
                })
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return sha256_file(destination)


__all__ = [
    "DEFAULT_PUMP_MACHINE_IDS",
    "MimiiRecording",
    "ParsedMimiiFilename",
    "parse_mimii_filename",
    "read_verified_mono_pcm16",
    "records_for_machine",
    "scan_dcase2020_pump",
    "sha256_file",
    "write_mimii_machine_manifest",
]
