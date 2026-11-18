"""Deterministic verified PCM waveform loading and recording-safe windows."""

from __future__ import annotations

from array import array
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import sys
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4
import wave

from argus.data.audio_audit import AUDIT_COLUMNS
from argus.data.leakage import (
    STRICT_DG,
    LeakageSpec,
    RecordingIdentity,
    load_and_validate_recordings,
    load_leakage_spec,
    membership_sha256,
    recording_index,
    validate_derivative_records,
)
from argus.data.manifest import sha256_file, sha256_text_lf
from argus.data.split import SPLIT_COLUMNS


WINDOW_MANIFEST_COLUMNS = (
    "artifact_id",
    "artifact_kind",
    "preprocessing_id",
    "parent_file_id",
    "parent_file_sha256",
    "parent_recording_lineage",
    "inherited_split_role",
    "inherited_access_class",
    "section",
    "domain",
    "condition_label",
    "window_index",
    "start_sample",
    "end_sample",
    "actual_sample_count",
    "padding_sample_count",
    "sample_rate_hz",
    "window_samples",
    "hop_samples",
    "tail_policy",
)


@dataclass(frozen=True)
class WaveformSpec:
    """Reviewed Day 8 waveform and smoke-manifest configuration."""

    repository_root: Path
    preprocessing_id: str
    builder_id: str
    split_csv_path: Path
    split_metadata_path: Path
    leakage_config_path: Path
    leakage_report_path: Path
    audit_csv_path: Path
    audit_metadata_path: Path
    raw_root_path: Path
    selection_role: str
    records_per_section: int
    expected_sections: tuple[str, ...]
    hash_chunk_bytes: int
    target_sample_rate_hz: int
    expected_channels: int
    expected_sample_width_bytes: int
    near_full_scale_fraction: float
    window_samples: int
    hop_samples: int
    tail_policy: str
    artifact_kind: str
    operation: str
    protocol_family: str
    output_csv_path: Path
    output_metadata_path: Path


@dataclass(frozen=True)
class DecodedWaveform:
    """A verified mono PCM waveform scaled to float32 storage."""

    samples: array
    sample_rate_hz: int
    channel_count: int
    sample_width_bytes: int
    frame_count: int
    peak_absolute_pcm: int
    peak_fraction_full_scale: float
    rms_fraction_full_scale: float
    digital_endpoint_hit: bool
    near_full_scale_candidate: bool
    silent_candidate: bool


@dataclass(frozen=True)
class WindowBounds:
    """Sample-exact bounds for one deterministic window."""

    window_index: int
    start_sample: int
    end_sample: int
    actual_sample_count: int
    padding_sample_count: int


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the repository: {path}") from exc


def _exact_samples(seconds: object, sample_rate: int, field: str) -> int:
    seconds_value = float(seconds)
    samples = seconds_value * sample_rate
    rounded = round(samples)
    if seconds_value <= 0 or not math.isclose(samples, rounded, abs_tol=1e-9):
        raise ValueError(f"{field} must map to a positive integer sample count")
    return int(rounded)


def load_waveform_spec(config_path: Path, repository_root: Path) -> WaveformSpec:
    """Load the Day 8 policy and reject silent preprocessing changes."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported waveform schema: {payload.get('schema_version')!r}"
        )
    if payload.get("preprocessing_id") != "mimii-due-pump-waveform-v1":
        raise ValueError("Unreviewed waveform preprocessing identity")
    if payload.get("builder_id") != "argus-waveform-window-builder-v1":
        raise ValueError("Unreviewed waveform builder identity")

    source = payload["source"]
    selection = payload["selection"]
    integrity = payload["integrity"]
    decode = payload["decode"]
    resampling = payload["resampling"]
    amplitude = payload["amplitude"]
    window = payload["window"]
    output = payload["output"]
    scope = payload["scope"]

    if selection.get("split_role") != "model_train_source_normal":
        raise ValueError("Day 8 smoke data must remain model-train source normal")
    if selection.get("ordering") != "assignment_rank_then_file_id":
        raise ValueError("Day 8 selection ordering cannot change")
    records_per_section = int(selection["records_per_section"])
    if records_per_section != 2:
        raise ValueError("Day 8 smoke selection requires exactly two rows per section")
    sections = tuple(str(value) for value in selection["expected_sections"])
    if sections != ("00", "01", "02"):
        raise ValueError("Day 8 expected sections differ from the frozen split")

    if str(integrity.get("hash_algorithm", "")).lower() != "sha256":
        raise ValueError("Waveform integrity requires SHA-256")
    hash_chunk_bytes = int(integrity["hash_chunk_bytes"])
    if hash_chunk_bytes <= 0:
        raise ValueError("integrity.hash_chunk_bytes must be positive")
    for flag in (
        "verify_file_size",
        "verify_file_sha256",
        "require_audit_status_verified_ok",
    ):
        if integrity.get(flag) is not True:
            raise ValueError(f"Waveform integrity cannot disable {flag}")

    expected_decode = {
        "decoder": "python-wave-pcm16le-v1",
        "expected_container": "WAV_RIFF",
        "expected_pcm_subtype": "PCM_S16LE",
        "expected_sample_width_bytes": 2,
        "channel_policy": "require_mono",
        "expected_channels": 1,
        "scaling": "signed_pcm16_divide_by_32768",
        "output_sample_type": "float32_array",
    }
    for field, expected in expected_decode.items():
        if decode.get(field) != expected:
            raise ValueError(f"Unsafe or unsupported decode policy: {field}")

    target_rate = int(resampling["target_sample_rate_hz"])
    if target_rate != 16_000:
        raise ValueError("Primary waveform target rate must remain 16 kHz")
    if resampling.get("method") != "none_require_exact_rate":
        raise ValueError("Unreviewed resampling method; silent resampling is prohibited")

    for flag in ("require_finite", "require_normalized_range"):
        if amplitude.get(flag) is not True:
            raise ValueError(f"Amplitude validation cannot disable {flag}")
    near_fraction = float(amplitude["near_full_scale_fraction"])
    if not math.isclose(near_fraction, 0.999):
        raise ValueError("Near-full-scale definition differs from the Day 5 audit")
    for policy in (
        "digital_endpoint_policy",
        "near_full_scale_policy",
        "silence_policy",
    ):
        if amplitude.get(policy) != "report":
            raise ValueError(f"Day 8 {policy} must report without silent filtering")

    if window.get("tail_policy") != "drop":
        raise ValueError("Day 8 supports only explicit drop-tail windows")
    if window.get("artifact_kind") != "window":
        raise ValueError("Day 8 derivative kind must remain window")
    if window.get("operation") != "development_cache_write":
        raise ValueError("Window manifest requires the development-cache guard")
    if window.get("protocol_family") != STRICT_DG:
        raise ValueError("Day 8 waveform smoke must remain strict source-only DG")
    window_samples = _exact_samples(
        window["duration_seconds"], target_rate, "window.duration_seconds"
    )
    hop_samples = _exact_samples(
        window["hop_seconds"], target_rate, "window.hop_seconds"
    )
    if window_samples != 32_000 or hop_samples != 32_000:
        raise ValueError("Day 8 v1 uses fixed non-overlapping two-second windows")

    if scope.get("create_window_manifest") is not True:
        raise ValueError("Day 8 must create the reviewed window manifest")
    prohibited = {
        key
        for key, value in scope.items()
        if key != "create_window_manifest" and bool(value)
    }
    if prohibited:
        raise ValueError(f"Day 8 scope violation: {sorted(prohibited)}")

    return WaveformSpec(
        repository_root=repository_root,
        preprocessing_id=str(payload["preprocessing_id"]),
        builder_id=str(payload["builder_id"]),
        split_csv_path=_repository_path(
            repository_root, source["split_csv_path"], "source.split_csv_path"
        ),
        split_metadata_path=_repository_path(
            repository_root,
            source["split_metadata_path"],
            "source.split_metadata_path",
        ),
        leakage_config_path=_repository_path(
            repository_root,
            source["leakage_config_path"],
            "source.leakage_config_path",
        ),
        leakage_report_path=_repository_path(
            repository_root,
            source["leakage_report_path"],
            "source.leakage_report_path",
        ),
        audit_csv_path=_repository_path(
            repository_root,
            source["audio_audit_csv_path"],
            "source.audio_audit_csv_path",
        ),
        audit_metadata_path=_repository_path(
            repository_root,
            source["audio_audit_metadata_path"],
            "source.audio_audit_metadata_path",
        ),
        raw_root_path=_repository_path(
            repository_root, source["raw_root_path"], "source.raw_root_path"
        ),
        selection_role=str(selection["split_role"]),
        records_per_section=records_per_section,
        expected_sections=sections,
        hash_chunk_bytes=hash_chunk_bytes,
        target_sample_rate_hz=target_rate,
        expected_channels=int(decode["expected_channels"]),
        expected_sample_width_bytes=int(decode["expected_sample_width_bytes"]),
        near_full_scale_fraction=near_fraction,
        window_samples=window_samples,
        hop_samples=hop_samples,
        tail_policy=str(window["tail_policy"]),
        artifact_kind=str(window["artifact_kind"]),
        operation=str(window["operation"]),
        protocol_family=str(window["protocol_family"]),
        output_csv_path=_repository_path(
            repository_root,
            output["manifest_csv_path"],
            "output.manifest_csv_path",
        ),
        output_metadata_path=_repository_path(
            repository_root, output["metadata_path"], "output.metadata_path"
        ),
    )


def _load_audit(spec: WaveformSpec) -> tuple[Mapping[str, str], Mapping[str, object]]:
    metadata = json.loads(spec.audit_metadata_path.read_text(encoding="utf-8"))
    if metadata.get("evidence_type") != "decoded_audio_audit_metadata":
        raise ValueError("Waveform source is not decoded-audio audit evidence")
    if metadata.get("overall_status") != "pass":
        raise ValueError("Decoded-audio audit did not pass")
    expected_path = _portable_path(spec.audit_csv_path, spec.repository_root)
    if metadata["audit"]["csv_path"] != expected_path:
        raise ValueError("Configured audio audit path differs from metadata")
    if metadata["audit"]["csv_sha256"] != sha256_text_lf(spec.audit_csv_path):
        raise ValueError("Audio audit CSV differs from its frozen hash")
    with spec.audit_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != AUDIT_COLUMNS:
            raise ValueError("Audio audit columns differ from the frozen schema")
        rows = tuple(reader)
    if len(rows) != int(metadata["audit"]["row_count"]):
        raise ValueError("Audio audit row count differs from metadata")
    indexed = {row["file_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Audio audit contains duplicate file IDs")
    return indexed, metadata


def _load_leakage_sources(
    spec: WaveformSpec,
) -> tuple[
    LeakageSpec,
    tuple[RecordingIdentity, ...],
    Mapping[str, RecordingIdentity],
    Mapping[str, object],
]:
    leakage_spec = load_leakage_spec(spec.leakage_config_path, spec.repository_root)
    if leakage_spec.split_csv_path.resolve() != spec.split_csv_path.resolve():
        raise ValueError("Waveform and leakage configurations use different splits")
    if leakage_spec.split_metadata_path.resolve() != spec.split_metadata_path.resolve():
        raise ValueError("Waveform and leakage configurations use different metadata")
    rows, split_metadata, _ = load_and_validate_recordings(leakage_spec)
    report = json.loads(spec.leakage_report_path.read_text(encoding="utf-8"))
    if report.get("evidence_type") != "leakage_guard_report":
        raise ValueError("Configured leakage report has an invalid evidence type")
    if report.get("overall_status") != "pass_with_known_lineage_limitation":
        raise ValueError("Configured leakage report did not pass its supported scope")
    if report.get("split_id") != leakage_spec.split_id:
        raise ValueError("Leakage report and split IDs differ")
    if report["source"]["split_csv_sha256"] != split_metadata["split"]["csv_sha256"]:
        raise ValueError("Leakage report references a different split hash")
    return leakage_spec, rows, recording_index(rows), split_metadata


def _read_split_assignment_rows(spec: WaveformSpec) -> Mapping[str, Mapping[str, str]]:
    with spec.split_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
            raise ValueError("Split columns differ from the frozen schema")
        rows = tuple(reader)
    indexed = {row["file_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Split contains duplicate file IDs")
    return indexed


def select_smoke_recordings(
    spec: WaveformSpec,
    recordings: Mapping[str, RecordingIdentity],
    assignment_rows: Mapping[str, Mapping[str, str]],
) -> tuple[RecordingIdentity, ...]:
    """Select two deterministic non-final training recordings per section."""

    selected: list[RecordingIdentity] = []
    for section in spec.expected_sections:
        candidates = [
            row
            for row in recordings.values()
            if row.section == section and row.split_role == spec.selection_role
        ]
        candidates.sort(
            key=lambda row: (
                int(assignment_rows[row.file_id]["assignment_rank"]),
                row.file_id,
            )
        )
        if len(candidates) < spec.records_per_section:
            raise ValueError(f"Insufficient smoke candidates for section {section}")
        selected.extend(candidates[: spec.records_per_section])
    if any(row.split_role != "model_train_source_normal" for row in selected):
        raise ValueError("Smoke selection contains a protected recording")
    if len({row.file_id for row in selected}) != len(selected):
        raise ValueError("Smoke selection contains duplicate recording IDs")
    return tuple(selected)


def _safe_raw_path(spec: WaveformSpec, recording: RecordingIdentity) -> Path:
    raw_root = spec.raw_root_path.resolve()
    path = spec.raw_root_path / Path(recording.relative_path)
    try:
        path.resolve(strict=False).relative_to(raw_root)
    except ValueError as exc:
        raise ValueError("Recording path resolves outside the governed raw root") from exc
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Recording is missing or not a regular file: {recording.file_id}")
    return path


def decode_verified_waveform(
    spec: WaveformSpec,
    recording: RecordingIdentity,
    audit_row: Mapping[str, str],
) -> DecodedWaveform:
    """Hash-check, decode, scale, and validate one approved PCM recording."""

    # Check identity before path resolution, byte hashing or WAV decoding.
    from argus.data.leakage import validate_development_identity
    validate_development_identity(recording, operation="development_cache_write")

    if audit_row.get("file_id") != recording.file_id:
        raise ValueError("Audit row and recording IDs differ")
    if audit_row.get("relative_path") != recording.relative_path:
        raise ValueError("Audit row and recording paths differ")
    if audit_row.get("integrity_status") != "verified" or audit_row.get(
        "decode_status"
    ) != "ok":
        raise ValueError("Recording did not pass the frozen decoded-audio audit")
    if audit_row.get("observed_file_sha256") != recording.file_sha256:
        raise ValueError("Audit and split file hashes differ")

    path = _safe_raw_path(spec, recording)
    if path.stat().st_size != int(audit_row["observed_file_size_bytes"]):
        raise ValueError("Raw recording size differs from the audit")
    if sha256_file(path, spec.hash_chunk_bytes) != recording.file_sha256:
        raise ValueError("Raw recording SHA-256 differs from the frozen split")

    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            sample_width = stream.getsampwidth()
            sample_rate = stream.getframerate()
            frame_count = stream.getnframes()
            compression = stream.getcomptype()
            if compression != "NONE":
                raise ValueError(f"Unsupported WAV compression: {compression}")
            if channels != spec.expected_channels:
                raise ValueError(
                    f"Channel policy requires mono; observed {channels} channels"
                )
            if sample_width != spec.expected_sample_width_bytes:
                raise ValueError(
                    f"PCM width policy requires 16-bit; observed {sample_width} bytes"
                )
            if sample_rate != spec.target_sample_rate_hz:
                raise ValueError(
                    "Resampling policy requires exact 16000 Hz input; "
                    f"observed {sample_rate} Hz"
                )
            fragment = stream.readframes(frame_count)
            if stream.readframes(1):
                raise ValueError("WAV contains frames beyond its declared frame count")
    except wave.Error as exc:
        raise ValueError(f"WAV decoder error: {exc}") from exc

    expected_bytes = frame_count * channels * sample_width
    if len(fragment) != expected_bytes:
        raise ValueError("Decoded PCM byte count differs from the WAV header")
    if frame_count != int(audit_row["frame_count"]):
        raise ValueError("Decoded frame count differs from the audit")
    if sample_rate != int(audit_row["sample_rate_hz"]):
        raise ValueError("Decoded sample rate differs from the audit")
    if channels != int(audit_row["channel_count"]):
        raise ValueError("Decoded channel count differs from the audit")

    pcm = array("h")
    pcm.frombytes(fragment)
    if sys.byteorder == "big":
        pcm.byteswap()
    if len(pcm) != frame_count:
        raise ValueError("Decoded mono sample count differs from frame count")
    if not pcm:
        raise ValueError("Waveform cannot be empty")

    peak = max(abs(int(sample)) for sample in pcm)
    sum_squares = sum(int(sample) * int(sample) for sample in pcm)
    rms_pcm = math.sqrt(sum_squares / len(pcm))
    denominator = 32_768.0
    samples = array("f", (sample / denominator for sample in pcm))
    if any(not math.isfinite(sample) for sample in samples):
        raise ValueError("Decoded waveform contains a non-finite sample")
    if min(samples) < -1.0 or max(samples) >= 1.0:
        raise ValueError("Decoded waveform is outside the reviewed normalized range")
    near_threshold = math.ceil(spec.near_full_scale_fraction * 32_767)
    return DecodedWaveform(
        samples=samples,
        sample_rate_hz=sample_rate,
        channel_count=channels,
        sample_width_bytes=sample_width,
        frame_count=frame_count,
        peak_absolute_pcm=peak,
        peak_fraction_full_scale=peak / denominator,
        rms_fraction_full_scale=rms_pcm / denominator,
        digital_endpoint_hit=peak >= 32_767,
        near_full_scale_candidate=peak >= near_threshold,
        silent_candidate=peak == 0,
    )


def calculate_window_bounds(
    total_samples: int,
    window_samples: int,
    hop_samples: int,
    tail_policy: str,
) -> tuple[WindowBounds, ...]:
    """Create deterministic complete-window bounds without crossing recordings."""

    if total_samples <= 0 or window_samples <= 0 or hop_samples <= 0:
        raise ValueError("Sample and window counts must be positive")
    if tail_policy != "drop":
        raise ValueError("Only the reviewed drop-tail policy is supported")
    bounds: list[WindowBounds] = []
    start = 0
    while start + window_samples <= total_samples:
        end = start + window_samples
        bounds.append(
            WindowBounds(
                window_index=len(bounds),
                start_sample=start,
                end_sample=end,
                actual_sample_count=window_samples,
                padding_sample_count=0,
            )
        )
        start += hop_samples
    if not bounds:
        raise ValueError("Recording is shorter than one configured window")
    return tuple(bounds)


def _window_artifact_id(
    preprocessing_id: str,
    file_id: str,
    window_index: int,
    start_sample: int,
    end_sample: int,
) -> str:
    payload = (
        f"{preprocessing_id}\0{file_id}\0{window_index}\0"
        f"{start_sample}\0{end_sample}"
    ).encode("utf-8")
    return f"argus-window-{hashlib.sha256(payload).hexdigest()}"


def create_window_manifest_rows(
    spec: WaveformSpec,
    recording: RecordingIdentity,
    waveform: DecodedWaveform,
) -> tuple[dict[str, object], ...]:
    """Create window identities that inherit their complete parent role."""

    bounds = calculate_window_bounds(
        len(waveform.samples),
        spec.window_samples,
        spec.hop_samples,
        spec.tail_policy,
    )
    return tuple(
        {
            "artifact_id": _window_artifact_id(
                spec.preprocessing_id,
                recording.file_id,
                bound.window_index,
                bound.start_sample,
                bound.end_sample,
            ),
            "artifact_kind": spec.artifact_kind,
            "preprocessing_id": spec.preprocessing_id,
            "parent_file_id": recording.file_id,
            "parent_file_sha256": recording.file_sha256,
            "parent_recording_lineage": recording.parent_recording_lineage,
            "inherited_split_role": recording.split_role,
            "inherited_access_class": recording.access_class,
            "section": recording.section,
            "domain": recording.domain,
            "condition_label": recording.condition_label,
            "window_index": bound.window_index,
            "start_sample": bound.start_sample,
            "end_sample": bound.end_sample,
            "actual_sample_count": bound.actual_sample_count,
            "padding_sample_count": bound.padding_sample_count,
            "sample_rate_hz": waveform.sample_rate_hz,
            "window_samples": spec.window_samples,
            "hop_samples": spec.hop_samples,
            "tail_policy": spec.tail_policy,
        }
        for bound in bounds
    )


def extract_window_samples(
    waveform: DecodedWaveform, bounds: WindowBounds
) -> array:
    """Materialize one already validated non-padded window."""

    if bounds.padding_sample_count != 0:
        raise ValueError("Day 8 does not support padded window materialization")
    if not 0 <= bounds.start_sample < bounds.end_sample <= len(waveform.samples):
        raise ValueError("Window bounds are outside the parent waveform")
    samples = waveform.samples[bounds.start_sample : bounds.end_sample]
    if len(samples) != bounds.actual_sample_count:
        raise ValueError("Window materialization length differs from metadata")
    return samples


def serialize_window_manifest(rows: Iterable[Mapping[str, object]]) -> str:
    """Serialize portable deterministic window identities."""

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=WINDOW_MANIFEST_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rounded_summary(values: Iterable[float]) -> Mapping[str, float]:
    materialized = tuple(values)
    if not materialized:
        raise ValueError("Cannot summarize an empty measurement set")
    return {
        "minimum": round(min(materialized), 9),
        "maximum": round(max(materialized), 9),
        "mean": round(sum(materialized) / len(materialized), 9),
    }


def build_waveform_smoke(
    spec: WaveformSpec, config_path: Path
) -> tuple[str, Mapping[str, object]]:
    """Decode only approved training rows and build guarded smoke evidence."""

    leakage_spec, _, recordings, split_metadata = _load_leakage_sources(spec)
    audit_by_id, audit_metadata = _load_audit(spec)
    assignments = _read_split_assignment_rows(spec)
    selected = select_smoke_recordings(spec, recordings, assignments)
    if not spec.raw_root_path.is_dir():
        raise ValueError("Governed raw dataset root is unavailable")

    window_rows: list[dict[str, object]] = []
    recording_evidence: list[dict[str, object]] = []
    for recording in selected:
        if recording.file_id not in audit_by_id:
            raise ValueError(f"Selected recording is missing from audit: {recording.file_id}")
        waveform = decode_verified_waveform(
            spec, recording, audit_by_id[recording.file_id]
        )
        rows = create_window_manifest_rows(spec, recording, waveform)
        window_rows.extend(rows)
        recording_evidence.append(
            {
                "file_id": recording.file_id,
                "section": recording.section,
                "frame_count": waveform.frame_count,
                "sample_rate_hz": waveform.sample_rate_hz,
                "window_count": len(rows),
                "peak_fraction_full_scale": round(
                    waveform.peak_fraction_full_scale, 9
                ),
                "rms_fraction_full_scale": round(
                    waveform.rms_fraction_full_scale, 9
                ),
                "digital_endpoint_hit": waveform.digital_endpoint_hit,
                "near_full_scale_candidate": waveform.near_full_scale_candidate,
                "silent_candidate": waveform.silent_candidate,
            }
        )

    guard_result = validate_derivative_records(
        leakage_spec,
        recordings,
        window_rows,
        operation=spec.operation,
        protocol_family=spec.protocol_family,
    )
    csv_text = serialize_window_manifest(window_rows)
    csv_sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    selected_ids = [recording.file_id for recording in selected]
    section_counts = dict(sorted(Counter(row.section for row in selected).items()))
    peaks = [float(row["peak_fraction_full_scale"]) for row in recording_evidence]
    rms_values = [float(row["rms_fraction_full_scale"]) for row in recording_evidence]
    module_path = Path(__file__).resolve()
    metadata = {
        "schema_version": 1,
        "evidence_type": "waveform_preprocessing_smoke_metadata",
        "preprocessing_id": spec.preprocessing_id,
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": _portable_path(config_path, spec.repository_root),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/validate_waveforms.py",
            "python_constraint": ">=3.12,<3.13",
            "third_party_runtime_dependencies": [],
            "deterministic_runtime_timestamp_omitted": True,
        },
        "source": {
            "split_csv_path": _portable_path(spec.split_csv_path, spec.repository_root),
            "split_csv_sha256": split_metadata["split"]["csv_sha256"],
            "split_metadata_path": _portable_path(
                spec.split_metadata_path, spec.repository_root
            ),
            "split_metadata_sha256": sha256_text_lf(spec.split_metadata_path),
            "leakage_config_path": _portable_path(
                spec.leakage_config_path, spec.repository_root
            ),
            "leakage_config_sha256": sha256_text_lf(spec.leakage_config_path),
            "leakage_report_path": _portable_path(
                spec.leakage_report_path, spec.repository_root
            ),
            "leakage_report_sha256": sha256_text_lf(spec.leakage_report_path),
            "audio_audit_csv_path": _portable_path(
                spec.audit_csv_path, spec.repository_root
            ),
            "audio_audit_csv_sha256": audit_metadata["audit"]["csv_sha256"],
            "audio_audit_metadata_path": _portable_path(
                spec.audit_metadata_path, spec.repository_root
            ),
            "audio_audit_metadata_sha256": sha256_text_lf(
                spec.audit_metadata_path
            ),
            "raw_root_path": _portable_path(spec.raw_root_path, spec.repository_root),
        },
        "selection": {
            "split_role": spec.selection_role,
            "recording_count": len(selected),
            "records_per_section": spec.records_per_section,
            "section_counts": section_counts,
            "selected_file_ids_sha256": membership_sha256(selected_ids),
            "selected_file_ids": sorted(selected_ids),
            "final_test_recording_count": 0,
        },
        "decode_policy": {
            "decoder": "python-wave-pcm16le-v1",
            "channel_policy": "require_mono",
            "expected_channels": spec.expected_channels,
            "sample_width_bytes": spec.expected_sample_width_bytes,
            "scaling": "signed_pcm16_divide_by_32768",
            "sample_type": "float32_array",
            "target_sample_rate_hz": spec.target_sample_rate_hz,
            "resampling_method": "none_require_exact_rate",
            "recordings_resampled": 0,
        },
        "window_policy": {
            "window_samples": spec.window_samples,
            "hop_samples": spec.hop_samples,
            "window_seconds": spec.window_samples / spec.target_sample_rate_hz,
            "hop_seconds": spec.hop_samples / spec.target_sample_rate_hz,
            "tail_policy": spec.tail_policy,
            "overlap_samples": spec.window_samples - spec.hop_samples,
        },
        "observed_summary": {
            "recording_count": len(recording_evidence),
            "window_count": len(window_rows),
            "windows_per_recording_counts": dict(
                sorted(
                    Counter(
                        str(row["window_count"]) for row in recording_evidence
                    ).items()
                )
            ),
            "sample_rate_hz_counts": dict(
                sorted(
                    Counter(
                        str(row["sample_rate_hz"]) for row in recording_evidence
                    ).items()
                )
            ),
            "frame_count_counts": dict(
                sorted(
                    Counter(
                        str(row["frame_count"]) for row in recording_evidence
                    ).items()
                )
            ),
            "peak_fraction_full_scale": _rounded_summary(peaks),
            "rms_fraction_full_scale": _rounded_summary(rms_values),
            "digital_endpoint_hit_count": sum(
                bool(row["digital_endpoint_hit"]) for row in recording_evidence
            ),
            "near_full_scale_candidate_count": sum(
                bool(row["near_full_scale_candidate"])
                for row in recording_evidence
            ),
            "silent_candidate_count": sum(
                bool(row["silent_candidate"]) for row in recording_evidence
            ),
            "recordings": sorted(recording_evidence, key=lambda row: row["file_id"]),
        },
        "leakage_guard": guard_result,
        "window_manifest": {
            "csv_path": _portable_path(spec.output_csv_path, spec.repository_root),
            "csv_sha256": csv_sha256,
            "row_count": len(window_rows),
            "columns": list(WINDOW_MANIFEST_COLUMNS),
            "encoding": "utf-8",
            "line_ending": "LF",
            "ordering": "section, assignment-rank-selected parent, then window index",
        },
        "known_limitations": [
            "smoke evidence covers six deterministic source-normal training recordings",
            "no non-16-kHz research resampler is approved because this dataset is uniformly 16 kHz",
            "two-second windows are a frozen v1 candidate and later duration changes require a new preprocessing ID",
            "no waveform samples or feature caches are committed",
            "parent-recording lineage remains unknown",
        ],
        "scope_guard": {
            "real_training_recordings_decoded": True,
            "real_window_manifest_created": True,
            "real_window_rows_checked_by_day7_guard": len(window_rows),
            "waveform_samples_cached": False,
            "features_extracted": False,
            "normalization_fitted": False,
            "augmentation_performed": False,
            "threshold_fitted": False,
            "model_scores_calculated": False,
            "model_trained": False,
            "final_test_accessed": False,
        },
    }
    return csv_text, metadata


def write_waveform_smoke(
    spec: WaveformSpec, config_path: Path
) -> Mapping[str, object]:
    """Atomically publish the deterministic Day 8 CSV and metadata."""

    csv_text, metadata = build_waveform_smoke(spec, config_path)
    _atomic_write_text(spec.output_csv_path, csv_text)
    _atomic_write_text(
        spec.output_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata
