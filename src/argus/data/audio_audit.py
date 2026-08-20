"""Deterministic, leakage-neutral PCM WAV audit for manifested recordings."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4
import warnings
import wave

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import audioop

from argus.data.manifest import MANIFEST_COLUMNS, sha256_file, sha256_text_lf


UNKNOWN = "unknown"
AUDIT_COLUMNS = (
    "file_id",
    "relative_path",
    "manifest_file_sha256",
    "observed_file_sha256",
    "file_size_bytes",
    "observed_file_size_bytes",
    "integrity_status",
    "decode_status",
    "error_code",
    "error_detail",
    "container",
    "compression_type",
    "compression_name",
    "sample_width_bytes",
    "bit_depth",
    "pcm_subtype",
    "sample_rate_hz",
    "channel_count",
    "frame_count",
    "sample_count",
    "duration_seconds",
    "decoded_audio_bytes",
    "peak_absolute",
    "peak_fraction_full_scale",
    "rms",
    "rms_fraction_full_scale",
    "digital_endpoint_hit",
    "near_full_scale_candidate",
    "silent_candidate",
    "is_exact_duplicate",
    "exact_duplicate_group_id",
    "exact_duplicate_group_size",
    "duplicate_cross_partition",
    "duplicate_cross_domain",
    "duplicate_cross_condition",
    "provided_partition",
    "section",
    "domain",
    "task_role",
    "condition_label",
    "parent_recording_lineage",
)


@dataclass(frozen=True)
class AudioAuditSpec:
    """Validated repository-relative Day 5 settings."""

    audit_id: str
    builder_id: str
    repository_root: Path
    manifest_csv_path: Path
    manifest_metadata_path: Path
    raw_root_path: Path
    output_csv_path: Path
    output_metadata_path: Path
    hash_chunk_bytes: int
    decoder: str
    near_full_scale_fraction: float
    duration_decimal_places: int
    level_decimal_places: int


class AudioDecodeFailure(Exception):
    """A classified per-recording decoder failure."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _repository_path(repository_root: Path, value: str, field: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def load_audio_audit_spec(
    config_path: Path, repository_root: Path
) -> AudioAuditSpec:
    """Load the strict Day 5 audit configuration."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported audio-audit schema: {payload.get('schema_version')!r}"
        )
    source = payload["source"]
    output = payload["output"]
    integrity = payload["integrity"]
    measurement = payload["measurement"]
    scope = payload["scope"]

    if str(integrity["hash_algorithm"]).lower() != "sha256":
        raise ValueError("The Day 5 audit requires SHA-256")
    if int(integrity["hash_chunk_bytes"]) <= 0:
        raise ValueError("integrity.hash_chunk_bytes must be positive")
    if not bool(integrity["require_manifest_size_match"]):
        raise ValueError("Manifest size verification cannot be disabled")
    if not bool(integrity["require_manifest_sha256_match"]):
        raise ValueError("Manifest SHA-256 verification cannot be disabled")
    if str(measurement["decoder"]) != "python-wave-pcm":
        raise ValueError("Only the reviewed python-wave-pcm decoder is allowed")

    near_fraction = float(measurement["near_full_scale_fraction"])
    if not 0.0 < near_fraction <= 1.0:
        raise ValueError("near_full_scale_fraction must be in (0, 1]")
    duration_places = int(measurement["duration_decimal_places"])
    level_places = int(measurement["level_decimal_places"])
    if duration_places < 1 or level_places < 1:
        raise ValueError("Measurement decimal-place settings must be positive")

    forbidden_scope = {
        "assign_experimental_split",
        "perform_preprocessing",
        "normalize_audio",
        "resample_audio",
        "mix_channels",
        "train_model",
    }
    enabled = sorted(name for name in forbidden_scope if bool(scope[name]))
    if enabled:
        raise ValueError(f"Day 5 scope violation in configuration: {enabled}")

    return AudioAuditSpec(
        audit_id=str(payload["audit_id"]),
        builder_id=str(payload["builder_id"]),
        repository_root=repository_root,
        manifest_csv_path=_repository_path(
            repository_root,
            str(source["manifest_csv_path"]),
            "source.manifest_csv_path",
        ),
        manifest_metadata_path=_repository_path(
            repository_root,
            str(source["manifest_metadata_path"]),
            "source.manifest_metadata_path",
        ),
        raw_root_path=_repository_path(
            repository_root,
            str(source["raw_root_path"]),
            "source.raw_root_path",
        ),
        output_csv_path=_repository_path(
            repository_root, str(output["csv_path"]), "output.csv_path"
        ),
        output_metadata_path=_repository_path(
            repository_root,
            str(output["metadata_path"]),
            "output.metadata_path",
        ),
        hash_chunk_bytes=int(integrity["hash_chunk_bytes"]),
        decoder=str(measurement["decoder"]),
        near_full_scale_fraction=near_fraction,
        duration_decimal_places=duration_places,
        level_decimal_places=level_places,
    )


def _validate_sha256(value: str, field: str) -> str:
    normalized = value.lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{field} is not a lowercase SHA-256 value")
    return normalized


def load_source_manifest(
    spec: AudioAuditSpec,
) -> tuple[tuple[dict[str, str], ...], Mapping[str, object]]:
    """Load and fail closed on altered Day 4 evidence."""

    metadata = json.loads(spec.manifest_metadata_path.read_text(encoding="utf-8"))
    if metadata.get("evidence_type") != "recording_manifest_metadata":
        raise ValueError("Source metadata is not recording-manifest evidence")
    manifest_metadata = metadata["manifest"]
    if int(manifest_metadata["row_count"]) <= 0:
        raise ValueError("Source manifest row count must be positive")
    configured_relative = spec.manifest_csv_path.relative_to(
        spec.repository_root
    ).as_posix()
    if (
        Path(str(manifest_metadata["relative_path"])).as_posix()
        != configured_relative
    ):
        raise ValueError("Configured manifest path differs from its metadata")

    expected_hash = _validate_sha256(
        str(manifest_metadata["sha256"]), "manifest.sha256"
    )
    observed_hash = sha256_text_lf(spec.manifest_csv_path)
    if observed_hash != expected_hash:
        raise ValueError(
            "Source manifest SHA-256 differs from the frozen Day 4 metadata"
        )

    with spec.manifest_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError("Source manifest columns differ from Day 4 schema")
        rows = tuple(dict(row) for row in reader)

    if len(rows) != int(manifest_metadata["row_count"]):
        raise ValueError("Source manifest row count differs from its metadata")
    paths = [row["relative_path"] for row in rows]
    file_ids = [row["file_id"] for row in rows]
    if paths != sorted(paths):
        raise ValueError("Source manifest is not in deterministic path order")
    if len(paths) != len(set(paths)):
        raise ValueError("Source manifest contains duplicate paths")
    if len(file_ids) != len(set(file_ids)):
        raise ValueError("Source manifest contains duplicate file IDs")
    for row in rows:
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Source manifest contains an unsafe relative path")
        _validate_sha256(row["file_sha256"], "row.file_sha256")
        if int(row["file_size_bytes"]) < 0:
            raise ValueError("Source manifest contains a negative file size")
    return rows, metadata


def _unknown_measurements() -> dict[str, str]:
    fields = (
        "container",
        "compression_type",
        "compression_name",
        "sample_width_bytes",
        "bit_depth",
        "pcm_subtype",
        "sample_rate_hz",
        "channel_count",
        "frame_count",
        "sample_count",
        "duration_seconds",
        "decoded_audio_bytes",
        "peak_absolute",
        "peak_fraction_full_scale",
        "rms",
        "rms_fraction_full_scale",
        "digital_endpoint_hit",
        "near_full_scale_candidate",
        "silent_candidate",
    )
    return {field: UNKNOWN for field in fields}


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _pcm_subtype(sample_width: int) -> str:
    subtypes = {
        1: "PCM_U8",
        2: "PCM_S16LE",
        3: "PCM_S24LE",
        4: "PCM_S32LE",
    }
    try:
        return subtypes[sample_width]
    except KeyError as error:
        raise AudioDecodeFailure(
            "unsupported_sample_width",
            f"unsupported integer PCM sample width: {sample_width}",
        ) from error


def _sanitize_error_detail(detail: str, path: Path, raw_root: Path) -> str:
    sanitized = detail.replace(str(path), "<raw-file>")
    sanitized = sanitized.replace(path.as_posix(), "<raw-file>")
    sanitized = sanitized.replace(str(raw_root), "<raw-root>")
    sanitized = sanitized.replace(raw_root.as_posix(), "<raw-root>")
    return " ".join(sanitized.split())[:300] or "no decoder detail"


def measure_pcm_wav(
    path: Path, spec: AudioAuditSpec
) -> dict[str, str]:
    """Decode one complete PCM WAV without modifying its samples."""

    try:
        with path.open("rb") as stream:
            prefix = stream.read(12)
        if len(prefix) < 12 or prefix[:4] != b"RIFF" or prefix[8:12] != b"WAVE":
            raise AudioDecodeFailure(
                "not_riff_wave", "file does not begin with a RIFF/WAVE header"
            )

        with wave.open(str(path), "rb") as reader:
            channel_count = reader.getnchannels()
            sample_width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            frame_count = reader.getnframes()
            compression_type = reader.getcomptype()
            compression_name = reader.getcompname()
            if channel_count <= 0 or sample_rate <= 0 or frame_count < 0:
                raise AudioDecodeFailure(
                    "invalid_wave_parameters", "WAV header has invalid dimensions"
                )
            if compression_type != "NONE":
                raise AudioDecodeFailure(
                    "unsupported_compression",
                    f"compression type is {compression_type!r}, not PCM",
                )
            subtype = _pcm_subtype(sample_width)
            fragment = reader.readframes(frame_count)

        sample_count = frame_count * channel_count
        expected_decoded_bytes = sample_count * sample_width
        if len(fragment) != expected_decoded_bytes:
            raise AudioDecodeFailure(
                "decoded_byte_count_mismatch",
                "decoded bytes do not match frame, channel and width dimensions",
            )

        measurement_fragment = fragment
        if sample_width == 1 and fragment:
            measurement_fragment = audioop.bias(fragment, 1, -128)
        peak = (
            int(audioop.max(measurement_fragment, sample_width))
            if measurement_fragment
            else 0
        )
        rms = (
            int(audioop.rms(measurement_fragment, sample_width))
            if measurement_fragment
            else 0
        )
        bit_depth = sample_width * 8
        full_scale_magnitude = 2 ** (bit_depth - 1)
        positive_endpoint = full_scale_magnitude - 1
        near_threshold = math.ceil(
            spec.near_full_scale_fraction * positive_endpoint
        )
        duration = frame_count / sample_rate

        return {
            "container": "WAV_RIFF",
            "compression_type": compression_type,
            "compression_name": compression_name,
            "sample_width_bytes": str(sample_width),
            "bit_depth": str(bit_depth),
            "pcm_subtype": subtype,
            "sample_rate_hz": str(sample_rate),
            "channel_count": str(channel_count),
            "frame_count": str(frame_count),
            "sample_count": str(sample_count),
            "duration_seconds": f"{duration:.{spec.duration_decimal_places}f}",
            "decoded_audio_bytes": str(len(fragment)),
            "peak_absolute": str(peak),
            "peak_fraction_full_scale": (
                f"{peak / full_scale_magnitude:.{spec.level_decimal_places}f}"
            ),
            "rms": str(rms),
            "rms_fraction_full_scale": (
                f"{rms / full_scale_magnitude:.{spec.level_decimal_places}f}"
            ),
            "digital_endpoint_hit": _bool_text(peak >= positive_endpoint),
            "near_full_scale_candidate": _bool_text(peak >= near_threshold),
            "silent_candidate": _bool_text(peak == 0),
        }
    except AudioDecodeFailure:
        raise
    except wave.Error as error:
        raise AudioDecodeFailure("wave_decoder_error", str(error)) from error
    except (EOFError, OSError) as error:
        detail = _sanitize_error_detail(str(error), path, spec.raw_root_path)
        raise AudioDecodeFailure("audio_read_error", detail) from error


def _base_audit_row(manifest_row: Mapping[str, str]) -> dict[str, str]:
    row = {
        "file_id": manifest_row["file_id"],
        "relative_path": manifest_row["relative_path"],
        "manifest_file_sha256": manifest_row["file_sha256"],
        "observed_file_sha256": UNKNOWN,
        "file_size_bytes": manifest_row["file_size_bytes"],
        "observed_file_size_bytes": UNKNOWN,
        "integrity_status": UNKNOWN,
        "decode_status": "not_attempted",
        "error_code": "none",
        "error_detail": "none",
        "is_exact_duplicate": UNKNOWN,
        "exact_duplicate_group_id": UNKNOWN,
        "exact_duplicate_group_size": UNKNOWN,
        "duplicate_cross_partition": UNKNOWN,
        "duplicate_cross_domain": UNKNOWN,
        "duplicate_cross_condition": UNKNOWN,
        "provided_partition": manifest_row["provided_partition"],
        "section": manifest_row["section"],
        "domain": manifest_row["domain"],
        "task_role": manifest_row["task_role"],
        "condition_label": manifest_row["condition_label"],
        "parent_recording_lineage": manifest_row["parent_recording_lineage"],
    }
    row.update(_unknown_measurements())
    return row


def audit_manifest_row(
    manifest_row: Mapping[str, str], spec: AudioAuditSpec
) -> dict[str, str]:
    """Verify and decode one row while preserving explicit failure evidence."""

    result = _base_audit_row(manifest_row)
    raw_root = spec.raw_root_path.resolve()
    path = spec.raw_root_path / Path(manifest_row["relative_path"])
    try:
        resolved = path.resolve(strict=False)
        resolved.relative_to(raw_root)
    except ValueError:
        raise ValueError("Manifest path resolves outside the raw root")

    if not path.exists():
        result.update(
            integrity_status="missing",
            error_code="raw_file_missing",
            error_detail="manifested raw file is missing",
        )
        return result
    if path.is_symlink() or not path.is_file():
        result.update(
            integrity_status="invalid_file_type",
            error_code="raw_file_not_regular",
            error_detail="manifested raw path is not a regular file",
        )
        return result

    observed_size = path.stat().st_size
    observed_hash = sha256_file(path, spec.hash_chunk_bytes)
    result["observed_file_size_bytes"] = str(observed_size)
    result["observed_file_sha256"] = observed_hash
    if observed_size != int(manifest_row["file_size_bytes"]):
        result.update(
            integrity_status="size_mismatch",
            error_code="manifest_size_mismatch",
            error_detail="observed raw-file size differs from the Day 4 manifest",
        )
        return result
    if observed_hash != manifest_row["file_sha256"]:
        result.update(
            integrity_status="sha256_mismatch",
            error_code="manifest_sha256_mismatch",
            error_detail="observed raw-file SHA-256 differs from the Day 4 manifest",
        )
        return result

    result["integrity_status"] = "verified"
    try:
        measurements = measure_pcm_wav(path, spec)
    except AudioDecodeFailure as error:
        result.update(
            decode_status="unreadable",
            error_code=error.code,
            error_detail=_sanitize_error_detail(
                error.detail, path, spec.raw_root_path
            ),
        )
        return result

    result.update(measurements)
    result["decode_status"] = "ok"
    return result


def assign_exact_duplicate_groups(
    rows: Iterable[dict[str, str]],
) -> tuple[dict[str, str], ...]:
    """Assign groups from recomputed bytes without inferring lineage."""

    materialized = tuple(rows)
    indices_by_hash: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(materialized):
        observed_hash = row["observed_file_sha256"]
        if observed_hash != UNKNOWN:
            indices_by_hash[observed_hash].append(index)

    for observed_hash, indices in indices_by_hash.items():
        group_size = len(indices)
        partitions = {materialized[index]["provided_partition"] for index in indices}
        domains = {materialized[index]["domain"] for index in indices}
        conditions = {materialized[index]["condition_label"] for index in indices}
        is_duplicate = group_size >= 2
        for index in indices:
            materialized[index].update(
                is_exact_duplicate=_bool_text(is_duplicate),
                exact_duplicate_group_id=(
                    f"sha256:{observed_hash}" if is_duplicate else "none"
                ),
                exact_duplicate_group_size=str(group_size),
                duplicate_cross_partition=_bool_text(len(partitions) > 1),
                duplicate_cross_domain=_bool_text(len(domains) > 1),
                duplicate_cross_condition=_bool_text(len(conditions) > 1),
            )
    return materialized


def serialize_audit_csv(rows: Iterable[Mapping[str, str]]) -> str:
    """Serialize canonical UTF-8 CSV with deterministic LF line endings."""

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=AUDIT_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _count_values(rows: Iterable[Mapping[str, str]], field: str) -> dict[str, int]:
    counts = Counter(row[field] for row in rows)
    return dict(sorted(counts.items()))


def _duplicate_summary(rows: tuple[Mapping[str, str], ...]) -> dict[str, object]:
    duplicate_rows = [row for row in rows if row["is_exact_duplicate"] == "true"]
    group_ids = {row["exact_duplicate_group_id"] for row in duplicate_rows}
    sizes = Counter(
        row["exact_duplicate_group_size"]
        for row in duplicate_rows
        if row["exact_duplicate_group_size"] != UNKNOWN
    )
    return {
        "observed_content_hash_count": len(
            {
                row["observed_file_sha256"]
                for row in rows
                if row["observed_file_sha256"] != UNKNOWN
            }
        ),
        "exact_duplicate_group_count": len(group_ids),
        "files_in_exact_duplicate_groups": len(duplicate_rows),
        "group_size_distribution_by_file": dict(sorted(sizes.items())),
        "groups_crossing_provided_partition": len(
            {
                row["exact_duplicate_group_id"]
                for row in duplicate_rows
                if row["duplicate_cross_partition"] == "true"
            }
        ),
        "groups_crossing_domain": len(
            {
                row["exact_duplicate_group_id"]
                for row in duplicate_rows
                if row["duplicate_cross_domain"] == "true"
            }
        ),
        "groups_crossing_condition": len(
            {
                row["exact_duplicate_group_id"]
                for row in duplicate_rows
                if row["duplicate_cross_condition"] == "true"
            }
        ),
        "interpretation": (
            "Equal observed SHA-256 proves equal file bytes only; parent "
            "recording lineage remains unknown."
        ),
    }


def _audit_summary(
    rows: tuple[Mapping[str, str], ...], level_decimal_places: int
) -> dict[str, object]:
    readable = tuple(row for row in rows if row["decode_status"] == "ok")
    durations = [float(row["duration_seconds"]) for row in readable]
    peak_fractions = [
        float(row["peak_fraction_full_scale"]) for row in readable
    ]
    rms_fractions = [
        float(row["rms_fraction_full_scale"]) for row in readable
    ]

    def level_summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"minimum": None, "maximum": None, "mean": None}
        return {
            "minimum": round(min(values), level_decimal_places),
            "maximum": round(max(values), level_decimal_places),
            "mean": round(sum(values) / len(values), level_decimal_places),
        }

    return {
        "row_count": len(rows),
        "integrity_status_counts": _count_values(rows, "integrity_status"),
        "decode_status_counts": _count_values(rows, "decode_status"),
        "error_code_counts": _count_values(rows, "error_code"),
        "sample_rate_hz_counts": _count_values(readable, "sample_rate_hz"),
        "channel_count_counts": _count_values(readable, "channel_count"),
        "sample_width_bytes_counts": _count_values(
            readable, "sample_width_bytes"
        ),
        "bit_depth_counts": _count_values(readable, "bit_depth"),
        "pcm_subtype_counts": _count_values(readable, "pcm_subtype"),
        "frame_count_counts": _count_values(readable, "frame_count"),
        "duration_seconds_counts": _count_values(readable, "duration_seconds"),
        "duration_seconds_min": min(durations) if durations else None,
        "duration_seconds_max": max(durations) if durations else None,
        "peak_fraction_full_scale": level_summary(peak_fractions),
        "rms_fraction_full_scale": level_summary(rms_fractions),
        "digital_endpoint_hit_count": sum(
            row["digital_endpoint_hit"] == "true" for row in readable
        ),
        "near_full_scale_candidate_count": sum(
            row["near_full_scale_candidate"] == "true" for row in readable
        ),
        "silent_candidate_count": sum(
            row["silent_candidate"] == "true" for row in readable
        ),
        "total_frame_count": sum(int(row["frame_count"]) for row in readable),
        "total_decoded_audio_bytes": sum(
            int(row["decoded_audio_bytes"]) for row in readable
        ),
    }


def generate_audio_audit(
    spec: AudioAuditSpec,
    repository_root: Path,
    config_path: Path,
    created_at_utc: str | None = None,
) -> Mapping[str, object]:
    """Verify, decode, summarize and atomically publish Day 5 evidence."""

    manifest_rows, manifest_metadata = load_source_manifest(spec)
    audited_rows = assign_exact_duplicate_groups(
        audit_manifest_row(row, spec) for row in manifest_rows
    )
    if len(audited_rows) != len(manifest_rows):
        raise RuntimeError("Audit row coverage differs from the source manifest")
    if [row["file_id"] for row in audited_rows] != [
        row["file_id"] for row in manifest_rows
    ]:
        raise RuntimeError("Audit row identity/order differs from the source manifest")

    csv_text = serialize_audit_csv(audited_rows)
    csv_hash = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    summary = _audit_summary(audited_rows, spec.level_decimal_places)
    duplicate_summary = _duplicate_summary(audited_rows)
    attention_required = (
        summary["integrity_status_counts"] != {"verified": len(audited_rows)}
        or summary["decode_status_counts"] != {"ok": len(audited_rows)}
    )
    module_path = Path(__file__).resolve()
    try:
        portable_module_path = module_path.relative_to(repository_root).as_posix()
    except ValueError:
        # Unit tests use a temporary repository root while exercising this
        # repository module. Never serialize the host's absolute source path.
        portable_module_path = "src/argus/data/audio_audit.py"
    metadata = {
        "schema_version": 1,
        "evidence_type": "decoded_audio_audit_metadata",
        "audit_id": spec.audit_id,
        "created_at_utc": created_at_utc
        or datetime.now(timezone.utc).isoformat(),
        "overall_status": "attention_required" if attention_required else "pass",
        "source": {
            "manifest_id": manifest_metadata["manifest_id"],
            "manifest_csv_path": spec.manifest_csv_path.relative_to(
                repository_root
            ).as_posix(),
            "manifest_csv_sha256": sha256_text_lf(spec.manifest_csv_path),
            "manifest_metadata_path": spec.manifest_metadata_path.relative_to(
                repository_root
            ).as_posix(),
            "manifest_metadata_sha256": sha256_text_lf(
                spec.manifest_metadata_path
            ),
            "manifest_row_count": len(manifest_rows),
            "raw_root_path": spec.raw_root_path.relative_to(
                repository_root
            ).as_posix(),
        },
        "builder": {
            "builder_id": spec.builder_id,
            "decoder": spec.decoder,
            "python_constraint": ">=3.12,<3.13",
            "config_path": config_path.relative_to(repository_root).as_posix(),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": portable_module_path,
            "module_sha256": sha256_text_lf(module_path),
            "text_hash_normalization": (
                "UTF-8 text with CRLF and CR normalized to LF"
            ),
            "command": "python scripts/audit_audio.py",
        },
        "audit": {
            "csv_path": spec.output_csv_path.relative_to(
                repository_root
            ).as_posix(),
            "csv_sha256": csv_hash,
            "columns": list(AUDIT_COLUMNS),
            "encoding": "utf-8",
            "line_ending": "LF",
            "ordering": "identical to Day 4 manifest relative-path order",
            "row_count": len(audited_rows),
        },
        "measurement_definitions": {
            "duration_seconds": "frame_count / sample_rate_hz",
            "peak_absolute": "maximum absolute integer PCM sample over all channels",
            "rms": "integer root-mean-square over all PCM samples and channels",
            "normalized_level_denominator": "2^(bit_depth-1)",
            "near_full_scale_fraction": spec.near_full_scale_fraction,
            "clipping_caution": (
                "Endpoint and near-full-scale flags are candidates, not proof "
                "of physical clipping."
            ),
        },
        "observed_summary": summary,
        "exact_duplicate_summary": duplicate_summary,
        "unknown_or_deferred": [
            "parent-recording lineage",
            "physical-machine identity beyond supplied labels",
            "cause of exact file duplication",
            "experimental split assignment",
            "waveform preprocessing and fixed-duration windowing",
            "physical clipping confirmation",
        ],
        "scope_guard": {
            "audio_decoded": True,
            "audio_metadata_audited": True,
            "exact_duplicate_groups_assigned": True,
            "parent_recording_lineage_inferred": False,
            "experimental_split_created": False,
            "preprocessing_performed": False,
            "normalization_fitted": False,
            "augmentation_performed": False,
            "model_trained": False,
        },
    }

    _atomic_write_text(spec.output_csv_path, csv_text)
    _atomic_write_text(
        spec.output_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata
