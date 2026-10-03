"""Read-only waveform audit of the accepted DEMAND archive extraction."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4
import zlib

from argus.data.audio_audit import (
    AudioDecodeFailure,
    _sanitize_error_detail,
    measure_pcm_wav,
)
from argus.data.manifest import sha256_text_lf
from argus.data.noise_acquisition import (
    archive_runtime_spec,
    load_demand_acquisition_spec,
)


UNKNOWN = "unknown"
AUDIT_COLUMNS = (
    "file_id",
    "source_version",
    "archive_name",
    "archive_relative_path",
    "archive_sha256",
    "archive_member_path",
    "relative_path",
    "expected_size_bytes",
    "observed_size_bytes",
    "expected_crc32",
    "observed_crc32",
    "expected_file_sha256",
    "observed_file_sha256",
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
    "duplicate_across_archives",
    "candidate_status",
    "admitted_for_augmentation",
)

MEASUREMENT_COLUMNS = (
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

BUILDER_PATHS = (
    "configs/data/demand_noise_audio_audit_v1.toml",
    "docs/noise_audio_audit_protocol.md",
    "src/argus/data/demand_noise_audio_audit.py",
    "src/argus/data/audio_audit.py",
    "src/argus/data/noise_acquisition.py",
    "src/argus/data/noise_source.py",
    "src/argus/data/manifest.py",
    "scripts/audit_demand_noise_audio.py",
    "tests/data/test_demand_noise_audio_audit.py",
)

NON_BUILDER_ALLOWLIST = {
    "LICENSE",
    "README.md",
    "docs/day28_review.md",
    "docs/data_card.md",
    "docs/decision_log.md",
    "docs/issue_tracker.md",
    "docs/noise_source_registry.md",
    "project/issues.json",
}


@dataclass(frozen=True)
class DemandNoiseAudioAuditSpec:
    """Validated Day 28 inputs, outputs and read-only measurement settings."""

    audit_id: str
    builder_id: str
    evidence_date: str
    repository_root: Path
    acquisition_config_path: Path
    acquisition_config_sha256: str
    acquisition_receipt_path: Path
    acquisition_receipt_sha256: str
    required_acquisition_run_status: str
    raw_root_path: Path
    expected_archive_count: int
    expected_file_count: int
    expected_total_file_bytes: int
    output_csv_path: Path
    output_metadata_path: Path
    hash_chunk_bytes: int
    decoder: str
    near_full_scale_fraction: float
    duration_decimal_places: int
    level_decimal_places: int


@dataclass(frozen=True)
class CandidateAudioFile:
    """One receipt-listed extracted file; no experiment role is implied."""

    file_id: str
    source_version: str
    archive_name: str
    archive_relative_path: str
    archive_sha256: str
    archive_member_path: str
    relative_path: str
    expected_size_bytes: int
    expected_crc32: str
    expected_file_sha256: str


def _path(root: Path, value: str, field: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} must remain inside the repository") from error
    return resolved


def _safe_posix_relative(value: object, field: str) -> str:
    text = str(value)
    path = PurePosixPath(text)
    if (
        not text
        or "\\" in text
        or "\x00" in text
        or any(part in {"", ".", ".."} for part in text.split("/"))
        or path.is_absolute()
    ):
        raise ValueError(f"{field} is not a safe relative POSIX path: {text!r}")
    return path.as_posix()


def _digest(value: object, field: str, length: int = 64) -> str:
    text = str(value).lower()
    if len(text) != length or any(
        character not in "0123456789abcdef" for character in text
    ):
        raise ValueError(f"{field} is not a valid hexadecimal digest")
    return text


def load_demand_noise_audio_audit_spec(
    config_path: Path, repository_root: Path
) -> DemandNoiseAudioAuditSpec:
    """Load the exact fail-closed Day 28 contract and verify input hashes."""

    root = repository_root.resolve()
    config_candidate = config_path if config_path.is_absolute() else root / config_path
    config = _path(
        root, config_candidate.resolve().relative_to(root).as_posix(), "config path"
    )
    payload = tomllib.loads(config.read_text(encoding="utf-8"))
    if set(payload) != {
        "schema_version",
        "audit_id",
        "builder_id",
        "evidence_date",
        "source",
        "output",
        "integrity",
        "measurement",
        "scope",
    }:
        raise ValueError("Unexpected Day 28 configuration fields")
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 28 configuration schema")
    if payload.get("audit_id") != "demand-noise-audio-audit-v1":
        raise ValueError("Unexpected Day 28 audit_id")
    if payload.get("builder_id") != "argus-demand-noise-audio-auditor-v1":
        raise ValueError("Unexpected Day 28 builder_id")

    source = payload["source"]
    required_source = {
        "acquisition_config_path": "configs/data/demand_noise_acquisition_v1.toml",
        "acquisition_receipt_path": "data/manifests/demand_noise_acquisition_v1.json",
        "required_acquisition_run_status": "accepted_committed_builder_rerun",
        "raw_root_path": "data/raw/noise/demand/extracted",
    }
    if not isinstance(source, dict) or set(source) != {
        *required_source,
        "acquisition_config_sha256",
        "acquisition_receipt_sha256",
        "expected_archive_count",
        "expected_file_count",
        "expected_total_file_bytes",
    } or any(
        source.get(key) != value for key, value in required_source.items()
    ):
        raise ValueError("Day 28 source paths/status differ from accepted Day 27")
    acquisition_config_sha = _digest(
        source.get("acquisition_config_sha256"),
        "source.acquisition_config_sha256",
    )
    acquisition_receipt_sha = _digest(
        source.get("acquisition_receipt_sha256"),
        "source.acquisition_receipt_sha256",
    )

    output = payload["output"]
    if not isinstance(output, dict) or set(output) != {
        "csv_path",
        "metadata_path",
    }:
        raise ValueError("Invalid Day 28 [output] table")
    if output != {
        "csv_path": "data/manifests/demand_noise_audio_audit_v1.csv",
        "metadata_path": "data/manifests/demand_noise_audio_audit_v1.meta.json",
    }:
        raise ValueError("Day 28 output paths differ from the frozen contract")

    integrity = payload["integrity"]
    expected_integrity = {
        "hash_algorithm": "sha256",
        "hash_chunk_bytes": 8388608,
        "verify_expected_size": True,
        "verify_expected_crc32": True,
        "verify_expected_sha256": True,
        "record_unlisted_files": True,
    }
    if integrity != expected_integrity:
        raise ValueError("Day 28 integrity checks may not be weakened")

    measurement = payload["measurement"]
    if not isinstance(measurement, dict) or set(measurement) != {
        "decoder",
        "near_full_scale_fraction",
        "duration_decimal_places",
        "level_decimal_places",
    } or measurement.get("decoder") != "python-wave-pcm":
        raise ValueError("Only the reviewed python-wave-pcm decoder is allowed")
    near_fraction = float(measurement["near_full_scale_fraction"])
    duration_places = int(measurement["duration_decimal_places"])
    level_places = int(measurement["level_decimal_places"])
    if not 0.0 < near_fraction <= 1.0:
        raise ValueError("near_full_scale_fraction must be in (0, 1]")
    if duration_places < 1 or level_places < 1:
        raise ValueError("Measurement decimal places must be positive")

    scope = payload["scope"]
    expected_scope = {
        "decode_audio": True,
        "measure_all_channels_together": True,
        "select_audio_channel": False,
        "mix_channels": False,
        "resample_audio": False,
        "normalize_audio": False,
        "assign_augmentation_role": False,
        "admit_audio_for_augmentation": False,
        "augment_real_audio": False,
        "train_model": False,
        "fit_threshold": False,
        "calculate_mimii_metrics": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
        "claim_noise_robustness": False,
        "claim_domain_generalisation": False,
        "authorize_redistribution": False,
    }
    if scope != expected_scope:
        raise ValueError("Day 28 scope differs from its read-only audit contract")

    evidence_date = str(payload["evidence_date"])
    datetime.strptime(evidence_date, "%Y-%m-%d")
    counts = {
        key: int(source[key])
        for key in (
            "expected_archive_count",
            "expected_file_count",
            "expected_total_file_bytes",
        )
    }
    if any(value <= 0 for value in counts.values()):
        raise ValueError("Day 28 expected inventory counts must be positive")

    acquisition_config_path = _path(
        root, str(source["acquisition_config_path"]), "acquisition config"
    )
    acquisition_receipt_path = _path(
        root, str(source["acquisition_receipt_path"]), "acquisition receipt"
    )
    if sha256_text_lf(acquisition_config_path) != acquisition_config_sha:
        raise ValueError("Day 27 acquisition configuration SHA-256 mismatch")
    observed_receipt_sha = hashlib.sha256(
        acquisition_receipt_path.read_bytes()
    ).hexdigest()
    if observed_receipt_sha != acquisition_receipt_sha:
        raise ValueError("Day 27 acquisition receipt SHA-256 mismatch")

    raw_root = _path(root, str(source["raw_root_path"]), "raw root")
    csv_path = _path(root, str(output["csv_path"]), "output.csv_path")
    metadata_path = _path(root, str(output["metadata_path"]), "output.metadata_path")
    for output_path in (csv_path, metadata_path):
        try:
            output_path.relative_to(raw_root)
        except ValueError:
            pass
        else:
            raise ValueError("Day 28 output must not be written inside raw audio")

    return DemandNoiseAudioAuditSpec(
        audit_id=str(payload["audit_id"]),
        builder_id=str(payload["builder_id"]),
        evidence_date=evidence_date,
        repository_root=root,
        acquisition_config_path=acquisition_config_path,
        acquisition_config_sha256=acquisition_config_sha,
        acquisition_receipt_path=acquisition_receipt_path,
        acquisition_receipt_sha256=acquisition_receipt_sha,
        required_acquisition_run_status=str(
            source["required_acquisition_run_status"]
        ),
        raw_root_path=raw_root,
        expected_archive_count=counts["expected_archive_count"],
        expected_file_count=counts["expected_file_count"],
        expected_total_file_bytes=counts["expected_total_file_bytes"],
        output_csv_path=csv_path,
        output_metadata_path=metadata_path,
        hash_chunk_bytes=int(integrity["hash_chunk_bytes"]),
        decoder=str(measurement["decoder"]),
        near_full_scale_fraction=near_fraction,
        duration_decimal_places=duration_places,
        level_decimal_places=level_places,
    )


def _load_receipt_candidates(
    spec: DemandNoiseAudioAuditSpec,
) -> tuple[tuple[CandidateAudioFile, ...], Mapping[str, object]]:
    acquisition = load_demand_acquisition_spec(
        spec.acquisition_config_path, spec.repository_root
    )
    if acquisition.receipt_path != spec.acquisition_receipt_path:
        raise ValueError("Day 27 receipt path differs from its acquisition config")
    if acquisition.source_spec.selected_archive_count != spec.expected_archive_count:
        raise ValueError("Day 28 expected archive count differs from Day 26")

    receipt = json.loads(spec.acquisition_receipt_path.read_text(encoding="utf-8"))
    if receipt.get("run_status") != spec.required_acquisition_run_status:
        raise ValueError("Day 27 receipt is not accepted")
    if receipt.get("builder", {}).get("accepted_committed_builder_rerun") is not True:
        raise ValueError("Day 27 receipt lacks accepted committed-builder evidence")
    if receipt.get("acceptance", {}).get("all_checks_passed") is not True:
        raise ValueError("Day 27 receipt does not pass its acceptance gate")
    acceptance_checks = receipt.get("acceptance", {})
    required_acceptance_checks = (
        "accepted_day26_inputs_exact",
        "selected_archive_count_exact",
        "published_sizes_exact",
        "published_md5_values_exact",
        "local_sha256_values_recorded",
        "zip_paths_and_crc_verified",
        "extracted_trees_exact",
    )
    if any(acceptance_checks.get(key) is not True for key in required_acceptance_checks):
        raise ValueError("Day 27 receipt has an incomplete acceptance checklist")
    if receipt.get("configuration", {}).get("sha256") != spec.acquisition_config_sha256:
        raise ValueError("Day 27 receipt does not bind the pinned configuration")
    if receipt.get("frozen_source", {}).get("governance_receipt_sha256") != (
        acquisition.source_receipt_sha256
    ):
        raise ValueError("Day 27 receipt does not bind accepted Day 26 evidence")

    scope_guard = receipt.get("scope_guard", {})
    if (
        scope_guard.get("audio_decoded") is not False
        or scope_guard.get("audio_properties_audited") is not False
        or scope_guard.get("admitted_noise_manifest_created") is not False
        or scope_guard.get("real_audio_augmented") is not False
        or scope_guard.get("model_trained") is not False
        or scope_guard.get("final_source_test_accessed") is not False
        or scope_guard.get("final_target_test_accessed") is not False
        or scope_guard.get("target_adaptation_accessed") is not False
    ):
        raise ValueError("Day 27 scope receipt is inconsistent with its frozen gate")

    official_by_name = {
        item.name: item for item in acquisition.source_spec.archives
    }
    archive_entries = receipt.get("archives")
    if not isinstance(archive_entries, list) or len(archive_entries) != (
        spec.expected_archive_count
    ):
        raise ValueError("Day 27 archive receipt coverage is incomplete")

    candidates: list[CandidateAudioFile] = []
    seen_archives: set[str] = set()
    seen_paths: set[str] = set()
    observed_file_bytes = 0
    for entry in archive_entries:
        if not isinstance(entry, dict):
            raise ValueError("Day 27 archive receipt contains an invalid entry")
        archive_name = str(entry.get("name", ""))
        if archive_name in seen_archives or archive_name not in official_by_name:
            raise ValueError("Day 27 archive name is missing, duplicated, or ungoverned")
        seen_archives.add(archive_name)
        official = official_by_name[archive_name]
        runtime = archive_runtime_spec(acquisition, official)
        archive_relative = _safe_posix_relative(
            entry.get("archive_relative_path"), "archive_relative_path"
        )
        extraction_relative = _safe_posix_relative(
            entry.get("extraction_relative_path"), "extraction_relative_path"
        )
        if archive_relative != runtime.archive_path.relative_to(
            spec.repository_root
        ).as_posix():
            raise ValueError("Day 27 archive path differs from governed source")
        if extraction_relative != runtime.extraction_path.relative_to(
            spec.repository_root
        ).as_posix():
            raise ValueError("Day 27 extraction path differs from governed source")
        if (
            int(entry.get("expected_size_bytes", -1)) != official.published_size_bytes
            or str(entry.get("expected_md5", "")).lower()
            != official.expected_checksum.lower()
            or int(entry.get("observed_size_bytes", -1))
            != official.published_size_bytes
            or str(entry.get("observed_md5", "")).lower()
            != official.expected_checksum.lower()
        ):
            raise ValueError(f"Day 27 archive identity mismatch: {archive_name}")
        archive_sha = _digest(
            entry.get("observed_sha256"), f"{archive_name}.observed_sha256"
        )
        tree = entry.get("extracted_tree")
        if not isinstance(tree, dict):
            raise ValueError(f"Missing extracted tree for {archive_name}")
        tree_files = tree.get("files")
        if not isinstance(tree_files, list) or int(tree.get("file_count", -1)) != len(
            tree_files
        ):
            raise ValueError(f"Invalid extracted-file inventory for {archive_name}")
        _digest(tree.get("tree_sha256"), f"{archive_name}.tree_sha256")
        tree_bytes = 0
        for member in tree_files:
            if not isinstance(member, dict):
                raise ValueError(f"Invalid extracted member for {archive_name}")
            member_path = _safe_posix_relative(
                member.get("relative_path"), "archive member relative_path"
            )
            size = int(member.get("size_bytes", -1))
            if size < 0:
                raise ValueError("Archive member has a negative size")
            crc32 = _digest(member.get("crc32"), "archive member crc32", 8)
            member_sha = _digest(member.get("sha256"), "archive member sha256")
            portable_path = f"{extraction_relative}/{member_path}"
            if portable_path in seen_paths:
                raise ValueError("Two Day 27 members resolve to the same candidate path")
            seen_paths.add(portable_path)
            tree_bytes += size
            observed_file_bytes += size
            file_id = f"demand-v1:{archive_name}:{member_path}"
            candidates.append(
                CandidateAudioFile(
                    file_id=file_id,
                    source_version=acquisition.source_spec.version,
                    archive_name=archive_name,
                    archive_relative_path=archive_relative,
                    archive_sha256=archive_sha,
                    archive_member_path=member_path,
                    relative_path=portable_path,
                    expected_size_bytes=size,
                    expected_crc32=crc32,
                    expected_file_sha256=member_sha,
                )
            )
        if tree_bytes != int(tree.get("total_bytes", -1)):
            raise ValueError(f"Extracted byte total differs for {archive_name}")
    if seen_archives != set(official_by_name):
        raise ValueError("Day 27 archive receipt differs from the official selected set")
    acquisition_summary = receipt.get("acquisition", {})
    expected_compressed_bytes = sum(
        item.published_size_bytes for item in acquisition.source_spec.archives
    )
    if (
        acquisition_summary.get("archive_count") != spec.expected_archive_count
        or acquisition_summary.get("expected_compressed_bytes")
        != expected_compressed_bytes
        or acquisition_summary.get("observed_compressed_bytes")
        != expected_compressed_bytes
    ):
        raise ValueError("Day 27 archive count or compressed byte total does not reconcile")
    if len(candidates) != spec.expected_file_count:
        raise ValueError("Day 28 candidate count differs from its frozen config")
    if observed_file_bytes != spec.expected_total_file_bytes:
        raise ValueError("Day 28 candidate byte total differs from its frozen config")
    extraction_summary = receipt.get("extraction", {})
    if (
        extraction_summary.get("archive_count") != spec.expected_archive_count
        or extraction_summary.get("file_count") != spec.expected_file_count
        or extraction_summary.get("total_uncompressed_bytes")
        != spec.expected_total_file_bytes
    ):
        raise ValueError("Day 27 extraction summary does not reconcile")
    candidates.sort(key=lambda item: item.relative_path)
    return tuple(candidates), receipt


def _file_identity(path: Path, chunk_bytes: int) -> tuple[int, str, str]:
    digest = hashlib.sha256()
    crc32 = 0
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(chunk_bytes):
            size += len(block)
            digest.update(block)
            crc32 = zlib.crc32(block, crc32)
    return size, f"{crc32 & 0xffffffff:08x}", digest.hexdigest()


def _base_row(candidate: CandidateAudioFile) -> dict[str, str]:
    row = {
        "file_id": candidate.file_id,
        "source_version": candidate.source_version,
        "archive_name": candidate.archive_name,
        "archive_relative_path": candidate.archive_relative_path,
        "archive_sha256": candidate.archive_sha256,
        "archive_member_path": candidate.archive_member_path,
        "relative_path": candidate.relative_path,
        "expected_size_bytes": str(candidate.expected_size_bytes),
        "observed_size_bytes": UNKNOWN,
        "expected_crc32": candidate.expected_crc32,
        "observed_crc32": UNKNOWN,
        "expected_file_sha256": candidate.expected_file_sha256,
        "observed_file_sha256": UNKNOWN,
        "integrity_status": UNKNOWN,
        "decode_status": "not_attempted",
        "error_code": "none",
        "error_detail": "none",
        "is_exact_duplicate": UNKNOWN,
        "exact_duplicate_group_id": UNKNOWN,
        "exact_duplicate_group_size": UNKNOWN,
        "duplicate_across_archives": UNKNOWN,
        "candidate_status": "candidate_unreviewed",
        "admitted_for_augmentation": "false",
    }
    row.update({field: UNKNOWN for field in MEASUREMENT_COLUMNS})
    return row


def _audit_candidate(
    candidate: CandidateAudioFile, spec: DemandNoiseAudioAuditSpec
) -> dict[str, str]:
    row = _base_row(candidate)
    path = spec.repository_root / Path(candidate.relative_path)
    if path.is_symlink():
        row.update(
            integrity_status="invalid_file_type",
            error_code="candidate_is_symlink",
            error_detail="receipt-listed path is a symbolic link",
        )
        return row
    relative_to_raw = Path(candidate.relative_path).relative_to(
        spec.raw_root_path.relative_to(spec.repository_root)
    )
    ancestor = spec.raw_root_path
    for part in relative_to_raw.parts[:-1]:
        ancestor = ancestor / part
        if ancestor.is_symlink():
            row.update(
                integrity_status="invalid_file_type",
                error_code="candidate_parent_is_symlink",
                error_detail="receipt-listed parent path is a symbolic link",
            )
            return row
    try:
        path.resolve(strict=False).relative_to(spec.raw_root_path.resolve())
    except ValueError as error:
        raise ValueError("Candidate path resolves outside the DEMAND raw root") from error
    if not path.exists():
        row.update(
            integrity_status="missing",
            error_code="candidate_file_missing",
            error_detail="receipt-listed extracted file is missing",
        )
        return row
    if not path.is_file():
        row.update(
            integrity_status="invalid_file_type",
            error_code="candidate_not_regular_file",
            error_detail="receipt-listed path is not a regular file",
        )
        return row

    try:
        observed_size, observed_crc, observed_sha = _file_identity(
            path, spec.hash_chunk_bytes
        )
    except OSError as error:
        detail = _sanitize_error_detail(str(error), path, spec.raw_root_path)
        row.update(
            integrity_status="read_error",
            error_code="candidate_read_error",
            error_detail=detail,
        )
        return row
    row.update(
        observed_size_bytes=str(observed_size),
        observed_crc32=observed_crc,
        observed_file_sha256=observed_sha,
    )
    mismatches = []
    if observed_size != candidate.expected_size_bytes:
        mismatches.append("size")
    if observed_crc != candidate.expected_crc32:
        mismatches.append("crc32")
    if observed_sha != candidate.expected_file_sha256:
        mismatches.append("sha256")
    if mismatches:
        row.update(
            integrity_status="identity_mismatch",
            error_code="expected_" + "_and_".join(mismatches) + "_mismatch",
            error_detail="observed bytes differ from the accepted Day 27 member identity",
        )
        return row

    row["integrity_status"] = "verified"
    try:
        # The frozen Day 5 decoder consumes only these four shared settings.
        # Keep its historical signature/fingerprint unchanged for provenance.
        row.update(measure_pcm_wav(path, spec))  # type: ignore[arg-type]
    except AudioDecodeFailure as error:
        row.update(
            decode_status="unreadable",
            error_code=error.code,
            error_detail=_sanitize_error_detail(
                error.detail, path, spec.raw_root_path
            ),
        )
        return row
    row["decode_status"] = "ok"
    return row


def _assign_duplicate_groups(
    rows: Iterable[dict[str, str]],
) -> tuple[dict[str, str], ...]:
    result = tuple(rows)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(result):
        digest = row["observed_file_sha256"]
        if digest != UNKNOWN:
            groups[digest].append(index)
    for digest, indices in groups.items():
        size = len(indices)
        archives = {result[index]["archive_name"] for index in indices}
        for index in indices:
            duplicate = size >= 2
            result[index].update(
                is_exact_duplicate="true" if duplicate else "false",
                exact_duplicate_group_id=f"sha256:{digest}" if duplicate else "none",
                exact_duplicate_group_size=str(size),
                duplicate_across_archives=(
                    "true" if duplicate and len(archives) > 1 else "false"
                ),
            )
    return result


def _observe_extraction_tree(
    raw_root: Path,
) -> tuple[set[str], set[str], set[str]]:
    files: set[str] = set()
    symlinks: set[str] = set()
    special: set[str] = set()
    if not raw_root.exists():
        return files, symlinks, special
    for root_text, directories, filenames in os.walk(raw_root, followlinks=False):
        current = Path(root_text)
        for name in tuple(directories):
            path = current / name
            if path.is_symlink():
                symlinks.add(path.relative_to(raw_root).as_posix())
                directories.remove(name)
        for name in filenames:
            path = current / name
            relative = path.relative_to(raw_root).as_posix()
            if path.is_symlink():
                symlinks.add(relative)
            elif path.is_file():
                files.add(relative)
            else:
                special.add(relative)
    return files, symlinks, special


def _serialize_csv(rows: Iterable[Mapping[str, str]]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=AUDIT_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(content, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _count(rows: Iterable[Mapping[str, str]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(row[field] for row in rows).items()))


def _summary(rows: tuple[Mapping[str, str], ...]) -> dict[str, object]:
    readable = tuple(row for row in rows if row["decode_status"] == "ok")
    rates = [int(row["sample_rate_hz"]) for row in readable]
    channels = [int(row["channel_count"]) for row in readable]
    durations = [float(row["duration_seconds"]) for row in readable]
    peaks = [float(row["peak_fraction_full_scale"]) for row in readable]
    rms = [float(row["rms_fraction_full_scale"]) for row in readable]
    duplicate_rows = tuple(row for row in rows if row["is_exact_duplicate"] == "true")
    duplicate_ids = {row["exact_duplicate_group_id"] for row in duplicate_rows}
    by_archive: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in readable:
        by_archive[row["archive_name"]].append(row)

    def range_summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"minimum": None, "maximum": None, "mean": None}
        return {
            "minimum": min(values),
            "maximum": max(values),
            "mean": sum(values) / len(values),
        }

    per_archive = {}
    for archive_name, archive_rows in sorted(by_archive.items()):
        per_archive[archive_name] = {
            "readable_file_count": len(archive_rows),
            "sample_rate_hz_counts": _count(archive_rows, "sample_rate_hz"),
            "channel_count_counts": _count(archive_rows, "channel_count"),
            "duration_seconds_counts": _count(archive_rows, "duration_seconds"),
        }
    return {
        "candidate_file_count": len(rows),
        "integrity_status_counts": _count(rows, "integrity_status"),
        "decode_status_counts": _count(rows, "decode_status"),
        "error_code_counts": _count(rows, "error_code"),
        "sample_rate_hz_counts": _count(readable, "sample_rate_hz"),
        "channel_count_counts": _count(readable, "channel_count"),
        "sample_width_bytes_counts": _count(readable, "sample_width_bytes"),
        "bit_depth_counts": _count(readable, "bit_depth"),
        "pcm_subtype_counts": _count(readable, "pcm_subtype"),
        "duration_seconds_counts": _count(readable, "duration_seconds"),
        "duration_seconds": range_summary(durations),
        "peak_fraction_full_scale": range_summary(peaks),
        "rms_fraction_full_scale": range_summary(rms),
        "digital_endpoint_hit_count": sum(
            row["digital_endpoint_hit"] == "true" for row in readable
        ),
        "near_full_scale_candidate_count": sum(
            row["near_full_scale_candidate"] == "true" for row in readable
        ),
        "silent_candidate_count": sum(
            row["silent_candidate"] == "true" for row in readable
        ),
        "total_frames": sum(int(row["frame_count"]) for row in readable),
        "total_decoded_audio_bytes": sum(
            int(row["decoded_audio_bytes"]) for row in readable
        ),
        "exact_duplicate_group_count": len(duplicate_ids),
        "files_in_exact_duplicate_groups": len(duplicate_rows),
        "duplicate_groups_across_archives": len(
            {
                row["exact_duplicate_group_id"]
                for row in duplicate_rows
                if row["duplicate_across_archives"] == "true"
            }
        ),
        "per_archive": per_archive,
        "duplicate_interpretation": (
            "Equal SHA-256 proves equal complete-file bytes only; it does not "
            "prove shared or independent recording lineage."
        ),
    }


def _git_builder_evidence(
    repository_root: Path,
    output_paths: set[str],
) -> dict[str, object]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {
            "git_commit_at_run": "unavailable",
            "builder_paths": list(BUILDER_PATHS),
            "builder_sha256": {},
            "builder_paths_match_git_commit": False,
            "unexpected_dirty_paths": [],
            "accepted_committed_builder_rerun": False,
        }

    dirty_paths = sorted(
        {
            line[3:].replace("\\", "/")
            for line in status.splitlines()
            if len(line) > 3
        }
    )
    builder_hashes: dict[str, str] = {}
    builder_matches = True
    for relative in BUILDER_PATHS:
        path = repository_root / Path(relative)
        if not path.is_file():
            builder_matches = False
            continue
        builder_hashes[relative] = sha256_text_lf(path)
        committed = subprocess.run(
            ["git", "show", f"{head}:{relative}"],
            cwd=repository_root,
            capture_output=True,
        )
        if committed.returncode != 0 or committed.stdout != path.read_bytes():
            builder_matches = False

    output_paths_normalized = {item.replace("\\", "/") for item in output_paths}
    unexpected = sorted(
        path
        for path in dirty_paths
        if path not in set(BUILDER_PATHS)
        and path not in output_paths_normalized
        and path not in NON_BUILDER_ALLOWLIST
    )
    accepted = builder_matches and not unexpected
    return {
        "git_commit_at_run": head,
        "builder_paths": list(BUILDER_PATHS),
        "builder_sha256": builder_hashes,
        "builder_paths_match_git_commit": builder_matches,
        "preserved_non_builder_dirty_paths": sorted(
            set(dirty_paths) & NON_BUILDER_ALLOWLIST
        ),
        "unexpected_dirty_paths": unexpected,
        "accepted_committed_builder_rerun": accepted,
    }


def generate_demand_noise_audio_audit(
    spec: DemandNoiseAudioAuditSpec,
    config_path: Path,
    created_at_utc: str | None = None,
) -> Mapping[str, object]:
    """Reverify, decode and publish the frozen DEMAND candidate inventory."""

    candidates, acquisition_receipt = _load_receipt_candidates(spec)
    observed_paths, symlink_paths, special_paths = _observe_extraction_tree(
        spec.raw_root_path
    )
    raw_relative_root = spec.raw_root_path.relative_to(
        spec.repository_root
    )
    expected_paths = {
        Path(item.relative_path).relative_to(raw_relative_root).as_posix()
        for item in candidates
    }
    missing_paths = sorted(expected_paths - observed_paths)
    unlisted_paths = sorted(observed_paths - expected_paths)
    tree_observation = {
        "expected_file_count": len(expected_paths),
        "observed_regular_file_count": len(observed_paths),
        "missing_expected_paths": missing_paths,
        "unlisted_regular_file_paths": unlisted_paths,
        "symlink_paths": sorted(symlink_paths),
        "special_file_paths": sorted(special_paths),
        "exact_file_inventory_match": not (
            missing_paths or unlisted_paths or symlink_paths or special_paths
        ),
    }

    rows = _assign_duplicate_groups(
        _audit_candidate(candidate, spec) for candidate in candidates
    )
    if len(rows) != spec.expected_file_count:
        raise RuntimeError("Day 28 audit row count differs from its frozen inventory")
    expected_repository_paths = sorted(
        item.relative_path for item in candidates
    )
    if [row["relative_path"] for row in rows] != expected_repository_paths:
        raise RuntimeError("Day 28 rows are not in deterministic path order")
    csv_text = _serialize_csv(rows)
    csv_bytes = csv_text.encode("utf-8")
    csv_hash = hashlib.sha256(csv_bytes).hexdigest()
    summary = _summary(rows)
    attention_required = (
        not tree_observation["exact_file_inventory_match"]
        or summary["integrity_status_counts"] != {"verified": len(rows)}
        or summary["decode_status_counts"] != {"ok": len(rows)}
    )
    module_path = Path(__file__).resolve()
    builder = _git_builder_evidence(
        spec.repository_root,
        {
            spec.output_csv_path.relative_to(spec.repository_root).as_posix(),
            spec.output_metadata_path.relative_to(spec.repository_root).as_posix(),
        },
    )
    committed_acceptance = bool(builder["accepted_committed_builder_rerun"])
    run_status = (
        "accepted_committed_builder_rerun"
        if committed_acceptance
        else "complete_pending_committed_builder_rerun"
    )
    overall_status = "attention_required" if attention_required else "pass"
    repo_relative_config = config_path.resolve().relative_to(
        spec.repository_root
    ).as_posix()
    metadata = {
        "schema_version": 1,
        "evidence_type": "demand_noise_candidate_audio_audit",
        "audit_id": spec.audit_id,
        "date": spec.evidence_date,
        "created_at_utc": created_at_utc
        or datetime.strptime(spec.evidence_date, "%Y-%m-%d")
        .replace(tzinfo=timezone.utc)
        .isoformat(),
        "run_status": run_status,
        "overall_status": overall_status,
        "question": (
            "Do all accepted Day 27 DEMAND extracted files match their frozen "
            "member identities and decode as supported PCM WAV audio?"
        ),
        "source": {
            "dataset": "DEMAND",
            "version": candidates[0].source_version if candidates else UNKNOWN,
            "acquisition_config_path": spec.acquisition_config_path.relative_to(
                spec.repository_root
            ).as_posix(),
            "acquisition_config_sha256": spec.acquisition_config_sha256,
            "acquisition_receipt_path": spec.acquisition_receipt_path.relative_to(
                spec.repository_root
            ).as_posix(),
            "acquisition_receipt_sha256": spec.acquisition_receipt_sha256,
            "acquisition_run_status": acquisition_receipt["run_status"],
            "archive_count": len({item.archive_name for item in candidates}),
            "candidate_file_count": len(candidates),
            "candidate_file_bytes": sum(
                item.expected_size_bytes for item in candidates
            ),
            "raw_root_path": spec.raw_root_path.relative_to(
                spec.repository_root
            ).as_posix(),
        },
        "builder": {
            "builder_id": spec.builder_id,
            "decoder": spec.decoder,
            "python_constraint": ">=3.12,<3.13",
            "config_path": repo_relative_config,
            "config_sha256": sha256_text_lf(config_path),
            "module_path": module_path.relative_to(
                spec.repository_root
            ).as_posix(),
            "module_sha256": sha256_text_lf(module_path),
            "text_hash_normalization": "UTF-8 text with CRLF and CR normalized to LF",
            "command": "python scripts/audit_demand_noise_audio.py",
            **builder,
        },
        "candidate_manifest": {
            "csv_path": spec.output_csv_path.relative_to(
                spec.repository_root
            ).as_posix(),
            "csv_sha256": csv_hash,
            "columns": list(AUDIT_COLUMNS),
            "encoding": "utf-8",
            "line_ending": "LF",
            "ordering": "ascending repository-relative extracted-file path",
            "row_count": len(rows),
            "status": "technical_candidate_inventory_not_admitted",
        },
        "extraction_tree_observation": tree_observation,
        "observed_summary": summary,
        "measurement_definitions": {
            "duration_seconds": "frame_count / sample_rate_hz",
            "all_channel_measurements": "interleaved integer samples measured together",
            "peak_absolute": "maximum absolute integer PCM sample across all channels",
            "rms": "integer root-mean-square across all PCM samples and channels",
            "normalized_level_denominator": "2^(bit_depth-1)",
            "near_full_scale_fraction": spec.near_full_scale_fraction,
            "clipping_caution": "endpoint/near-full-scale flags are candidates, not proof of physical clipping",
            "duplicates": "complete-file SHA-256 equality only; no parent-session inference",
        },
        "unknown_or_deferred": [
            "semantic environment and actual recording context for each file",
            "microphone identity and recording-session lineage",
            "channel-selection and channel-combination policy",
            "physical clipping confirmation",
            "cross-dataset session overlap with pump evaluation recordings",
            "licence discrepancy resolution and legal interpretation",
            "admission for noise-augmentation training",
        ],
        "scope_guard": {
            "audio_decoded": True,
            "audio_metadata_audited": True,
            "exact_duplicate_groups_assigned": True,
            "channel_selected": False,
            "channels_mixed": False,
            "resampling_performed": False,
            "normalization_performed": False,
            "preprocessing_performed": False,
            "augmentation_role_assigned": False,
            "audio_admitted_for_augmentation": False,
            "real_audio_augmented": False,
            "model_trained": False,
            "threshold_fitted": False,
            "mimii_metrics_calculated": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "noise_robustness_claimed": False,
            "domain_generalisation_claimed": False,
            "redistribution_authorized": False,
        },
    }

    _atomic_write(spec.output_csv_path, csv_text)
    _atomic_write(
        spec.output_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata
