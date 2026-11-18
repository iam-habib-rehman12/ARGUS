"""Administrative projections of supplied metadata buffers; no file I/O or grant.

Real buffers require the separately approved two-file metadata exception. The
shared split includes protected metadata, which is administratively parsed for
routing and then discarded. None of these declarations verifies audio bytes,
physical recording relationships, or a permission to fit or score a model.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
from pathlib import PurePosixPath, PureWindowsPath
import re

from argus.data.demand_noise_audio_audit import AUDIT_COLUMNS as DEMAND_AUDIT_COLUMNS
from argus.data.split import REQUIRED_ROLES, SPLIT_COLUMNS

MAX_MACHINE_INPUT_BYTES = 64 * 1024 * 1024
MAX_NOISE_INPUT_BYTES = 64 * 1024 * 1024
MACHINE_ROLES = ("model_train_source_normal", "threshold_calibration_source", "model_selection_source")
TRAIN_NOISE_ROLE = "augmentation_noise_train_only"
EVAL_NOISE_ROLE = "augmentation_noise_eval_only"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_UNKNOWN = frozenset({"", "unknown", "not_provided", "none"})
_WINDOWS_RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                               *(f"lpt{i}" for i in range(1, 10))})
_MACHINE_FIELDS = SPLIT_COLUMNS[:12]
_NOISE_FIELDS = tuple(field for field in DEMAND_AUDIT_COLUMNS if field not in {"error_code", "error_detail"})


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _opaque(value) -> bool:
    return (type(value) is str and bool(value) and value.strip() == value
            and all(ord(c) >= 32 and ord(c) != 127 for c in value))


def _hash(value, field="SHA-256") -> str:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise ValueError(f"Invalid declared {field}")
    return value


def _relative(value: str, *, raw_audio: bool = False) -> str:
    if not _opaque(value) or any(char in value for char in '\\:<>"|?*'):
        raise ValueError("Declared path must be portable, relative and traversal-free")
    path = PurePosixPath(value)
    if path.is_absolute() or PureWindowsPath(value).drive or ".." in path.parts or str(path) != value:
        raise ValueError("Declared path must be portable, relative and traversal-free")
    if any(part.endswith((".", " ")) or part.split(".", 1)[0].rstrip(" .").casefold() in _WINDOWS_RESERVED
           for part in path.parts):
        raise ValueError("Declared path contains a Windows alias or reserved device name")
    if raw_audio and (not value.startswith("data/raw/") or path.suffix.lower() != ".wav"):
        raise ValueError("Declared audio path must refer to a WAV under data/raw")
    return value


def _positive(value: str, field: str) -> int:
    if type(value) is not str or re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError(f"Invalid positive declared {field}")
    return int(value)


def _number(value: str, field: str) -> float:
    try:
        parsed = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid declared {field}") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"Invalid declared {field}")
    return parsed


def _boolean(value: str, field: str, *, allow_unknown: bool = False) -> bool | None:
    normalized = value.lower() if type(value) is str else None
    if allow_unknown and normalized == "unknown":
        return None
    if normalized not in {"true", "false"}:
        raise ValueError(f"Unknown or invalid declared {field}")
    return normalized == "true"


@dataclass(frozen=True)
class ArchiveRoleBinding:
    """Caller-supplied existing archive assignment; not access authorization."""

    training_archive_sha256s: tuple[str, ...]
    evaluation_archive_sha256s: tuple[str, ...]
    role_config_sha256: str
    role_config_id: str = "due-demand-archive-roles-v1"


def validate_archive_role_binding(binding: ArchiveRoleBinding) -> None:
    if type(binding) is not ArchiveRoleBinding or binding.role_config_id != "due-demand-archive-roles-v1":
        raise ValueError("Archive roles require the declared existing role configuration")
    _hash(binding.role_config_sha256, "archive-role configuration SHA-256")
    for values in (binding.training_archive_sha256s, binding.evaluation_archive_sha256s):
        if type(values) is not tuple or not values:
            raise ValueError("Archive roles require nonempty unique immutable tuples")
        for value in values:
            _hash(value, "archive SHA-256")
        if len(set(values)) != len(values):
            raise ValueError("Archive roles require nonempty unique immutable tuples")
    if set(binding.training_archive_sha256s) & set(binding.evaluation_archive_sha256s):
        raise ValueError("Training and evaluation archive assignments overlap")


@dataclass(frozen=True)
class MatchedReferenceInputProjection:
    """Canonical immutable package and projection receipt returned from memory."""

    package_bytes: bytes
    receipt_json: str

    @property
    def package_sha256(self) -> str:
        return hashlib.sha256(self.package_bytes).hexdigest()


def _csv(raw: bytes, expected: str, provenance_ref: str, columns: tuple[str, ...], limit: int):
    if type(raw) is not bytes or not raw or len(raw) > limit:
        raise ValueError("Metadata buffer must be nonempty bytes within software capacity")
    _hash(expected, "canonical metadata SHA-256")
    if not _opaque(provenance_ref):
        raise ValueError("Metadata projection requires an opaque provenance reference")
    try:
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as error:
        raise ValueError("Metadata buffer must be UTF-8 CSV") from error
    canonical_digest = hashlib.sha256(text.encode()).hexdigest()
    if canonical_digest != expected:
        raise ValueError("Metadata canonical SHA-256 differs from the declared source pin")
    reader = csv.reader(StringIO(text, newline=""), strict=True)
    try:
        if tuple(next(reader, ())) != columns:
            raise ValueError("Metadata columns differ from the exact source schema")
        for values in reader:
            if len(values) != len(columns):
                raise ValueError("Metadata row has missing or extra fields")
            yield values, canonical_digest
    except csv.Error as error:
        raise ValueError("Metadata buffer has malformed CSV syntax") from error


def _finish(raw, expected, provenance_ref, kind, records, summary, extra):
    package = {"schema_version": 1, "package_kind": kind, "source_canonical_lf_sha256": expected,
               "provenance_ref": provenance_ref, "records": sorted(records, key=lambda row: row["file_id"]),
               "declarations_only": True, **extra}
    package_bytes = _canonical(package).encode()
    receipt = {"schema_version": 1, "record_kind": "administrative_metadata_buffer_projection",
               "package_kind": kind, "source_raw_sha256": hashlib.sha256(raw).hexdigest(),
               "source_canonical_lf_sha256": expected, "source_byte_count": len(raw),
               "package_sha256": hashlib.sha256(package_bytes).hexdigest(),
               "package_byte_count": len(package_bytes), "producer_provenance_ref": provenance_ref,
               "upstream_file_io_performed_by_codec": False, "output_file_io_performed_by_codec": False,
               "access_permission_granted_by_codec": False, "audio_bytes_verified": False,
               "independence_verified": False, "metrics_or_inference_computed": False, **summary}
    return MatchedReferenceInputProjection(package_bytes, _canonical(receipt))


def project_machine_inputs(raw_split_csv: bytes, *, expected_canonical_sha256: str,
                           provenance_ref: str) -> MatchedReferenceInputProjection:
    """Project only train normals, calibration normals and source selection.

    Protected/other rows are checked only for CSV shape and routing role. No
    identities, labels, paths, summaries or counts from those rows are exported.
    Isolation against the discarded protected identities remains unverified.
    """
    records = []
    identities, hashes, paths = set(), set(), set()
    group_roles: dict[tuple[str, str], str] = {}
    role_index = SPLIT_COLUMNS.index("split_role")
    for values, _ in _csv(raw_split_csv, expected_canonical_sha256, provenance_ref,
                          SPLIT_COLUMNS, MAX_MACHINE_INPUT_BYTES):
        role = values[role_index]
        if role not in REQUIRED_ROLES:
            raise ValueError("Shared metadata row has an unknown routing role")
        if role not in MACHINE_ROLES:
            continue
        row = dict(zip(SPLIT_COLUMNS, values))
        condition = row["condition_label"]
        if condition not in {"normal", "anomaly"}:
            raise ValueError("Projected machine condition declaration is invalid")
        if role == "threshold_calibration_source" and condition == "anomaly":
            continue
        partition, task, access = (("train", "train", "fit") if role == "model_train_source_normal"
                                   else ("source_test", "test", "calibration" if role == "threshold_calibration_source" else "development"))
        if (row["domain"] != "source" or row["section"] not in {"00", "01", "02"}
                or row["provided_partition"] != partition or row["task_role"] != task
                or row["access_class"] != access or (role == "model_train_source_normal" and condition != "normal")):
            raise ValueError("Projected machine row violates its existing source-role semantics")
        if not _opaque(row["file_id"]):
            raise ValueError("Projected parent identity is invalid")
        if role == "model_train_source_normal" and row["exact_duplicate_group_id"] != "none":
            raise ValueError("Training parent duplicate-group declaration is not the required none value")
        digest = _hash(row["file_sha256"], "parent byte SHA-256")
        path = _relative(row["relative_path"], raw_audio=True)
        if row["file_id"] in identities or digest in hashes or path.casefold() in paths:
            raise ValueError("Projected machine cohorts contain duplicate identities, bytes or path aliases")
        identities.add(row["file_id"])
        hashes.add(digest)
        paths.add(path.casefold())
        for field in ("parent_recording_lineage", "exact_duplicate_group_id"):
            group = row[field]
            if group and not _opaque(group):
                raise ValueError("Projected lineage declaration is invalid")
            if group.lower() not in _UNKNOWN:
                key = (field, group)
                if key in group_roles and group_roles[key] != role:
                    raise ValueError("Declared projected lineage or duplicate group crosses roles")
                group_roles[key] = role
        records.append({field: row[field] for field in _MACHINE_FIELDS})
    counts = Counter((row["split_role"], row["section"], row["condition_label"]) for row in records)
    required = {(role, section, condition) for role in MACHINE_ROLES for section in ("00", "01", "02")
                for condition in (("normal", "anomaly") if role == "model_selection_source" else ("normal",))}
    if not required <= set(counts):
        raise ValueError("Projected machine package lacks a required role/section/class cell")
    summary = {"projected_parent_count": len(records),
               "projected_role_counts": dict(sorted(Counter(row["split_role"] for row in records).items())),
               "protected_rows_values_or_counts_forwarded": False,
               "cross_protected_identity_isolation_verified": False,
               "sample_bounds_verified": False, "physical_relationship_completeness_verified": False}
    extra = {"eligible_roles": list(MACHINE_ROLES), "protected_role_routing_only": True,
             "sample_metadata_present_in_source": False, "sample_bounds_verified": False,
             "training_duplicate_group_declarations_require_none": True,
             "cross_protected_identity_isolation_verified": False}
    return _finish(raw_split_csv, expected_canonical_sha256, provenance_ref,
                   "matched_reference_machine_input_declarations", records, summary, extra)


def _noise_identity(row):
    if not all(_opaque(row[field]) for field in ("file_id", "source_version", "archive_name", "candidate_status")):
        raise ValueError("Noise metadata has an invalid identity or historical candidate declaration")
    _hash(row["archive_sha256"], "archive SHA-256")
    for field in ("archive_relative_path", "archive_member_path"):
        _relative(row[field])
    _relative(row["relative_path"], raw_audio=True)
    for prefix in ("expected", "observed"):
        _hash(row[f"{prefix}_file_sha256"], "noise byte SHA-256")
        _positive(row[f"{prefix}_size_bytes"], "noise file size")
        if re.fullmatch(r"[0-9a-f]{8}", row[f"{prefix}_crc32"]) is None:
            raise ValueError("Invalid declared noise CRC32")
    if (row["expected_file_sha256"] != row["observed_file_sha256"]
            or row["expected_size_bytes"] != row["observed_size_bytes"]
            or row["expected_crc32"] != row["observed_crc32"]):
        raise ValueError("Noise expected and observed integrity declarations contradict")
    if row["integrity_status"] != "verified" or row["decode_status"] != "ok":
        raise ValueError("Noise metadata lacks verified/readable historical declarations")
    if (row["container"] != "WAV_RIFF" or row["compression_type"] != "NONE"
            or row["sample_width_bytes"] != "2" or row["bit_depth"] != "16"
            or row["pcm_subtype"] != "PCM_S16LE" or row["channel_count"] != "1"):
        raise ValueError("Noise metadata is not declared mono PCM16 WAV")
    rate = _positive(row["sample_rate_hz"], "noise sample rate")
    frames = _positive(row["frame_count"], "noise frame count")
    if rate != 16000 or _positive(row["sample_count"], "noise sample count") != frames:
        raise ValueError("Noise declared sample dimensions differ from the fixed 16kHz mono policy")
    if _positive(row["decoded_audio_bytes"], "decoded noise byte count") != frames * 2:
        raise ValueError("Noise decoded-size and sample declarations contradict")
    duration = _number(row["duration_seconds"], "noise duration")
    if abs(duration - frames / rate) > 1e-9:
        raise ValueError("Noise duration and frame declarations contradict")
    for field in ("peak_absolute", "peak_fraction_full_scale", "rms", "rms_fraction_full_scale"):
        _number(row[field], field)
    _boolean(row["admitted_for_augmentation"], "historical admission flag", allow_unknown=True)
    _boolean(row["near_full_scale_candidate"], "near-full-scale warning", allow_unknown=True)
    _boolean(row["duplicate_across_archives"], "cross-archive duplicate declaration", allow_unknown=True)


def project_noise_inputs(raw_noise_audit_csv: bytes, *, expected_canonical_sha256: str,
                         provenance_ref: str, archive_roles: ArchiveRoleBinding) -> MatchedReferenceInputProjection:
    """Carry existing archive roles and candidate rules without selecting channels.

    Training unusable candidates stop; evaluation unusable candidates are kept
    as ineligible declarations, matching the historical evaluation exclusion
    rule. A near-full-scale flag stays a warning and does not exclude a file.
    Historical admission flags remain declarations, never new audio authority.
    """
    validate_archive_role_binding(archive_roles)
    assignment = {digest: TRAIN_NOISE_ROLE for digest in archive_roles.training_archive_sha256s}
    assignment.update({digest: EVAL_NOISE_ROLE for digest in archive_roles.evaluation_archive_sha256s})
    records, ids, paths, archive_members = [], set(), set(), set()
    seen_archives, archive_coordinates, archive_paths = set(), {}, {}
    hashes_by_role = {TRAIN_NOISE_ROLE: set(), EVAL_NOISE_ROLE: set()}
    eligible_hashes = set()
    for values, _ in _csv(raw_noise_audit_csv, expected_canonical_sha256, provenance_ref,
                          DEMAND_AUDIT_COLUMNS, MAX_NOISE_INPUT_BYTES):
        row = dict(zip(DEMAND_AUDIT_COLUMNS, values))
        archive = row["archive_sha256"]
        if archive not in assignment:
            raise ValueError("Noise inventory has an archive outside the existing fixed assignment")
        role = assignment[archive]
        _noise_identity(row)
        identity, path, member = row["file_id"], row["relative_path"].casefold(), (archive, row["archive_member_path"].casefold())
        if identity in ids or path in paths or member in archive_members:
            raise ValueError("Noise metadata contains duplicate IDs, paths or archive-member aliases")
        ids.add(identity)
        paths.add(path)
        archive_members.add(member)
        coordinate = (row["archive_name"], row["archive_relative_path"].casefold())
        if archive in archive_coordinates and archive_coordinates[archive] != coordinate:
            raise ValueError("Noise archive name or path contradicts its digest identity")
        if coordinate[1] in archive_paths and archive_paths[coordinate[1]] != archive:
            raise ValueError("Noise archive path is assigned to conflicting digest identities")
        archive_coordinates[archive] = coordinate
        archive_paths[coordinate[1]] = archive
        seen_archives.add(archive)
        digest = row["observed_file_sha256"]
        other_role = EVAL_NOISE_ROLE if role == TRAIN_NOISE_ROLE else TRAIN_NOISE_ROLE
        if digest in hashes_by_role[other_role]:
            raise ValueError("Noise training and evaluation file digests overlap")
        hashes_by_role[role].add(digest)
        excluded = []
        for field in ("silent_candidate", "digital_endpoint_hit", "is_exact_duplicate"):
            # Historical pool loading treats unknown candidate flags as unusable:
            # fail training and exclude evaluation, preserving each raw value.
            if _boolean(row[field], field, allow_unknown=True) is not False:
                excluded.append(field)
        if excluded and role == TRAIN_NOISE_ROLE:
            raise ValueError("Training noise violates the carried-forward candidate eligibility rule")
        if not excluded:
            if digest in eligible_hashes:
                raise ValueError("Eligible noise candidates contain duplicate byte declarations")
            eligible_hashes.add(digest)
        declared = {field: row[field] for field in _NOISE_FIELDS}
        declared.update(pool_role=role, eligible_under_carried_forward_rule=not excluded,
                        eligibility_exclusion_reasons=excluded)
        records.append(declared)
    if seen_archives != set(assignment):
        raise ValueError("Noise audit inventory does not cover the exact existing archive assignment")
    eligible_counts = Counter(row["pool_role"] for row in records if row["eligible_under_carried_forward_rule"])
    if not eligible_counts[TRAIN_NOISE_ROLE] or not eligible_counts[EVAL_NOISE_ROLE]:
        raise ValueError("Both noise roles require at least one eligible declared candidate")
    summary = {"projected_noise_parent_count": len(records), "eligible_candidate_counts": dict(sorted(eligible_counts.items())),
               "training_evaluation_declared_archive_and_file_isolation": True,
               "near_full_scale_warning_preserved_without_exclusion": True,
               "historical_admission_flags_preserved": True, "channels_selected_or_mixed": False}
    extra = {"archive_role_config_id": archive_roles.role_config_id,
             "archive_role_config_sha256": archive_roles.role_config_sha256,
             "training_archive_sha256s": list(archive_roles.training_archive_sha256s),
             "evaluation_archive_sha256s": list(archive_roles.evaluation_archive_sha256s),
             "eligible_under_rule_is_not_content_access_authority": True,
             "noise_audio_bytes_and_samples_verified": False, "physical_environment_independence_verified": False}
    return _finish(raw_noise_audit_csv, expected_canonical_sha256, provenance_ref,
                   "matched_reference_noise_input_declarations", records, summary, extra)


def validate_machine_noise_byte_isolation(machine_projection: MatchedReferenceInputProjection,
                                          noise_projection: MatchedReferenceInputProjection) -> None:
    """Reject shared declared machine/noise bytes from in-memory packages only."""
    if type(machine_projection) is not MatchedReferenceInputProjection or type(noise_projection) is not MatchedReferenceInputProjection:
        raise ValueError("Cross-input isolation requires immutable metadata projections")
    machine = json.loads(machine_projection.package_bytes)
    noise = json.loads(noise_projection.package_bytes)
    if (machine.get("package_kind") != "matched_reference_machine_input_declarations"
            or noise.get("package_kind") != "matched_reference_noise_input_declarations"):
        raise ValueError("Cross-input isolation received the wrong package kinds")
    machine_hashes = {_hash(row["file_sha256"]) for row in machine["records"]}
    noise_hashes = {_hash(row["observed_file_sha256"]) for row in noise["records"]}
    if machine_hashes & noise_hashes:
        raise ValueError("Machine and noise input byte declarations overlap")
