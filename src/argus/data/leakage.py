"""Executable leakage and provenance guards for protected recording roles."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib
from types import MappingProxyType
from typing import Iterable, Mapping
from uuid import uuid4

from argus.data.manifest import sha256_text_lf
from argus.data.split import REQUIRED_ROLES, SPLIT_COLUMNS


STRICT_DG = "source_only_domain_generalisation"
TARGET_ASSISTED = "source_plus_target_fewshot"
FINAL_ROLES = {"final_source_test", "final_target_test"}
PROTECTED_DEVELOPMENT_ROLES = frozenset({
    "normal_validation_source", "reserved_target_adaptation_normal", *FINAL_ROLES,
})
DEVELOPMENT_POLICY_ID = "argus-development-access-v2"
HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ExpectedOperation:
    """Code-level safety boundary for one data-consuming operation."""

    roles: frozenset[str]
    conditions: frozenset[str]
    protocols: frozenset[str]
    permits_final_access: bool


def _expected_operation(
    roles: Iterable[str],
    conditions: Iterable[str] = (),
    protocols: Iterable[str] = (STRICT_DG,),
    permits_final_access: bool = False,
) -> ExpectedOperation:
    return ExpectedOperation(
        roles=frozenset(roles),
        conditions=frozenset(conditions),
        protocols=frozenset(protocols),
        permits_final_access=permits_final_access,
    )


EXPECTED_OPERATIONS: Mapping[str, ExpectedOperation] = {
    "model_fitting": _expected_operation(
        ["model_train_source_normal"], ["normal"]
    ),
    "feature_transform_fitting": _expected_operation(
        ["model_train_source_normal"], ["normal"]
    ),
    "normalization_fitting": _expected_operation(
        ["model_train_source_normal"], ["normal"]
    ),
    "training_augmentation_input": _expected_operation(
        ["model_train_source_normal"], ["normal"]
    ),
    "normal_only_early_stopping": _expected_operation(
        ["normal_validation_source"], ["normal"]
    ),
    "training_diagnostics": _expected_operation(
        ["normal_validation_source"], ["normal"]
    ),
    "hyperparameter_selection": _expected_operation(["model_selection_source"]),
    "feature_selection": _expected_operation(["model_selection_source"]),
    "model_comparison": _expected_operation(["model_selection_source"]),
    "normal_only_threshold_fitting": _expected_operation(
        ["threshold_calibration_source"], ["normal"]
    ),
    "supervised_threshold_fitting": _expected_operation(
        ["threshold_calibration_source"]
    ),
    "threshold_diagnostics": _expected_operation(
        ["threshold_calibration_source"]
    ),
    "development_cache_write": _expected_operation(
        [
            "model_train_source_normal",
            "normal_validation_source",
            "model_selection_source",
            "threshold_calibration_source",
        ]
    ),
    "target_assisted_model_fitting": _expected_operation(
        ["model_train_source_normal", "reserved_target_adaptation_normal"],
        ["normal"],
        [TARGET_ASSISTED],
    ),
    "target_assisted_normalization_fitting": _expected_operation(
        ["model_train_source_normal", "reserved_target_adaptation_normal"],
        ["normal"],
        [TARGET_ASSISTED],
    ),
    "target_assisted_cache_write": _expected_operation(
        ["model_train_source_normal", "reserved_target_adaptation_normal"],
        ["normal"],
        [TARGET_ASSISTED],
    ),
    "frozen_source_metric_reporting": _expected_operation(
        ["final_source_test"],
        protocols=[STRICT_DG, TARGET_ASSISTED],
        permits_final_access=True,
    ),
    "frozen_target_metric_reporting": _expected_operation(
        ["final_target_test"],
        protocols=[STRICT_DG, TARGET_ASSISTED],
        permits_final_access=True,
    ),
}

# V1 is retained solely to validate hash-pinned historical configuration files.
# Loading that schema cannot restore permissions superseded by AGENTS.md.
DEVELOPMENT_OPERATIONS: Mapping[str, ExpectedOperation] = MappingProxyType({
    **{name: EXPECTED_OPERATIONS[name] for name in (
        "model_fitting", "feature_transform_fitting", "normalization_fitting",
        "training_augmentation_input", "hyperparameter_selection", "feature_selection",
        "model_comparison", "normal_only_threshold_fitting",
    )},
    "reference_fitting": _expected_operation(["model_train_source_normal"], ["normal"]),
    "training_diagnostics": _expected_operation(
        ["model_train_source_normal", "model_selection_source"]
    ),
    "threshold_diagnostics": _expected_operation(["threshold_calibration_source"], ["normal"]),
    "development_cache_write": _expected_operation([
        "model_train_source_normal", "model_selection_source", "threshold_calibration_source",
    ]),
})


def validate_development_identity(recording: RecordingIdentity, *, operation: str) -> None:
    """Reject forbidden identities before any recording or feature content access.

    This mandatory code boundary also applies to callers holding legacy specs.
    It does not grant data-query or final-evaluation permission.
    """
    if recording.split_role in PROTECTED_DEVELOPMENT_ROLES:
        raise ValueError(f"Role {recording.split_role} is forbidden during development")
    if operation not in DEVELOPMENT_OPERATIONS:
        raise ValueError(f"Operation {operation!r} is forbidden by {DEVELOPMENT_POLICY_ID}")
    policy = DEVELOPMENT_OPERATIONS[operation]
    if recording.domain != "source" or recording.split_role not in policy.roles:
        raise ValueError(f"Role or domain is forbidden for {operation}: {recording.file_id}")
    # Cache generation and diagnostics must never admit anomalous training inputs.
    conditions = policy.conditions
    if recording.split_role == "model_train_source_normal":
        conditions = frozenset({"normal"})
    if recording.condition_label not in {"normal", "anomaly"} or (
        conditions and recording.condition_label not in conditions
    ):
        raise ValueError(f"Condition {recording.condition_label} is forbidden for {operation}")


@dataclass(frozen=True)
class OperationPolicy:
    """Validated configuration for one operation."""

    allowed_roles: frozenset[str]
    allowed_conditions: frozenset[str]
    allowed_protocols: frozenset[str]
    permits_final_access: bool


@dataclass(frozen=True)
class LeakageSpec:
    """Validated Day 7 leakage configuration."""

    repository_root: Path
    guard_id: str
    split_id: str
    split_csv_path: Path
    split_metadata_path: Path
    report_path: Path
    unknown_lineage_values: frozenset[str]
    section_policy: str
    operation_policies: Mapping[str, OperationPolicy]
    required_hash_fields: tuple[str, ...]


@dataclass(frozen=True)
class RecordingIdentity:
    """Minimum immutable identity and role fields needed by leakage guards."""

    file_id: str
    relative_path: str
    file_sha256: str
    section: str
    domain: str
    provided_partition: str
    task_role: str
    condition_label: str
    parent_recording_lineage: str
    exact_duplicate_group_id: str
    split_role: str
    access_class: str


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _unique_strings(
    values: Iterable[object], field: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    materialized = tuple(str(value) for value in values)
    if not allow_empty and not materialized:
        raise ValueError(f"{field} must be non-empty")
    if any(not value.strip() for value in materialized):
        raise ValueError(f"{field} cannot contain blank values")
    if len(materialized) != len(set(materialized)):
        raise ValueError(f"{field} must contain unique values")
    return materialized


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_sha256(value: object, field: str) -> str:
    normalized = str(value).lower()
    if not HASH_PATTERN.fullmatch(normalized):
        raise ValueError(f"{field} must be a lowercase SHA-256 value")
    return normalized


def membership_sha256(file_ids: Iterable[str]) -> str:
    """Hash a set-like recording membership using stable sorted IDs."""

    materialized = tuple(str(file_id) for file_id in file_ids)
    if len(materialized) != len(set(materialized)):
        raise ValueError("Membership cannot contain duplicate file IDs")
    payload = "\n".join(sorted(materialized)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_leakage_spec(config_path: Path, repository_root: Path) -> LeakageSpec:
    """Load the operation matrix and reject attempts to weaken it."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    schema = payload.get("schema_version")
    if type(schema) is not int or schema not in {1, 2}:
        raise ValueError(
            f"Unsupported leakage schema: {payload.get('schema_version')!r}"
        )
    if payload.get("guard_id") != f"argus-leakage-guard-v{schema}":
        raise ValueError("Unreviewed leakage guard identity")
    if schema == 2 and payload.get("development_policy_id") != DEVELOPMENT_POLICY_ID:
        raise ValueError("Unreviewed development access policy")
    if payload.get("split_id") != "mimii-due-pump-primary-v1":
        raise ValueError("Leakage guard must bind to the frozen split ID")

    source = payload["source"]
    output = payload["output"]
    identity = payload["identity"]
    if identity.get("recording_key") != "file_id":
        raise ValueError("Recording identity must remain file_id")
    if identity.get("byte_identity_key") != "file_sha256":
        raise ValueError("Byte identity must remain file_sha256")
    if identity.get("known_lineage_key") != "parent_recording_lineage":
        raise ValueError("Lineage identity must remain parent_recording_lineage")
    for flag in (
        "require_unique_recording_ids",
        "require_unique_byte_identities",
        "require_known_lineage_single_role",
    ):
        if identity.get(flag) is not True:
            raise ValueError(f"Leakage protection cannot disable {flag}")
    section_policy = str(identity.get("section_policy", ""))
    if (
        section_policy
        != "stratification_and_reporting_only_not_verified_machine_identity"
    ):
        raise ValueError("Section policy cannot invent or silently isolate identities")
    unknown_values = frozenset(
        value.lower()
        for value in _unique_strings(
            identity["unknown_lineage_values"], "identity.unknown_lineage_values"
        )
    )
    if not {"unknown", "not_provided", "none"}.issubset(unknown_values):
        raise ValueError("Known unknown-lineage sentinels cannot be omitted")

    experiment = payload["experiment"]
    required_hash_fields = _unique_strings(
        experiment["required_hash_fields"], "experiment.required_hash_fields"
    )
    expected_hash_fields = {
        "manifest_csv_sha256",
        "audio_audit_csv_sha256",
        "split_csv_sha256",
        "preprocessing_config_sha256",
        "experiment_config_sha256",
    }
    if set(required_hash_fields) != expected_hash_fields:
        raise ValueError("Experiment hash requirements differ from the reviewed set")
    for flag in (
        "require_full_git_commit",
        "require_clean_worktree",
        "require_explicit_input_file_ids",
        "require_seed_list",
        "require_final_access_authorization",
    ):
        if experiment.get(flag) is not True:
            raise ValueError(f"Experiment provenance cannot disable {flag}")

    operation_payload = payload["operations"]
    expected_operations = EXPECTED_OPERATIONS if schema == 1 else DEVELOPMENT_OPERATIONS
    if set(operation_payload) != set(expected_operations):
        raise ValueError("Operation table differs from the reviewed safety matrix")
    operation_policies: dict[str, OperationPolicy] = {}
    for operation, expected in expected_operations.items():
        configured = operation_payload[operation]
        roles = frozenset(
            _unique_strings(
                configured["allowed_roles"], f"operations.{operation}.allowed_roles"
            )
        )
        conditions = frozenset(
            _unique_strings(
                configured["allowed_conditions"],
                f"operations.{operation}.allowed_conditions",
                allow_empty=True,
            )
        )
        protocols = frozenset(
            _unique_strings(
                configured["allowed_protocols"],
                f"operations.{operation}.allowed_protocols",
            )
        )
        final_access = configured.get("permits_final_access")
        if (
            roles != expected.roles
            or conditions != expected.conditions
            or protocols != expected.protocols
            or final_access is not expected.permits_final_access
        ):
            raise ValueError(f"Unsafe permission change for operation {operation}")
        if not roles.issubset(REQUIRED_ROLES):
            raise ValueError(f"Unknown role in operation {operation}")
        if not final_access and roles.intersection(FINAL_ROLES):
            raise ValueError(f"Development operation {operation} contains final data")
        operation_policies[operation] = OperationPolicy(
            allowed_roles=roles,
            allowed_conditions=conditions,
            allowed_protocols=protocols,
            permits_final_access=bool(final_access),
        )

    scope = payload["scope"]
    enabled = sorted(name for name, value in scope.items() if bool(value))
    if enabled:
        raise ValueError(f"Day 7 scope violation in configuration: {enabled}")

    return LeakageSpec(
        repository_root=repository_root,
        guard_id=str(payload["guard_id"]),
        split_id=str(payload["split_id"]),
        split_csv_path=_repository_path(
            repository_root, source["split_csv_path"], "source.split_csv_path"
        ),
        split_metadata_path=_repository_path(
            repository_root,
            source["split_metadata_path"],
            "source.split_metadata_path",
        ),
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
        unknown_lineage_values=unknown_values,
        section_policy=section_policy,
        operation_policies=MappingProxyType({
            name: OperationPolicy(policy.roles, policy.conditions, policy.protocols, False)
            for name, policy in DEVELOPMENT_OPERATIONS.items()
        }),
        required_hash_fields=required_hash_fields,
    )


def _portable_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the repository: {path}") from exc


def _load_split_metadata(spec: LeakageSpec) -> Mapping[str, object]:
    metadata = json.loads(spec.split_metadata_path.read_text(encoding="utf-8"))
    if metadata.get("evidence_type") != "recording_level_split_metadata":
        raise ValueError("Source is not recording-level split metadata")
    if metadata.get("split_id") != spec.split_id:
        raise ValueError("Leakage configuration and split metadata IDs differ")
    split_metadata = metadata["split"]
    expected_path = _portable_path(spec.split_csv_path, spec.repository_root)
    if split_metadata.get("csv_path") != expected_path:
        raise ValueError("Split metadata points to a different CSV")
    if split_metadata.get("csv_sha256") != _sha256_bytes(spec.split_csv_path):
        raise ValueError("Split CSV no longer matches its frozen SHA-256")
    return metadata


def _read_recording_rows(path: Path) -> tuple[RecordingIdentity, ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
            raise ValueError("Split CSV columns differ from the frozen schema")
        rows = tuple(
            RecordingIdentity(
                file_id=row["file_id"],
                relative_path=row["relative_path"],
                file_sha256=row["file_sha256"],
                section=row["section"],
                domain=row["domain"],
                provided_partition=row["provided_partition"],
                task_role=row["task_role"],
                condition_label=row["condition_label"],
                parent_recording_lineage=row["parent_recording_lineage"],
                exact_duplicate_group_id=row["exact_duplicate_group_id"],
                split_role=row["split_role"],
                access_class=row["access_class"],
            )
            for row in reader
        )
    return rows


def validate_group_role_exclusivity(
    group_role_pairs: Iterable[tuple[str, str]],
    *,
    group_name: str,
    unknown_values: frozenset[str] = frozenset(),
) -> Mapping[str, int]:
    """Reject a declared machine/session/lineage group crossing data roles."""

    by_group: dict[str, list[str]] = defaultdict(list)
    known_row_count = 0
    for raw_group, raw_role in group_role_pairs:
        group = str(raw_group).strip()
        role = str(raw_role).strip()
        if not group or group.lower() in unknown_values:
            continue
        if not role:
            raise ValueError(f"{group_name} assignment has a blank role")
        known_row_count += 1
        by_group[group].append(role)
    crossings = {
        group: sorted(set(roles))
        for group, roles in by_group.items()
        if len(set(roles)) > 1
    }
    if crossings:
        sample_group = sorted(crossings)[0]
        raise ValueError(
            f"Declared {group_name} crosses roles: "
            f"{sample_group!r} -> {crossings[sample_group]}"
        )
    return {
        "known_group_row_count": known_row_count,
        "known_group_count": len(by_group),
        "cross_role_group_count": 0,
    }


def validate_known_lineage_exclusivity(
    rows: Iterable[RecordingIdentity], unknown_values: frozenset[str]
) -> Mapping[str, int]:
    """Reject a known parent recording appearing under multiple roles."""

    summary = validate_group_role_exclusivity(
        (
            (row.parent_recording_lineage, row.split_role)
            for row in rows
        ),
        group_name="parent recording lineage",
        unknown_values=unknown_values,
    )
    return {
        "known_lineage_row_count": summary["known_group_row_count"],
        "known_lineage_group_count": summary["known_group_count"],
        "cross_role_group_count": summary["cross_role_group_count"],
    }


def load_and_validate_recordings(
    spec: LeakageSpec,
) -> tuple[
    tuple[RecordingIdentity, ...], Mapping[str, object], Mapping[str, object]
]:
    """Validate the canonical recording identities independently of the builder."""

    metadata = _load_split_metadata(spec)
    rows = _read_recording_rows(spec.split_csv_path)
    if not rows:
        raise ValueError("Split cannot be empty")
    if len(rows) != int(metadata["split"]["row_count"]):
        raise ValueError("Split row count differs from metadata")

    file_ids = [row.file_id for row in rows]
    relative_paths = [row.relative_path for row in rows]
    file_hashes = [row.file_sha256 for row in rows]
    if any(not value for value in file_ids):
        raise ValueError("Blank recording identity in split")
    if len(file_ids) != len(set(file_ids)):
        raise ValueError("A recording ID appears more than once in the split")
    if len(relative_paths) != len(set(relative_paths)):
        raise ValueError("A recording path appears more than once in the split")
    if len(file_hashes) != len(set(file_hashes)):
        raise ValueError("Exact audio bytes appear more than once in the split")
    for file_hash in file_hashes:
        _require_sha256(file_hash, "split.file_sha256")

    role_policies = metadata["role_policies"]
    role_counts = Counter(row.split_role for row in rows)
    if set(role_counts) != REQUIRED_ROLES:
        raise ValueError("Split roles differ from the frozen role set")
    if dict(sorted(role_counts.items())) != metadata["role_counts"]:
        raise ValueError("Split role counts differ from metadata")

    for row in rows:
        if row.split_role not in role_policies:
            raise ValueError(f"Missing role policy for {row.split_role}")
        if row.access_class != role_policies[row.split_role]["access_class"]:
            raise ValueError(f"Access class does not inherit role for {row.file_id}")
        if row.exact_duplicate_group_id != "none":
            raise ValueError("Exact duplicate group entered the protected split")
        if row.split_role == "model_train_source_normal" and not (
            row.domain == "source"
            and row.condition_label == "normal"
            and row.provided_partition == "train"
            and row.task_role == "train"
        ):
            raise ValueError("Model-fit role contains non-source-normal training data")
        if row.split_role == "final_source_test" and not (
            row.domain == "source" and row.provided_partition == "source_test"
        ):
            raise ValueError("Final source role contains an invalid recording")
        if row.split_role == "final_target_test" and not (
            row.domain == "target" and row.provided_partition == "target_test"
        ):
            raise ValueError("Final target role contains an invalid recording")
        if row.split_role == "reserved_target_adaptation_normal" and not (
            row.domain == "target"
            and row.condition_label == "normal"
            and row.provided_partition == "train"
        ):
            raise ValueError("Reserved target role contains an invalid recording")

    lineage_summary = validate_known_lineage_exclusivity(
        rows, spec.unknown_lineage_values
    )
    final_count = sum(row.split_role in FINAL_ROLES for row in rows)
    checks = {
        "row_count": len(rows),
        "unique_file_id_count": len(set(file_ids)),
        "unique_relative_path_count": len(set(relative_paths)),
        "unique_file_sha256_count": len(set(file_hashes)),
        "role_counts": dict(sorted(role_counts.items())),
        "final_test_recording_count": final_count,
        "known_lineage": lineage_summary,
    }
    return rows, metadata, checks


def recording_index(
    rows: Iterable[RecordingIdentity],
) -> Mapping[str, RecordingIdentity]:
    """Index already validated recording identities."""

    materialized = tuple(rows)
    indexed = {row.file_id: row for row in materialized}
    if len(indexed) != len(materialized):
        raise ValueError("Cannot index duplicate recording IDs")
    return indexed


def authorize_operation(
    spec: LeakageSpec,
    recordings: Mapping[str, RecordingIdentity],
    *,
    operation: str,
    protocol_family: str,
    input_file_ids: Iterable[str],
) -> Mapping[str, object]:
    """Prove every operation input belongs to an authorized recording role."""

    if operation not in DEVELOPMENT_OPERATIONS or operation not in spec.operation_policies:
        raise ValueError(f"Unknown or forbidden development operation: {operation!r}")
    policy = spec.operation_policies[operation]
    expected = DEVELOPMENT_OPERATIONS[operation]
    if policy != OperationPolicy(expected.roles, expected.conditions, expected.protocols, False):
        raise ValueError("Unsafe in-memory development permission change")
    if protocol_family not in policy.allowed_protocols:
        raise ValueError(
            f"Operation {operation} is not permitted for {protocol_family}"
        )
    ids = tuple(str(file_id) for file_id in input_file_ids)
    if not ids:
        raise ValueError("Operation provenance must contain input file IDs")
    if len(ids) != len(set(ids)):
        raise ValueError("Operation provenance contains duplicate input file IDs")

    selected: list[RecordingIdentity] = []
    for file_id in ids:
        if file_id not in recordings:
            raise ValueError(f"Unknown operation input file ID: {file_id}")
        row = recordings[file_id]
        if row.file_id != file_id:
            raise ValueError("Operation index and recording identity differ")
        validate_development_identity(row, operation=operation)
        if row.split_role not in policy.allowed_roles:
            raise ValueError(
                f"Role {row.split_role} is forbidden for {operation}: {file_id}"
            )
        if (
            policy.allowed_conditions
            and row.condition_label not in policy.allowed_conditions
        ):
            raise ValueError(
                f"Condition {row.condition_label} is forbidden for {operation}: "
                f"{file_id}"
            )
        if row.split_role in FINAL_ROLES and not policy.permits_final_access:
            raise ValueError(f"Final-test recording entered {operation}: {file_id}")
        selected.append(row)

    contains_final = any(row.split_role in FINAL_ROLES for row in selected)
    if contains_final is not policy.permits_final_access:
        raise ValueError(
            f"Final-access declaration differs from the reviewed {operation} policy"
        )
    return {
        "development_policy_id": DEVELOPMENT_POLICY_ID,
        "operation": operation,
        "protocol_family": protocol_family,
        "input_file_count": len(selected),
        "input_file_ids_sha256": membership_sha256(ids),
        "role_counts": dict(
            sorted(Counter(row.split_role for row in selected).items())
        ),
        "condition_counts": dict(
            sorted(Counter(row.condition_label for row in selected).items())
        ),
        "final_test_accessed": contains_final,
    }


def validate_derivative_records(
    spec: LeakageSpec,
    recordings: Mapping[str, RecordingIdentity],
    derivative_rows: Iterable[Mapping[str, object]],
    *,
    operation: str,
    protocol_family: str,
) -> Mapping[str, object]:
    """Enforce role inheritance for windows, caches, embeddings, and scores."""

    rows = tuple(derivative_rows)
    if not rows:
        raise ValueError("Derivative manifest cannot be empty")
    artifact_ids: set[str] = set()
    parent_ids: list[str] = []
    kind_counts: Counter[str] = Counter()
    for row_number, row in enumerate(rows, start=1):
        artifact_id = str(row.get("artifact_id", "")).strip()
        artifact_kind = str(row.get("artifact_kind", "")).strip()
        parent_id = str(row.get("parent_file_id", "")).strip()
        if not artifact_id or not artifact_kind or not parent_id:
            raise ValueError(f"Derivative row {row_number} has blank identity fields")
        if artifact_id in artifact_ids:
            raise ValueError(f"Duplicate derivative artifact ID: {artifact_id}")
        artifact_ids.add(artifact_id)
        if parent_id not in recordings:
            raise ValueError(f"Derivative has unknown parent recording: {parent_id}")
        parent = recordings[parent_id]
        expected = {
            "parent_file_sha256": parent.file_sha256,
            "inherited_split_role": parent.split_role,
            "inherited_access_class": parent.access_class,
            "parent_recording_lineage": parent.parent_recording_lineage,
        }
        for field, expected_value in expected.items():
            if str(row.get(field, "")) != expected_value:
                raise ValueError(
                    f"Derivative {artifact_id} does not inherit {field} from "
                    f"{parent_id}"
                )
        if artifact_kind == "window":
            start = row.get("start_sample")
            end = row.get("end_sample")
            if isinstance(start, bool) or isinstance(end, bool):
                raise ValueError(f"Window {artifact_id} has invalid sample bounds")
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"Window {artifact_id} requires integer sample bounds")
            if start < 0 or end <= start:
                raise ValueError(f"Window {artifact_id} has invalid sample bounds")
        parent_ids.append(parent_id)
        kind_counts[artifact_kind] += 1

    authorization = authorize_operation(
        spec,
        recordings,
        operation=operation,
        protocol_family=protocol_family,
        input_file_ids=sorted(set(parent_ids)),
    )
    return {
        "derivative_row_count": len(rows),
        "unique_parent_recording_count": len(set(parent_ids)),
        "artifact_kind_counts": dict(sorted(kind_counts.items())),
        "operation_authorization": authorization,
    }


def _validate_portable_source(
    spec: LeakageSpec,
    record: Mapping[str, object],
    *,
    path_field: str,
    hash_field: str,
    expected_path: str | None = None,
    expected_hash: str | None = None,
) -> None:
    path = _repository_path(spec.repository_root, record[path_field], path_field)
    portable_path = _portable_path(path, spec.repository_root)
    if expected_path is not None and portable_path != expected_path:
        raise ValueError(f"{path_field} differs from frozen provenance")
    if not path.is_file():
        raise ValueError(f"Provenance file does not exist: {portable_path}")
    recorded_hash = _require_sha256(record[hash_field], hash_field)
    actual_hash = sha256_text_lf(path)
    if recorded_hash != actual_hash:
        raise ValueError(f"{hash_field} does not match {portable_path}")
    if expected_hash is not None and recorded_hash != expected_hash:
        raise ValueError(f"{hash_field} differs from frozen provenance")


def validate_experiment_record(
    spec: LeakageSpec,
    recordings: Mapping[str, RecordingIdentity],
    split_metadata: Mapping[str, object],
    record: Mapping[str, object],
) -> Mapping[str, object]:
    """Validate a machine-readable experiment record before accepting results."""

    if record.get("schema_version") != 1:
        raise ValueError("Experiment record schema must be 1")
    experiment_id = str(record.get("experiment_id", "")).strip()
    if not experiment_id:
        raise ValueError("Experiment record requires an experiment_id")
    if record.get("split_id") != spec.split_id:
        raise ValueError("Experiment record uses a different split ID")
    protocol_family = str(record.get("protocol_family", ""))
    operation = str(record.get("operation", ""))
    commit = str(record.get("git_commit", "")).lower()
    if not COMMIT_PATTERN.fullmatch(commit):
        raise ValueError("Experiment record requires a full lowercase Git commit")
    if record.get("working_tree_clean") is not True:
        raise ValueError("Experiment record requires a clean working tree")
    seeds = record.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Experiment record requires a non-empty seed list")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("Experiment seeds must be integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Experiment seeds must be unique")
    input_file_ids = record.get("input_file_ids")
    if not isinstance(input_file_ids, list) or not input_file_ids:
        raise ValueError("Experiment record requires explicit input_file_ids")
    if record.get("input_file_ids_sha256") != membership_sha256(input_file_ids):
        raise ValueError("Experiment input membership hash is invalid")

    source = split_metadata["source"]
    split = split_metadata["split"]
    _validate_portable_source(
        spec,
        record,
        path_field="manifest_csv_path",
        hash_field="manifest_csv_sha256",
        expected_path=source["manifest_csv_path"],
        expected_hash=source["manifest_csv_sha256"],
    )
    _validate_portable_source(
        spec,
        record,
        path_field="audio_audit_csv_path",
        hash_field="audio_audit_csv_sha256",
        expected_path=source["audio_audit_csv_path"],
        expected_hash=source["audio_audit_csv_sha256"],
    )
    _validate_portable_source(
        spec,
        record,
        path_field="split_csv_path",
        hash_field="split_csv_sha256",
        expected_path=split["csv_path"],
        expected_hash=split["csv_sha256"],
    )
    _validate_portable_source(
        spec,
        record,
        path_field="preprocessing_config_path",
        hash_field="preprocessing_config_sha256",
    )
    _validate_portable_source(
        spec,
        record,
        path_field="experiment_config_path",
        hash_field="experiment_config_sha256",
    )

    authorization = authorize_operation(
        spec,
        recordings,
        operation=operation,
        protocol_family=protocol_family,
        input_file_ids=input_file_ids,
    )
    final_accessed = record.get("final_test_accessed")
    if not isinstance(final_accessed, bool):
        raise ValueError("final_test_accessed must be an explicit boolean")
    if final_accessed is not authorization["final_test_accessed"]:
        raise ValueError("Final-test access declaration is false or inconsistent")
    authorization_path = str(record.get("final_access_authorization", "")).strip()
    if final_accessed:
        if authorization_path.lower() in {"", "none", "not_applicable"}:
            raise ValueError("Final-test access requires an authorization record")
        authorization_file = _repository_path(
            spec.repository_root,
            authorization_path,
            "final_access_authorization",
        )
        if not authorization_file.is_file():
            raise ValueError("Final-test authorization record does not exist")
    elif authorization_path.lower() not in {"none", "not_applicable"}:
        raise ValueError("Development experiment must declare no final authorization")

    return {
        "experiment_id": experiment_id,
        "git_commit": commit,
        "seeds": list(seeds),
        "operation_authorization": authorization,
        "provenance_status": "pass",
    }


def _operation_matrix_sha256(spec: LeakageSpec) -> str:
    payload = {
        operation: {
            "allowed_roles": sorted(policy.allowed_roles),
            "allowed_conditions": sorted(policy.allowed_conditions),
            "allowed_protocols": sorted(policy.allowed_protocols),
            "permits_final_access": policy.permits_final_access,
        }
        for operation, policy in sorted(spec.operation_policies.items())
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_leakage_report(
    spec: LeakageSpec, config_path: Path
) -> Mapping[str, object]:
    """Build deterministic evidence for the current canonical split."""

    rows, metadata, checks = load_and_validate_recordings(spec)
    lineage = checks["known_lineage"]
    lineage_status = (
        "pass"
        if lineage["known_lineage_group_count"] > 0
        else "not_evaluable_all_lineage_unknown"
    )
    module_path = Path(__file__).resolve()
    report = {
        "schema_version": 1,
        "evidence_type": "leakage_guard_report",
        "guard_id": spec.guard_id,
        "split_id": spec.split_id,
        "overall_status": "pass_with_known_lineage_limitation",
        "source": {
            "split_csv_path": _portable_path(
                spec.split_csv_path, spec.repository_root
            ),
            "split_csv_sha256": _sha256_bytes(spec.split_csv_path),
            "split_metadata_path": _portable_path(
                spec.split_metadata_path, spec.repository_root
            ),
            "split_metadata_sha256": sha256_text_lf(spec.split_metadata_path),
            "manifest_csv_path": metadata["source"]["manifest_csv_path"],
            "manifest_csv_sha256": metadata["source"]["manifest_csv_sha256"],
            "audio_audit_csv_path": metadata["source"]["audio_audit_csv_path"],
            "audio_audit_csv_sha256": metadata["source"][
                "audio_audit_csv_sha256"
            ],
        },
        "builder": {
            "config_path": _portable_path(config_path, spec.repository_root),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/check_leakage.py",
            "deterministic_runtime_timestamp_omitted": True,
        },
        "recording_checks": checks,
        "check_results": [
            {
                "check": "recording_id_exclusivity",
                "status": "pass",
                "evidence_count": checks["unique_file_id_count"],
            },
            {
                "check": "exact_byte_identity_exclusivity",
                "status": "pass",
                "evidence_count": checks["unique_file_sha256_count"],
            },
            {
                "check": "role_and_access_class_inheritance",
                "status": "pass",
                "evidence_count": checks["row_count"],
            },
            {
                "check": "known_parent_lineage_single_role",
                "status": lineage_status,
                "evidence_count": lineage["known_lineage_group_count"],
            },
            {
                "check": "section_identity_separation",
                "status": "not_required_by_primary_protocol",
                "policy": spec.section_policy,
            },
            {
                "check": "operation_permission_matrix",
                "status": "pass",
                "evidence_count": len(spec.operation_policies),
            },
        ],
        "operation_policy": {
            "development_policy_id": DEVELOPMENT_POLICY_ID,
            "operation_count": len(spec.operation_policies),
            "matrix_sha256": _operation_matrix_sha256(spec),
            "operations": sorted(spec.operation_policies),
            "final_access_operations": sorted(
                operation
                for operation, policy in spec.operation_policies.items()
                if policy.permits_final_access
            ),
        },
        "future_artifact_state": {
            "real_derivative_rows_checked": 0,
            "real_operation_records_checked": 0,
            "real_experiment_records_checked": 0,
            "status": "validators_ready_no_real_derivatives_or_experiments_yet",
            "test_module": "tests/leakage/test_leakage_guard.py",
        },
        "known_limitations": [
            "parent-recording lineage is unknown and cannot be proven disjoint",
            "sections are not verified physical-machine identities",
            "unequal file hashes do not exclude re-encodings, excerpts, or near duplicates",
            "future-artifact guards are tested with deliberate fixtures until real artifacts exist",
        ],
        "scope_guard": {
            "recording_split_revalidated": True,
            "operation_permissions_created": True,
            "derivative_inheritance_validator_created": True,
            "experiment_provenance_validator_created": True,
            "audio_windowed": False,
            "features_extracted": False,
            "normalization_fitted": False,
            "augmentation_performed": False,
            "threshold_fitted": False,
            "model_scores_calculated": False,
            "model_trained": False,
            "final_test_accessed": False,
        },
    }
    if len(rows) != checks["row_count"]:
        raise AssertionError("Internal leakage report count mismatch")
    return report


def serialize_report(report: Mapping[str, object]) -> str:
    """Serialize report evidence canonically."""

    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def write_leakage_report(spec: LeakageSpec, config_path: Path) -> Mapping[str, object]:
    """Validate and atomically publish the deterministic Day 7 report."""

    report = build_leakage_report(spec, config_path)
    text = serialize_report(report)
    spec.report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.report_path.with_name(
        f".{spec.report_path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, spec.report_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return report
