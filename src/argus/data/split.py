"""Deterministic recording-level data roles with protected final tests."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4

from argus.data.audio_audit import AUDIT_COLUMNS
from argus.data.manifest import MANIFEST_COLUMNS, sha256_text_lf


SPLIT_COLUMNS = (
    "file_id",
    "relative_path",
    "file_sha256",
    "section",
    "domain",
    "provided_partition",
    "task_role",
    "condition_label",
    "parent_recording_lineage",
    "exact_duplicate_group_id",
    "split_role",
    "access_class",
    "assignment_stratum",
    "assignment_rank",
    "assignment_key",
)

REQUIRED_ROLES = {
    "model_train_source_normal",
    "normal_validation_source",
    "model_selection_source",
    "threshold_calibration_source",
    "final_source_test",
    "reserved_target_adaptation_normal",
    "final_target_test",
}


@dataclass(frozen=True)
class RolePolicy:
    """Permitted use metadata for one recording role."""

    access_class: str
    allowed_uses: tuple[str, ...]


@dataclass(frozen=True)
class SplitSpec:
    """Validated Day 6 source, allocation and permission settings."""

    split_id: str
    builder_id: str
    protocol_family: str
    repository_root: Path
    dataset_config_id: str
    machine_type: str
    sections: tuple[str, ...]
    manifest_csv_path: Path
    manifest_metadata_path: Path
    audit_csv_path: Path
    audit_metadata_path: Path
    output_csv_path: Path
    output_metadata_path: Path
    seed: str
    source_train_expected: int
    source_train_fit_count: int
    source_train_validation_count: int
    source_test_expected: int
    source_test_selection_count: int
    source_test_calibration_count: int
    source_test_final_count: int
    target_train_expected: int
    target_train_role: str
    target_test_expected: int
    target_test_role: str
    roles: Mapping[str, RolePolicy]
    protection: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class SplitRow:
    """One immutable manifested recording assigned to exactly one role."""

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
    assignment_stratum: str
    assignment_rank: int
    assignment_key: str


def _repository_path(repository_root: Path, value: str, field: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _unique_strings(values: Iterable[object], field: str) -> tuple[str, ...]:
    materialized = tuple(str(value) for value in values)
    if not materialized or len(materialized) != len(set(materialized)):
        raise ValueError(f"{field} must be non-empty and unique")
    return materialized


def load_split_spec(config_path: Path, repository_root: Path) -> SplitSpec:
    """Load and fail closed on an unsafe or incomplete split policy."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported split schema: {payload.get('schema_version')!r}")
    if payload.get("protocol_family") != "source_only_domain_generalisation":
        raise ValueError("Primary split must use strict source-only DG")

    dataset = payload["dataset"]
    source = payload["source"]
    output = payload["output"]
    assignment = payload["assignment"]
    if str(assignment["hash_algorithm"]).lower() != "sha256":
        raise ValueError("Recording assignment requires SHA-256")
    if not str(assignment["seed"]).strip():
        raise ValueError("Assignment seed cannot be empty")
    if not bool(assignment["require_zero_exact_byte_duplicates"]):
        raise ValueError("Version 1 must fail closed on exact duplicates")

    source_train = assignment["source_train_per_section"]
    source_test = assignment["source_test_per_section_condition"]
    target_train = assignment["target_train_per_section"]
    target_test = assignment["target_test_per_section_condition"]
    source_train_expected = int(source_train["expected_total"])
    source_train_fit = int(source_train["model_train_source_normal"])
    source_train_validation = int(source_train["normal_validation_source"])
    if source_train_fit + source_train_validation != source_train_expected:
        raise ValueError("Source-train allocation does not cover its stratum")
    source_test_expected = int(source_test["expected_total"])
    source_test_selection = int(source_test["model_selection_source"])
    source_test_calibration = int(source_test["threshold_calibration_source"])
    source_test_final = int(source_test["final_source_test"])
    if (
        source_test_selection + source_test_calibration + source_test_final
        != source_test_expected
    ):
        raise ValueError("Source-test allocation does not cover its stratum")
    counts = (
        source_train_expected,
        source_train_fit,
        source_train_validation,
        source_test_expected,
        source_test_selection,
        source_test_calibration,
        source_test_final,
        int(target_train["expected_total"]),
        int(target_test["expected_total"]),
    )
    if any(count <= 0 for count in counts):
        raise ValueError("All configured stratum counts must be positive")

    role_payload = payload["roles"]
    if set(role_payload) != REQUIRED_ROLES:
        raise ValueError("Configuration must define exactly the reviewed roles")
    roles = {
        role: RolePolicy(
            access_class=str(values["access_class"]),
            allowed_uses=_unique_strings(
                values["allowed_uses"], f"roles.{role}.allowed_uses"
            ),
        )
        for role, values in role_payload.items()
    }
    if roles["model_train_source_normal"].access_class != "fit":
        raise ValueError("Only the reviewed model-training role may be fit data")
    for final_role in ("final_source_test", "final_target_test"):
        if roles[final_role].access_class != "final_test":
            raise ValueError("Final roles must retain final_test access class")
        unsafe = {
            use
            for use in roles[final_role].allowed_uses
            if not use.startswith("frozen_")
        }
        if unsafe:
            raise ValueError(f"Final role has unsafe allowed uses: {unsafe}")

    protection_payload = payload["protection"]
    protection = {
        name: _unique_strings(values, f"protection.{name}")
        for name, values in protection_payload.items()
    }
    required_protection = {
        "fit_only_roles": ("model_train_source_normal",),
        "normalizer_only_roles": ("model_train_source_normal",),
        "augmentation_input_only_roles": ("model_train_source_normal",),
        "early_stopping_only_roles": ("normal_validation_source",),
        "hyperparameter_selection_only_roles": ("model_selection_source",),
        "threshold_fitting_only_roles": ("threshold_calibration_source",),
        "strict_dg_prohibited_roles": (
            "reserved_target_adaptation_normal",
            "final_source_test",
            "final_target_test",
        ),
        "final_test_roles": ("final_source_test", "final_target_test"),
    }
    if set(protection) != set(required_protection):
        raise ValueError("Protection table differs from the reviewed schema")
    for name, expected in required_protection.items():
        if set(protection[name]) != set(expected):
            raise ValueError(f"Unsafe protected-role mapping: {name}")

    scope = payload["scope"]
    enabled_scope = sorted(name for name, value in scope.items() if bool(value))
    if enabled_scope:
        raise ValueError(f"Day 6 scope violation: {enabled_scope}")

    target_train_role = str(target_train["role"])
    target_test_role = str(target_test["role"])
    if target_train_role != "reserved_target_adaptation_normal":
        raise ValueError("Target train must remain reserved from strict DG")
    if target_test_role != "final_target_test":
        raise ValueError("Target test must remain protected final target data")

    return SplitSpec(
        split_id=str(payload["split_id"]),
        builder_id=str(payload["builder_id"]),
        protocol_family=str(payload["protocol_family"]),
        repository_root=repository_root,
        dataset_config_id=str(dataset["config_id"]),
        machine_type=str(dataset["machine_type"]),
        sections=_unique_strings(dataset["sections"], "dataset.sections"),
        manifest_csv_path=_repository_path(
            repository_root, str(source["manifest_csv_path"]), "source.manifest_csv_path"
        ),
        manifest_metadata_path=_repository_path(
            repository_root,
            str(source["manifest_metadata_path"]),
            "source.manifest_metadata_path",
        ),
        audit_csv_path=_repository_path(
            repository_root,
            str(source["audio_audit_csv_path"]),
            "source.audio_audit_csv_path",
        ),
        audit_metadata_path=_repository_path(
            repository_root,
            str(source["audio_audit_metadata_path"]),
            "source.audio_audit_metadata_path",
        ),
        output_csv_path=_repository_path(
            repository_root, str(output["csv_path"]), "output.csv_path"
        ),
        output_metadata_path=_repository_path(
            repository_root, str(output["metadata_path"]), "output.metadata_path"
        ),
        seed=str(assignment["seed"]),
        source_train_expected=source_train_expected,
        source_train_fit_count=source_train_fit,
        source_train_validation_count=source_train_validation,
        source_test_expected=source_test_expected,
        source_test_selection_count=source_test_selection,
        source_test_calibration_count=source_test_calibration,
        source_test_final_count=source_test_final,
        target_train_expected=int(target_train["expected_total"]),
        target_train_role=target_train_role,
        target_test_expected=int(target_test["expected_total"]),
        target_test_role=target_test_role,
        roles=roles,
        protection=protection,
    )


def _load_csv(path: Path, columns: tuple[str, ...], evidence_name: str) -> tuple[dict[str, str], ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"{evidence_name} columns differ from the frozen schema")
        return tuple(dict(row) for row in reader)


def load_split_sources(
    spec: SplitSpec,
) -> tuple[tuple[dict[str, str], ...], Mapping[str, Mapping[str, str]]]:
    """Load, hash-check and join the Day 4 manifest and Day 5 audit."""

    manifest_metadata = json.loads(
        spec.manifest_metadata_path.read_text(encoding="utf-8")
    )
    audit_metadata = json.loads(spec.audit_metadata_path.read_text(encoding="utf-8"))
    if manifest_metadata.get("evidence_type") != "recording_manifest_metadata":
        raise ValueError("Manifest metadata has the wrong evidence type")
    if audit_metadata.get("evidence_type") != "decoded_audio_audit_metadata":
        raise ValueError("Audio audit metadata has the wrong evidence type")
    if audit_metadata.get("overall_status") != "pass":
        raise ValueError("Audio audit did not pass")

    manifest_hash = sha256_text_lf(spec.manifest_csv_path)
    audit_hash = sha256_text_lf(spec.audit_csv_path)
    if manifest_hash != manifest_metadata["manifest"]["sha256"]:
        raise ValueError("Manifest CSV differs from its frozen metadata")
    if audit_hash != audit_metadata["audit"]["csv_sha256"]:
        raise ValueError("Audio audit CSV differs from its frozen metadata")
    if audit_metadata["source"]["manifest_csv_sha256"] != manifest_hash:
        raise ValueError("Audio audit points to another manifest version")

    manifest_rows = _load_csv(spec.manifest_csv_path, MANIFEST_COLUMNS, "Manifest")
    audit_rows = _load_csv(spec.audit_csv_path, AUDIT_COLUMNS, "Audio audit")
    if len(manifest_rows) != int(manifest_metadata["manifest"]["row_count"]):
        raise ValueError("Manifest row count differs from its metadata")
    if len(audit_rows) != int(audit_metadata["audit"]["row_count"]):
        raise ValueError("Audit row count differs from its metadata")
    if len(manifest_rows) != len(audit_rows):
        raise ValueError("Manifest and audit coverage differ")

    audit_by_id = {row["file_id"]: row for row in audit_rows}
    if len(audit_by_id) != len(audit_rows):
        raise ValueError("Audio audit contains duplicate file IDs")
    manifest_ids = {row["file_id"] for row in manifest_rows}
    if manifest_ids != set(audit_by_id):
        raise ValueError("Manifest and audit file IDs differ")

    hashes: set[str] = set()
    for row in manifest_rows:
        audit = audit_by_id[row["file_id"]]
        if row["dataset_config_id"] != spec.dataset_config_id:
            raise ValueError("Manifest row uses another dataset configuration")
        if row["machine_type"] != spec.machine_type:
            raise ValueError("Manifest row uses another machine type")
        if row["relative_path"] != audit["relative_path"]:
            raise ValueError("Manifest/audit relative path mismatch")
        if row["file_sha256"] != audit["manifest_file_sha256"]:
            raise ValueError("Manifest/audit expected SHA-256 mismatch")
        if row["file_sha256"] != audit["observed_file_sha256"]:
            raise ValueError("Observed audio bytes differ from Day 4")
        if audit["integrity_status"] != "verified" or audit["decode_status"] != "ok":
            raise ValueError("A split candidate did not pass the audio audit")
        if audit["is_exact_duplicate"] != "false":
            raise ValueError("Version 1 refuses exact-byte duplicate candidates")
        if row["file_sha256"] in hashes:
            raise ValueError("Exact file SHA-256 occurs more than once")
        hashes.add(row["file_sha256"])
    return manifest_rows, audit_by_id


def assignment_key(seed: str, file_id: str) -> str:
    """Return the frozen deterministic rank key for one recording."""

    return hashlib.sha256(f"{seed}\0{file_id}".encode("utf-8")).hexdigest()


def _ordered(rows: Iterable[Mapping[str, str]], seed: str) -> list[Mapping[str, str]]:
    return sorted(rows, key=lambda row: (assignment_key(seed, row["file_id"]), row["file_id"]))


def _assign_stratum(
    rows: Iterable[Mapping[str, str]],
    role_counts: tuple[tuple[str, int], ...],
    stratum: str,
    spec: SplitSpec,
    audit_by_id: Mapping[str, Mapping[str, str]],
) -> list[SplitRow]:
    materialized = _ordered(rows, spec.seed)
    if len(materialized) != sum(count for _, count in role_counts):
        raise ValueError(
            f"Stratum count mismatch for {stratum}: observed={len(materialized)} "
            f"expected={sum(count for _, count in role_counts)}"
        )
    output: list[SplitRow] = []
    cursor = 0
    for role, count in role_counts:
        for rank, row in enumerate(materialized[cursor : cursor + count], start=cursor + 1):
            audit = audit_by_id[row["file_id"]]
            output.append(
                SplitRow(
                    file_id=row["file_id"],
                    relative_path=row["relative_path"],
                    file_sha256=row["file_sha256"],
                    section=row["section"],
                    domain=row["domain"],
                    provided_partition=row["provided_partition"],
                    task_role=row["task_role"],
                    condition_label=row["condition_label"],
                    parent_recording_lineage=row["parent_recording_lineage"],
                    exact_duplicate_group_id=audit["exact_duplicate_group_id"],
                    split_role=role,
                    access_class=spec.roles[role].access_class,
                    assignment_stratum=stratum,
                    assignment_rank=rank,
                    assignment_key=assignment_key(spec.seed, row["file_id"]),
                )
            )
        cursor += count
    return output


def build_split_rows(
    manifest_rows: Iterable[Mapping[str, str]],
    audit_by_id: Mapping[str, Mapping[str, str]],
    spec: SplitSpec,
) -> tuple[SplitRow, ...]:
    """Allocate every recording once within reviewed supplied strata."""

    rows = tuple(manifest_rows)
    assigned: list[SplitRow] = []
    for section in spec.sections:
        source_train = [
            row
            for row in rows
            if row["provided_partition"] == "train"
            and row["section"] == section
            and row["domain"] == "source"
            and row["task_role"] == "train"
            and row["condition_label"] == "normal"
        ]
        assigned.extend(
            _assign_stratum(
                source_train,
                (
                    ("model_train_source_normal", spec.source_train_fit_count),
                    ("normal_validation_source", spec.source_train_validation_count),
                ),
                f"train|source|section={section}|condition=normal",
                spec,
                audit_by_id,
            )
        )

        target_train = [
            row
            for row in rows
            if row["provided_partition"] == "train"
            and row["section"] == section
            and row["domain"] == "target"
            and row["task_role"] == "train"
            and row["condition_label"] == "normal"
        ]
        assigned.extend(
            _assign_stratum(
                target_train,
                ((spec.target_train_role, spec.target_train_expected),),
                f"train|target|section={section}|condition=normal",
                spec,
                audit_by_id,
            )
        )

        for condition in ("normal", "anomaly"):
            source_test = [
                row
                for row in rows
                if row["provided_partition"] == "source_test"
                and row["section"] == section
                and row["domain"] == "source"
                and row["task_role"] == "test"
                and row["condition_label"] == condition
            ]
            assigned.extend(
                _assign_stratum(
                    source_test,
                    (
                        ("model_selection_source", spec.source_test_selection_count),
                        (
                            "threshold_calibration_source",
                            spec.source_test_calibration_count,
                        ),
                        ("final_source_test", spec.source_test_final_count),
                    ),
                    f"source_test|source|section={section}|condition={condition}",
                    spec,
                    audit_by_id,
                )
            )

            target_test = [
                row
                for row in rows
                if row["provided_partition"] == "target_test"
                and row["section"] == section
                and row["domain"] == "target"
                and row["task_role"] == "test"
                and row["condition_label"] == condition
            ]
            assigned.extend(
                _assign_stratum(
                    target_test,
                    ((spec.target_test_role, spec.target_test_expected),),
                    f"target_test|target|section={section}|condition={condition}",
                    spec,
                    audit_by_id,
                )
            )

    if len(assigned) != len(rows):
        raise ValueError(
            f"Split coverage mismatch: assigned={len(assigned)} manifest={len(rows)}"
        )
    file_ids = [row.file_id for row in assigned]
    if len(file_ids) != len(set(file_ids)):
        raise ValueError("A recording was assigned more than once")
    if set(file_ids) != {row["file_id"] for row in rows}:
        raise ValueError("Split file IDs differ from the source manifest")

    ordered_output = tuple(sorted(assigned, key=lambda row: row.relative_path))
    validate_split_rows(ordered_output, spec)
    return ordered_output


def validate_split_rows(rows: Iterable[SplitRow], spec: SplitSpec) -> tuple[SplitRow, ...]:
    """Check role semantics independently of allocation implementation."""

    materialized = tuple(rows)
    role_counts = Counter(row.split_role for row in materialized)
    expected_counts = {
        "model_train_source_normal": len(spec.sections) * spec.source_train_fit_count,
        "normal_validation_source": len(spec.sections)
        * spec.source_train_validation_count,
        "model_selection_source": len(spec.sections)
        * 2
        * spec.source_test_selection_count,
        "threshold_calibration_source": len(spec.sections)
        * 2
        * spec.source_test_calibration_count,
        "final_source_test": len(spec.sections) * 2 * spec.source_test_final_count,
        "reserved_target_adaptation_normal": len(spec.sections)
        * spec.target_train_expected,
        "final_target_test": len(spec.sections) * 2 * spec.target_test_expected,
    }
    if dict(role_counts) != expected_counts:
        raise ValueError(
            f"Observed split-role counts differ from protocol: {dict(role_counts)}"
        )
    for row in materialized:
        if row.section not in spec.sections:
            raise ValueError("Split row contains an unregistered section")
        if row.exact_duplicate_group_id != "none":
            raise ValueError("Version 1 split contains an exact duplicate group")
        if row.split_role in {
            "model_train_source_normal",
            "normal_validation_source",
        } and not (
            row.provided_partition == "train"
            and row.domain == "source"
            and row.task_role == "train"
            and row.condition_label == "normal"
        ):
            raise ValueError("Training/normal-validation role has unsafe source data")
        if row.split_role in {
            "model_selection_source",
            "threshold_calibration_source",
            "final_source_test",
        } and not (
            row.provided_partition == "source_test"
            and row.domain == "source"
            and row.task_role == "test"
        ):
            raise ValueError("Source development/final role has unsafe source data")
        if row.split_role == "reserved_target_adaptation_normal" and not (
            row.provided_partition == "train"
            and row.domain == "target"
            and row.task_role == "train"
            and row.condition_label == "normal"
        ):
            raise ValueError("Reserved target-adaptation role has unsafe data")
        if row.split_role == "final_target_test" and not (
            row.provided_partition == "target_test"
            and row.domain == "target"
            and row.task_role == "test"
        ):
            raise ValueError("Final target role has unsafe data")
        if row.access_class != spec.roles[row.split_role].access_class:
            raise ValueError("Split access class differs from role policy")
        if row.assignment_key != assignment_key(spec.seed, row.file_id):
            raise ValueError("Split row has an invalid deterministic key")
    return materialized


def serialize_split_csv(rows: Iterable[SplitRow]) -> str:
    """Return canonical deterministic UTF-8 CSV with LF endings."""

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=SPLIT_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return stream.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _observed_summary(rows: Iterable[SplitRow]) -> list[dict[str, object]]:
    counts = Counter(
        (
            row.split_role,
            row.access_class,
            row.provided_partition,
            row.section,
            row.domain,
            row.condition_label,
        )
        for row in rows
    )
    return [
        {
            "split_role": key[0],
            "access_class": key[1],
            "provided_partition": key[2],
            "section": key[3],
            "domain": key[4],
            "condition_label": key[5],
            "file_count": count,
        }
        for key, count in sorted(counts.items())
    ]


def _membership_hash(rows: Iterable[SplitRow]) -> str:
    payload = "".join(f"{file_id}\n" for file_id in sorted(row.file_id for row in rows))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_split(
    spec: SplitSpec,
    repository_root: Path,
    config_path: Path,
    created_at_utc: str | None = None,
) -> Mapping[str, object]:
    """Build, validate and atomically publish the frozen Day 6 split."""

    manifest_rows, audit_by_id = load_split_sources(spec)
    rows = build_split_rows(manifest_rows, audit_by_id, spec)
    csv_text = serialize_split_csv(rows)
    csv_hash = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    role_counts = dict(sorted(Counter(row.split_role for row in rows).items()))
    role_membership = {
        role: {
            "file_count": role_counts[role],
            "sorted_file_id_sha256": _membership_hash(
                row for row in rows if row.split_role == role
            ),
        }
        for role in sorted(REQUIRED_ROLES)
    }
    final_rows = tuple(
        row for row in rows if row.split_role in spec.protection["final_test_roles"]
    )
    module_path = Path(__file__).resolve()
    try:
        portable_module_path = module_path.relative_to(repository_root).as_posix()
    except ValueError:
        portable_module_path = "src/argus/data/split.py"
    metadata = {
        "schema_version": 1,
        "evidence_type": "recording_level_split_metadata",
        "split_id": spec.split_id,
        "protocol_family": spec.protocol_family,
        "created_at_utc": created_at_utc or datetime.now(timezone.utc).isoformat(),
        "source": {
            "manifest_csv_path": spec.manifest_csv_path.relative_to(
                repository_root
            ).as_posix(),
            "manifest_csv_sha256": sha256_text_lf(spec.manifest_csv_path),
            "manifest_metadata_path": spec.manifest_metadata_path.relative_to(
                repository_root
            ).as_posix(),
            "manifest_metadata_sha256": sha256_text_lf(spec.manifest_metadata_path),
            "audio_audit_csv_path": spec.audit_csv_path.relative_to(
                repository_root
            ).as_posix(),
            "audio_audit_csv_sha256": sha256_text_lf(spec.audit_csv_path),
            "audio_audit_metadata_path": spec.audit_metadata_path.relative_to(
                repository_root
            ).as_posix(),
            "audio_audit_metadata_sha256": sha256_text_lf(
                spec.audit_metadata_path
            ),
        },
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": config_path.relative_to(repository_root).as_posix(),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": portable_module_path,
            "module_sha256": sha256_text_lf(module_path),
            "command": "python scripts/build_split.py",
            "hash_algorithm": "sha256",
            "seed": spec.seed,
            "assignment_ordering": "sha256(seed + NUL + file_id), then file_id",
            "text_hash_normalization": "UTF-8 text with CRLF and CR normalized to LF",
        },
        "split": {
            "csv_path": spec.output_csv_path.relative_to(repository_root).as_posix(),
            "csv_sha256": csv_hash,
            "row_count": len(rows),
            "columns": list(SPLIT_COLUMNS),
            "encoding": "utf-8",
            "line_ending": "LF",
            "ordering": "relative_path ascending by Unicode code point",
        },
        "role_counts": role_counts,
        "role_membership": role_membership,
        "role_policies": {
            role: {
                "access_class": policy.access_class,
                "allowed_uses": list(policy.allowed_uses),
            }
            for role, policy in sorted(spec.roles.items())
        },
        "protection": {
            name: list(roles) for name, roles in sorted(spec.protection.items())
        },
        "final_test": {
            "roles": list(spec.protection["final_test_roles"]),
            "file_count": len(final_rows),
            "sorted_file_id_sha256": _membership_hash(final_rows),
            "may_fit_model": False,
            "may_fit_normalization": False,
            "may_source_augmentation": False,
            "may_select_hyperparameters": False,
            "may_fit_threshold": False,
        },
        "observed_summary": _observed_summary(rows),
        "known_limitations": [
            "parent-recording lineage is unknown",
            "sections are not promoted to verified physical-machine identities",
            "unequal file hashes do not prove independent recording sessions",
        ],
        "scope_guard": {
            "recording_level_roles_created": True,
            "audio_windowed": False,
            "features_extracted": False,
            "normalization_fitted": False,
            "augmentation_performed": False,
            "threshold_fitted": False,
            "model_scores_calculated": False,
            "model_trained": False,
            "final_test_used_for_development": False,
        },
    }
    _atomic_write_text(spec.output_csv_path, csv_text)
    _atomic_write_text(
        spec.output_metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata
