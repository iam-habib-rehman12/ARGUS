"""Deterministic per-file manifests without opening or decoding audio."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib
from typing import Iterable, Mapping
from uuid import uuid4


MANIFEST_COLUMNS = (
    "file_id",
    "dataset_config_id",
    "archive_sha256",
    "relative_path",
    "raw_filename",
    "file_size_bytes",
    "file_sha256",
    "machine_type",
    "section",
    "domain",
    "provided_partition",
    "task_role",
    "condition_label",
    "filename_index",
    "attribute_text",
    "parser_status",
    "parent_recording_lineage",
)


@dataclass(frozen=True)
class ManifestSpec:
    """Validated, repository-relative Day 4 manifest settings."""

    manifest_id: str
    builder_id: str
    dataset_config_id: str
    dataset_name: str
    machine_type: str
    official_record_url: str
    doi: str
    license: str
    acquisition_receipt_path: Path
    raw_root_path: Path
    archive_relative_path: str
    archive_sha256: str
    csv_path: Path
    metadata_path: Path
    filename_pattern: str
    allowed_sections: tuple[str, ...]
    allowed_partitions: tuple[str, ...]
    require_training_attribute_text: bool
    forbid_test_attribute_text: bool
    hash_chunk_bytes: int
    task_page_url: str
    baseline_repository_url: str
    semantics_notes: str


@dataclass(frozen=True)
class ParsedFilename:
    """Official core fields plus uninterpreted filename residue."""

    section: str
    domain: str
    task_role: str
    condition_label: str
    filename_index: str
    attribute_text: str


@dataclass(frozen=True)
class ManifestRow:
    """One immutable extracted file represented by portable metadata."""

    file_id: str
    dataset_config_id: str
    archive_sha256: str
    relative_path: str
    raw_filename: str
    file_size_bytes: int
    file_sha256: str
    machine_type: str
    section: str
    domain: str
    provided_partition: str
    task_role: str
    condition_label: str
    filename_index: str
    attribute_text: str
    parser_status: str
    parent_recording_lineage: str


def _repository_path(repository_root: Path, value: str, field: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative: {value!r}")
    return repository_root / candidate


def _validate_sha256(value: str, field: str) -> str:
    normalized = value.lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{field} must be 64 lowercase hexadecimal characters")
    return normalized


def load_manifest_spec(config_path: Path, repository_root: Path) -> ManifestSpec:
    """Load and validate the versioned Day 4 configuration."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported manifest configuration schema: "
            f"{payload.get('schema_version')!r}"
        )

    dataset = payload["dataset"]
    source = payload["source"]
    output = payload["output"]
    parsing = payload["parsing"]
    hashing = payload["hashing"]
    semantics = payload["official_semantics"]
    if hashing["algorithm"].lower() != "sha256":
        raise ValueError("Recording manifests require SHA-256")
    if int(hashing["chunk_bytes"]) <= 0:
        raise ValueError("hashing.chunk_bytes must be positive")

    pattern = str(parsing["filename_pattern"])
    compiled = re.compile(pattern)
    required_groups = {
        "section",
        "domain",
        "task_role",
        "condition_label",
        "filename_index",
        "attribute_text",
    }
    if set(compiled.groupindex) != required_groups:
        raise ValueError(
            "filename_pattern must define exactly the required named groups"
        )

    allowed_sections = tuple(str(value) for value in parsing["allowed_sections"])
    allowed_partitions = tuple(
        str(value) for value in parsing["allowed_partitions"]
    )
    if not allowed_sections or len(set(allowed_sections)) != len(allowed_sections):
        raise ValueError("allowed_sections must be non-empty and unique")
    expected_partitions = {"train", "source_test", "target_test"}
    if set(allowed_partitions) != expected_partitions:
        raise ValueError(
            "allowed_partitions must be train, source_test, and target_test"
        )

    archive_relative_path = str(source["archive_relative_path"])
    _repository_path(
        repository_root, archive_relative_path, "archive_relative_path"
    )
    return ManifestSpec(
        manifest_id=str(payload["manifest_id"]),
        builder_id=str(payload["builder_id"]),
        dataset_config_id=str(dataset["config_id"]),
        dataset_name=str(dataset["name"]),
        machine_type=str(dataset["machine_type"]),
        official_record_url=str(dataset["official_record_url"]),
        doi=str(dataset["doi"]),
        license=str(dataset["license"]),
        acquisition_receipt_path=_repository_path(
            repository_root,
            source["acquisition_receipt_path"],
            "acquisition_receipt_path",
        ),
        raw_root_path=_repository_path(
            repository_root, source["raw_root_path"], "raw_root_path"
        ),
        archive_relative_path=archive_relative_path,
        archive_sha256=_validate_sha256(
            str(source["archive_sha256"]), "source.archive_sha256"
        ),
        csv_path=_repository_path(
            repository_root, output["csv_path"], "output.csv_path"
        ),
        metadata_path=_repository_path(
            repository_root, output["metadata_path"], "output.metadata_path"
        ),
        filename_pattern=pattern,
        allowed_sections=allowed_sections,
        allowed_partitions=allowed_partitions,
        require_training_attribute_text=bool(
            parsing["require_training_attribute_text"]
        ),
        forbid_test_attribute_text=bool(parsing["forbid_test_attribute_text"]),
        hash_chunk_bytes=int(hashing["chunk_bytes"]),
        task_page_url=str(semantics["task_page_url"]),
        baseline_repository_url=str(semantics["baseline_repository_url"]),
        semantics_notes=str(semantics["notes"]),
    )


def sha256_file(path: Path, chunk_bytes: int) -> str:
    """Hash one file without interpreting its content."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text_lf(path: Path) -> str:
    """Hash UTF-8 text after canonical cross-platform LF normalization."""

    text = path.read_text(encoding="utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_filename(filename: str, spec: ManifestSpec) -> ParsedFilename:
    """Parse only the official core naming fields and raw attribute suffix."""

    match = re.fullmatch(spec.filename_pattern, filename)
    if match is None:
        raise ValueError(f"Filename does not match the registered pattern: {filename}")
    values = match.groupdict()
    section = values["section"]
    if section not in spec.allowed_sections:
        raise ValueError(f"Filename uses an unregistered section: {filename}")

    attribute = values.get("attribute_text") or ""
    task_role = values["task_role"]
    if task_role == "train":
        if values["condition_label"] != "normal":
            raise ValueError(f"Training filename is not labelled normal: {filename}")
        if spec.require_training_attribute_text and not attribute:
            raise ValueError(f"Training filename lacks attribute text: {filename}")
    elif spec.forbid_test_attribute_text and attribute:
        raise ValueError(f"Test filename unexpectedly has attribute text: {filename}")

    return ParsedFilename(
        section=section,
        domain=values["domain"],
        task_role=task_role,
        condition_label=values["condition_label"],
        filename_index=values["filename_index"],
        attribute_text=attribute or "not_provided",
    )


def _validate_partition(
    partition: str, parsed: ParsedFilename, filename: str
) -> None:
    expected = {
        "train": (None, "train"),
        "source_test": ("source", "test"),
        "target_test": ("target", "test"),
    }
    expected_domain, expected_role = expected[partition]
    if parsed.task_role != expected_role:
        raise ValueError(f"Directory/role mismatch for {filename}")
    if expected_domain is not None and parsed.domain != expected_domain:
        raise ValueError(f"Directory/domain mismatch for {filename}")


def build_manifest_row(
    file_path: Path, spec: ManifestSpec
) -> ManifestRow:
    """Create one row while preserving raw bytes and unsupported semantics."""

    try:
        relative_path = file_path.relative_to(spec.raw_root_path).as_posix()
    except ValueError as error:
        raise ValueError(
            f"File is outside the registered raw root: {file_path}"
        ) from error
    parts = relative_path.split("/")
    if len(parts) != 3:
        raise ValueError(f"Unexpected raw-tree depth: {relative_path}")
    machine_type, partition, filename = parts
    if machine_type != spec.machine_type:
        raise ValueError(f"Unexpected machine-type directory: {relative_path}")
    if partition not in spec.allowed_partitions:
        raise ValueError(f"Unexpected provided partition: {relative_path}")
    if filename != file_path.name:
        raise ValueError(f"Filename/path mismatch: {relative_path}")
    if file_path.is_symlink() or not file_path.is_file():
        raise ValueError(f"Manifest input must be a regular file: {relative_path}")

    parsed = parse_filename(filename, spec)
    _validate_partition(partition, parsed, filename)
    identity_input = f"{spec.dataset_config_id}\0{relative_path}".encode("utf-8")
    file_id = f"mddp-{hashlib.sha256(identity_input).hexdigest()}"
    return ManifestRow(
        file_id=file_id,
        dataset_config_id=spec.dataset_config_id,
        archive_sha256=spec.archive_sha256,
        relative_path=relative_path,
        raw_filename=filename,
        file_size_bytes=file_path.stat().st_size,
        file_sha256=sha256_file(file_path, spec.hash_chunk_bytes),
        machine_type=machine_type,
        section=parsed.section,
        domain=parsed.domain,
        provided_partition=partition,
        task_role=parsed.task_role,
        condition_label=parsed.condition_label,
        filename_index=parsed.filename_index,
        attribute_text=parsed.attribute_text,
        parser_status="parsed_official_core",
        parent_recording_lineage="unknown",
    )


def build_manifest_rows(spec: ManifestSpec) -> tuple[ManifestRow, ...]:
    """Inventory every regular file in deterministic relative-path order."""

    if not spec.raw_root_path.is_dir():
        raise FileNotFoundError(f"Raw root does not exist: {spec.raw_root_path}")
    paths = sorted(
        (path for path in spec.raw_root_path.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(spec.raw_root_path).as_posix(),
    )
    return tuple(build_manifest_row(path, spec) for path in paths)


def _load_acquisition_receipt(spec: ManifestSpec) -> Mapping[str, object]:
    payload = json.loads(spec.acquisition_receipt_path.read_text(encoding="utf-8"))
    if payload.get("evidence_type") != "dataset_acquisition_receipt":
        raise ValueError("Source receipt is not a dataset acquisition receipt")
    archive = payload["archive"]
    if archive["sha256"] != spec.archive_sha256:
        raise ValueError("Configured archive SHA-256 does not match source receipt")
    if archive["relative_path"] != spec.archive_relative_path:
        raise ValueError("Configured archive path does not match source receipt")
    if payload["config_id"] != spec.dataset_config_id:
        raise ValueError("Dataset configuration ID does not match source receipt")
    return payload


def validate_manifest_rows(
    rows: Iterable[ManifestRow], spec: ManifestSpec, receipt: Mapping[str, object]
) -> tuple[ManifestRow, ...]:
    """Reconcile coverage, lineage, ordering, and unique row identity."""

    materialized = tuple(rows)
    extraction = receipt["extraction"]
    expected_count = int(extraction["extracted_file_count"])
    expected_bytes = int(extraction["extracted_total_bytes"])
    if len(materialized) != expected_count:
        raise ValueError(
            f"Manifest row-count mismatch: expected={expected_count}, "
            f"observed={len(materialized)}"
        )
    observed_bytes = sum(row.file_size_bytes for row in materialized)
    if observed_bytes != expected_bytes:
        raise ValueError(
            f"Manifest byte-total mismatch: expected={expected_bytes}, "
            f"observed={observed_bytes}"
        )
    paths = [row.relative_path for row in materialized]
    file_ids = [row.file_id for row in materialized]
    if paths != sorted(paths):
        raise ValueError("Manifest rows are not in deterministic path order")
    if len(paths) != len(set(paths)):
        raise ValueError("Manifest contains duplicate relative paths")
    if len(file_ids) != len(set(file_ids)):
        raise ValueError("Manifest contains duplicate file IDs")
    if any(row.archive_sha256 != spec.archive_sha256 for row in materialized):
        raise ValueError("Manifest row archive lineage is inconsistent")
    return materialized


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def serialize_manifest_csv(rows: Iterable[ManifestRow]) -> str:
    """Return canonical UTF-8 CSV text with LF line endings."""

    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=MANIFEST_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return stream.getvalue()


def _count_summary(rows: Iterable[ManifestRow]) -> list[dict[str, object]]:
    counts = Counter(
        (
            row.provided_partition,
            row.section,
            row.domain,
            row.task_role,
            row.condition_label,
        )
        for row in rows
    )
    return [
        {
            "provided_partition": key[0],
            "section": key[1],
            "domain": key[2],
            "task_role": key[3],
            "condition_label": key[4],
            "file_count": count,
        }
        for key, count in sorted(counts.items())
    ]


def generate_manifest(
    spec: ManifestSpec,
    repository_root: Path,
    config_path: Path,
    created_at_utc: str | None = None,
) -> Mapping[str, object]:
    """Build, reconcile, and atomically publish Day 4 evidence."""

    receipt = _load_acquisition_receipt(spec)
    rows = validate_manifest_rows(build_manifest_rows(spec), spec, receipt)
    csv_text = serialize_manifest_csv(rows)
    _atomic_write_text(spec.csv_path, csv_text)
    csv_sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()

    module_path = Path(__file__).resolve()
    receipt_relative = spec.acquisition_receipt_path.relative_to(
        repository_root
    ).as_posix()
    metadata = {
        "schema_version": 1,
        "evidence_type": "recording_manifest_metadata",
        "manifest_id": spec.manifest_id,
        "created_at_utc": created_at_utc
        or datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "config_id": spec.dataset_config_id,
            "name": spec.dataset_name,
            "machine_type": spec.machine_type,
            "official_record_url": spec.official_record_url,
            "doi": spec.doi,
            "license": spec.license,
        },
        "source": {
            "archive_relative_path": spec.archive_relative_path,
            "archive_size_bytes": receipt["archive"]["size_bytes"],
            "archive_md5": receipt["archive"]["md5"],
            "archive_sha256": spec.archive_sha256,
            "acquisition_receipt_path": receipt_relative,
            "acquisition_receipt_sha256": sha256_text_lf(
                spec.acquisition_receipt_path
            ),
            "acquisition_receipt_hash_normalization": (
                "UTF-8 text with CRLF and CR normalized to LF"
            ),
        },
        "builder": {
            "builder_id": spec.builder_id,
            "config_path": config_path.relative_to(repository_root).as_posix(),
            "config_sha256": sha256_text_lf(config_path),
            "module_path": module_path.relative_to(repository_root).as_posix(),
            "module_sha256": sha256_text_lf(module_path),
            "text_hash_normalization": (
                "UTF-8 text with CRLF and CR normalized to LF"
            ),
            "command": "python scripts/build_manifest.py",
        },
        "manifest": {
            "relative_path": spec.csv_path.relative_to(repository_root).as_posix(),
            "sha256": csv_sha256,
            "encoding": "utf-8",
            "line_ending": "LF",
            "row_count": len(rows),
            "total_file_bytes": sum(row.file_size_bytes for row in rows),
            "columns": list(MANIFEST_COLUMNS),
            "ordering": "relative_path ascending by Unicode code point",
        },
        "observed_summary": _count_summary(rows),
        "parsing": {
            "task_page_url": spec.task_page_url,
            "baseline_repository_url": spec.baseline_repository_url,
            "notes": spec.semantics_notes,
            "filename_pattern": spec.filename_pattern,
        },
        "unknown_or_deferred": [
            "audio readability",
            "sample rate",
            "channel count",
            "frame count and duration",
            "encoding subtype and bit depth",
            "amplitude, RMS, and clipping",
            "parent-recording lineage",
            "exact-duplicate interpretation",
            "experimental split assignment",
        ],
        "scope_guard": {
            "audio_decoded": False,
            "audio_metadata_audited": False,
            "duplicate_groups_assigned": False,
            "split_created": False,
            "preprocessing_performed": False,
            "model_trained": False,
        },
    }
    metadata_text = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(spec.metadata_path, metadata_text)
    return metadata
