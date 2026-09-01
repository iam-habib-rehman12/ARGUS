"""Reproducible DEMAND archive acquisition for the Day 27 gate."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tomllib
from typing import Mapping, Sequence
from uuid import uuid4
from zipfile import ZipFile, ZipInfo
import zlib

from argus.data.acquisition import (
    ArchiveSpec,
    DownloadEvidence,
    ExtractionInventory,
    available_bytes,
    download_archive,
    exclusive_acquisition_lock,
    hash_file,
    inspect_zip,
    require_free_space,
)
from argus.data.noise_source import (
    DemandNoiseSourceSpec,
    NoiseArchiveSpec,
    load_demand_noise_source_spec,
)


@dataclass(frozen=True)
class DemandAcquisitionSpec:
    """Frozen Day 27 multi-archive acquisition contract."""

    repository_root: Path
    config_path: Path
    config_id: str
    source_config_path: Path
    source_config_sha256: str
    source_receipt_path: Path
    source_receipt_sha256: str
    canonical_metadata_sha256: str
    source_spec: DemandNoiseSourceSpec
    transport: str
    chunk_bytes: int
    progress_bytes: int
    segment_bytes: int
    parallel_archive_workers: int
    segment_workers: int
    timeout_seconds: int
    low_speed_seconds: int
    low_speed_bytes_per_second: int
    post_operation_reserve_bytes: int
    user_agent: str
    extraction_root: Path
    receipt_path: Path


@dataclass(frozen=True)
class ExtractedTreeEvidence:
    """Exact identity of one safely extracted archive tree."""

    file_count: int
    total_bytes: int
    tree_sha256: str
    files: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class ArchiveAcquisitionEvidence:
    """Acquisition, archive and extraction evidence for one official object."""

    name: str
    archive_relative_path: str
    extraction_relative_path: str
    expected_size_bytes: int
    expected_md5: str
    observed_size_bytes: int
    observed_md5: str
    observed_sha256: str
    archive_reused: bool
    extraction_reused: bool
    download: Mapping[str, object]
    inventory: Mapping[str, object]
    extracted_tree: Mapping[str, object]


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _inside_repository(path: Path, repository_root: Path, name: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} must remain inside the repository") from error
    return resolved


def _relative(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _table(payload: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid [{name}] table")
    return value


def _require_exact(
    observed: Mapping[str, object], expected: Mapping[str, object], name: str
) -> None:
    if dict(observed) != dict(expected):
        raise ValueError(f"{name} does not match the frozen Day 27 contract")


def load_demand_acquisition_spec(
    config_path: Path, repository_root: Path
) -> DemandAcquisitionSpec:
    """Load the strict acquisition contract and hash-check Day 26 inputs."""

    root = repository_root.resolve()
    config = _inside_repository(config_path, root, "configuration path")
    with config.open("rb") as stream:
        payload = tomllib.load(stream)
    if set(payload) != {
        "schema_version",
        "config_id",
        "evidence_type",
        "source",
        "acquisition",
        "extraction",
        "output",
        "scope",
    }:
        raise ValueError("Unexpected Day 27 configuration fields")
    if payload.get("schema_version") != 1:
        raise ValueError("Day 27 schema_version must be 1")
    if payload.get("config_id") != "demand-noise-acquisition-v1":
        raise ValueError("Unexpected Day 27 config_id")
    if payload.get("evidence_type") != "environmental_noise_archive_acquisition":
        raise ValueError("Unexpected Day 27 evidence_type")

    source = _table(payload, "source")
    _require_exact(
        source,
        {
            "governance_config_path": "configs/data/demand_noise_source_v1.toml",
            "governance_config_sha256": "07969e7a7b00ee638c96d4d68a72c843388d33fcdd42c1cbfba66b16fc6c01a8",
            "governance_receipt_path": "data/manifests/demand_noise_source_verification_v1.json",
            "governance_receipt_sha256": "42b99cc1529cbcf5b3b96b13a1cd4039b76dbb8379168ffd3592261ed3f3f3e8",
            "required_governance_run_status": "accepted_committed_builder_rerun",
            "canonical_verified_metadata_sha256": "0cb4bccfeeea9596dd22f66a87e2a170670e7e2468fa36878b5bd20c073d4b43",
        },
        "source",
    )
    acquisition = _table(payload, "acquisition")
    _require_exact(
        acquisition,
        {
            "transport": "curl",
            "selected_archive_count": 17,
            "selected_archive_total_bytes": 1767129401,
            "chunk_bytes": 8388608,
            "progress_bytes": 67108864,
            "segment_bytes": 8388608,
            "parallel_archive_workers": 4,
            "segment_workers": 1,
            "timeout_seconds": 120,
            "low_speed_seconds": 60,
            "low_speed_bytes_per_second": 1024,
            "post_operation_reserve_bytes": 5368709120,
            "user_agent": "Argus-FYP/0.1 DEMAND-acquisition",
        },
        "acquisition",
    )
    extraction = _table(payload, "extraction")
    _require_exact(
        extraction,
        {
            "root": "data/raw/noise/demand/extracted",
            "verify_zip_paths": True,
            "verify_zip_crc": True,
            "verify_extracted_tree_crc": True,
            "verify_extracted_tree_sha256": True,
            "overwrite_existing": False,
        },
        "extraction",
    )
    output = _table(payload, "output")
    _require_exact(
        output,
        {"receipt_path": "data/manifests/demand_noise_acquisition_v1.json"},
        "output",
    )
    scope = _table(payload, "scope")
    _require_exact(
        scope,
        {
            "download_archives": True,
            "verify_published_md5": True,
            "calculate_local_sha256": True,
            "extract_archives": True,
            "decode_audio": False,
            "select_audio_channel": False,
            "create_admitted_noise_manifest": False,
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
        },
        "scope",
    )

    source_config_path = _inside_repository(
        root / str(source["governance_config_path"]), root, "source config path"
    )
    source_receipt_path = _inside_repository(
        root / str(source["governance_receipt_path"]), root, "source receipt path"
    )
    if _sha256_file(source_config_path) != source["governance_config_sha256"]:
        raise ValueError("Accepted Day 26 source configuration SHA-256 mismatch")
    if _sha256_file(source_receipt_path) != source["governance_receipt_sha256"]:
        raise ValueError("Accepted Day 26 source receipt SHA-256 mismatch")
    source_spec = load_demand_noise_source_spec(source_config_path, root)
    source_receipt = json.loads(source_receipt_path.read_text(encoding="utf-8"))
    if source_receipt.get("run_status") != source["required_governance_run_status"]:
        raise ValueError("Day 26 source receipt is not accepted")
    if (
        source_receipt.get("official_source", {}).get(
            "canonical_verified_metadata_sha256"
        )
        != source["canonical_verified_metadata_sha256"]
    ):
        raise ValueError("Day 26 canonical official-metadata identity mismatch")
    selection = source_receipt.get("selection", {})
    if selection.get("selected_archive_count") != acquisition["selected_archive_count"]:
        raise ValueError("Day 26/27 selected archive counts do not reconcile")
    if (
        selection.get("selected_archive_total_bytes")
        != acquisition["selected_archive_total_bytes"]
    ):
        raise ValueError("Day 26/27 selected archive bytes do not reconcile")
    if source_receipt.get("scope_guard", {}).get("noise_archives_downloaded"):
        raise ValueError("Day 26 source receipt improperly claims archive acquisition")

    extraction_root = _inside_repository(
        root / str(extraction["root"]), root, "extraction root"
    )
    receipt_path = _inside_repository(
        root / str(output["receipt_path"]), root, "receipt path"
    )
    return DemandAcquisitionSpec(
        repository_root=root,
        config_path=config,
        config_id=str(payload["config_id"]),
        source_config_path=source_config_path,
        source_config_sha256=str(source["governance_config_sha256"]),
        source_receipt_path=source_receipt_path,
        source_receipt_sha256=str(source["governance_receipt_sha256"]),
        canonical_metadata_sha256=str(source["canonical_verified_metadata_sha256"]),
        source_spec=source_spec,
        transport=str(acquisition["transport"]),
        chunk_bytes=int(acquisition["chunk_bytes"]),
        progress_bytes=int(acquisition["progress_bytes"]),
        segment_bytes=int(acquisition["segment_bytes"]),
        parallel_archive_workers=int(acquisition["parallel_archive_workers"]),
        segment_workers=int(acquisition["segment_workers"]),
        timeout_seconds=int(acquisition["timeout_seconds"]),
        low_speed_seconds=int(acquisition["low_speed_seconds"]),
        low_speed_bytes_per_second=int(acquisition["low_speed_bytes_per_second"]),
        post_operation_reserve_bytes=int(
            acquisition["post_operation_reserve_bytes"]
        ),
        user_agent=str(acquisition["user_agent"]),
        extraction_root=extraction_root,
        receipt_path=receipt_path,
    )


def archive_runtime_spec(
    spec: DemandAcquisitionSpec, archive: NoiseArchiveSpec
) -> ArchiveSpec:
    """Compose one existing acquisition runtime without duplicating identity."""

    extraction_name = archive.name.removesuffix(".zip")
    return ArchiveSpec(
        config_id=spec.config_id,
        dataset_name=spec.source_spec.dataset_name,
        machine_type="environmental_noise",
        official_record_url=spec.source_spec.official_record_url,
        doi=spec.source_spec.doi,
        license=(
            "CC-BY-SA-3.0 conservative project basis; official conflict retained"
        ),
        archive_name=archive.name,
        archive_source_record_url=spec.source_spec.official_record_url,
        url=archive.url,
        expected_size_bytes=archive.published_size_bytes,
        expected_md5=archive.expected_checksum,
        archive_path=archive.local_path,
        extraction_path=spec.extraction_root / extraction_name,
        receipt_path=spec.receipt_path,
        transport=spec.transport,
        chunk_bytes=spec.chunk_bytes,
        progress_bytes=spec.progress_bytes,
        segment_bytes=spec.segment_bytes,
        parallel_workers=spec.segment_workers,
        timeout_seconds=spec.timeout_seconds,
        low_speed_seconds=spec.low_speed_seconds,
        low_speed_bytes_per_second=spec.low_speed_bytes_per_second,
        minimum_free_bytes=spec.post_operation_reserve_bytes,
        user_agent=spec.user_agent,
    )


def extract_inspected_archive_safely(
    archive_path: Path,
    extraction_path: Path,
    infos: Sequence[ZipInfo],
    inventory: ExtractionInventory,
    reserve_bytes: int,
) -> bool:
    """Atomically extract an already path/CRC-validated archive."""

    if extraction_path.exists():
        return False
    staging = extraction_path.with_name(extraction_path.name + ".extracting")
    if staging.exists():
        raise FileExistsError(
            f"Stale DEMAND extraction staging directory requires review: {staging}"
        )
    require_free_space(
        extraction_path.parent,
        inventory.total_uncompressed_bytes + reserve_bytes,
        f"safe extraction of {archive_path.name}",
    )
    staging.mkdir(parents=True)
    try:
        with ZipFile(archive_path) as archive:
            for info in infos:
                archive.extract(info, staging)
        extracted = tuple(path for path in staging.rglob("*") if path.is_file())
        observed_bytes = sum(path.stat().st_size for path in extracted)
        if len(extracted) != inventory.archive_file_count:
            raise ValueError("Extracted DEMAND file count does not reconcile")
        if observed_bytes != inventory.total_uncompressed_bytes:
            raise ValueError("Extracted DEMAND byte total does not reconcile")
        extraction_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, extraction_path)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return True


def _hash_file_crc_sha256(path: Path, chunk_bytes: int) -> tuple[int, int, str]:
    size = 0
    crc = 0
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            size += len(chunk)
            crc = zlib.crc32(chunk, crc)
            sha256.update(chunk)
    return size, crc & 0xFFFFFFFF, sha256.hexdigest()


def verify_extracted_tree(
    extraction_path: Path, infos: Sequence[ZipInfo], chunk_bytes: int
) -> ExtractedTreeEvidence:
    """Reconcile every extracted byte with ZIP size/CRC and fingerprint it."""

    if not extraction_path.is_dir():
        raise FileNotFoundError(f"Missing DEMAND extraction tree: {extraction_path}")
    expected_infos = tuple(info for info in infos if not info.is_dir())
    expected_paths = {
        PurePosixPath(info.filename.replace("\\", "/")).as_posix(): info
        for info in expected_infos
    }
    actual_files = tuple(
        sorted(path for path in extraction_path.rglob("*") if path.is_file())
    )
    actual_paths = {
        path.relative_to(extraction_path).as_posix(): path for path in actual_files
    }
    if set(actual_paths) != set(expected_paths):
        raise ValueError("Extracted DEMAND paths do not match the ZIP inventory")

    rows: list[Mapping[str, object]] = []
    for relative_path in sorted(expected_paths):
        path = actual_paths[relative_path]
        if path.is_symlink():
            raise ValueError("Symbolic links are not permitted in extracted DEMAND data")
        size, crc, sha256 = _hash_file_crc_sha256(path, chunk_bytes)
        info = expected_paths[relative_path]
        if size != info.file_size:
            raise ValueError(f"Extracted size mismatch: {relative_path}")
        if crc != info.CRC:
            raise ValueError(f"Extracted CRC mismatch: {relative_path}")
        rows.append(
            {
                "relative_path": relative_path,
                "size_bytes": size,
                "crc32": f"{crc:08x}",
                "sha256": sha256,
            }
        )
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return ExtractedTreeEvidence(
        file_count=len(rows),
        total_bytes=sum(int(row["size_bytes"]) for row in rows),
        tree_sha256=hashlib.sha256(canonical).hexdigest(),
        files=tuple(rows),
    )


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/data/noise_acquisition.py",
        "src/argus/data/acquisition.py",
        "scripts/acquire_noise_archives.py",
        "configs/data/demand_noise_acquisition_v1.toml",
        "docs/noise_acquisition_protocol.md",
    )
    contained = all(
        subprocess.run(
            ["git", "cat-file", "-e", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        ).returncode
        == 0
        for path in builder_paths
    )
    match = contained and all(
        subprocess.run(
            ["git", "diff", "--quiet", commit, "--", path],
            cwd=repository_root,
            check=False,
        ).returncode
        == 0
        for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty_paths = sorted(
        line[3:].split(" -> ")[-1] for line in status if len(line) >= 4
    )
    expected = set(builder_paths) | {
        "README.md",
        "THIRD_PARTY_DATA.md",
        "configs/README.md",
        "data/manifests/demand_noise_acquisition_v1.json",
        "docs/data_card.md",
        "docs/day27_review.md",
        "docs/decision_log.md",
        "docs/definition_of_done.md",
        "docs/issue_tracker.md",
        "docs/noise_source_registry.md",
        "project/issues.json",
        "scripts/README.md",
        "tests/data/test_noise_acquisition.py",
        "tests/test_repository_smoke.py",
    }
    unexpected = [
        path for path in dirty_paths if path != "LICENSE" and path not in expected
    ]
    builder_hashes: dict[str, str] = {}
    for path in builder_paths:
        blob = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if match and blob.returncode == 0:
            builder_hashes[path] = hashlib.sha256(blob.stdout).hexdigest()
        elif (repository_root / path).exists():
            builder_hashes[path] = _sha256_file(repository_root / path)
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day27_builders": contained,
        "day27_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": [
            path for path in dirty_paths if path == "LICENSE"
        ],
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": builder_hashes,
    }


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire_demand_archives(spec: DemandAcquisitionSpec) -> Mapping[str, object]:
    """Acquire, verify, safely extract and receipt all governed archives."""

    archive_specs = tuple(
        archive_runtime_spec(spec, archive) for archive in spec.source_spec.archives
    )
    expected_total = sum(item.expected_size_bytes for item in archive_specs)
    if len(archive_specs) != 17 or expected_total != 1767129401:
        raise ValueError("Runtime DEMAND archive selection drifted from Day 26")
    free_before = available_bytes(spec.repository_root)
    require_free_space(
        spec.repository_root,
        expected_total + spec.post_operation_reserve_bytes,
        "complete DEMAND archive acquisition",
    )

    inspected_by_index: dict[
        int,
        tuple[
            ArchiveSpec,
            bool,
            DownloadEvidence,
            object,
            tuple[ZipInfo, ...],
            ExtractionInventory,
        ]
    ] = {}

    def acquire_one(
        index: int, runtime: ArchiveSpec
    ) -> tuple[
        ArchiveSpec,
        bool,
        DownloadEvidence,
        object,
        tuple[ZipInfo, ...],
        ExtractionInventory,
    ]:
        print(f"[{index:02d}/17] acquiring {runtime.archive_name}", flush=True)
        archive_reused = runtime.archive_path.exists()
        with exclusive_acquisition_lock(runtime.archive_path):
            download = download_archive(runtime, transport=spec.transport)
            checksums = hash_file(runtime.archive_path, spec.chunk_bytes)
            if checksums.size_bytes != runtime.expected_size_bytes:
                raise ValueError(f"Published size mismatch: {runtime.archive_name}")
            if checksums.md5 != runtime.expected_md5:
                raise ValueError(f"Published MD5 mismatch: {runtime.archive_name}")
            infos, inventory = inspect_zip(runtime.archive_path)
        print(
            f"[{index:02d}/17] verified MD5 and local SHA-256; "
            f"{inventory.archive_file_count} ZIP files",
            flush=True,
        )
        return runtime, archive_reused, download, checksums, infos, inventory

    with ThreadPoolExecutor(
        max_workers=spec.parallel_archive_workers
    ) as executor:
        futures = {
            executor.submit(acquire_one, index, runtime): index
            for index, runtime in enumerate(archive_specs, start=1)
        }
        for future in as_completed(futures):
            index = futures[future]
            inspected_by_index[index] = future.result()
    inspected = [inspected_by_index[index] for index in sorted(inspected_by_index)]

    total_uncompressed = sum(
        item[5].total_uncompressed_bytes for item in inspected
    )
    free_before_extraction = available_bytes(spec.extraction_root.parent)
    require_free_space(
        spec.extraction_root.parent,
        total_uncompressed + spec.post_operation_reserve_bytes,
        "complete DEMAND safe extraction",
    )

    evidence: list[ArchiveAcquisitionEvidence] = []
    suffix_counts: Counter[str] = Counter()
    for index, (
        runtime,
        archive_reused,
        download,
        checksums,
        infos,
        inventory,
    ) in enumerate(inspected, start=1):
        extraction_reused = runtime.extraction_path.exists()
        extracted_now = extract_inspected_archive_safely(
            runtime.archive_path,
            runtime.extraction_path,
            infos,
            inventory,
            spec.post_operation_reserve_bytes,
        )
        if extracted_now == extraction_reused:
            raise AssertionError("Extraction reuse state is inconsistent")
        tree = verify_extracted_tree(
            runtime.extraction_path, infos, spec.chunk_bytes
        )
        suffix_counts.update(inventory.suffix_counts)
        evidence.append(
            ArchiveAcquisitionEvidence(
                name=runtime.archive_name,
                archive_relative_path=_relative(
                    runtime.archive_path, spec.repository_root
                ),
                extraction_relative_path=_relative(
                    runtime.extraction_path, spec.repository_root
                ),
                expected_size_bytes=runtime.expected_size_bytes,
                expected_md5=runtime.expected_md5,
                observed_size_bytes=checksums.size_bytes,
                observed_md5=checksums.md5,
                observed_sha256=checksums.sha256,
                archive_reused=archive_reused,
                extraction_reused=extraction_reused,
                download=asdict(download),
                inventory={
                    **asdict(inventory),
                    "extracted_file_count": tree.file_count,
                    "extracted_total_bytes": tree.total_bytes,
                },
                extracted_tree=asdict(tree),
            )
        )
        print(
            f"[{index:02d}/17] extraction tree verified: "
            f"{tree.file_count} files, {tree.total_bytes} bytes",
            flush=True,
        )

    free_after = available_bytes(spec.repository_root)
    archive_rows = [asdict(item) for item in evidence]
    aggregate_tree_material = [
        {
            "archive": item.name,
            "tree_sha256": item.extracted_tree["tree_sha256"],
        }
        for item in evidence
    ]
    aggregate_tree_sha256 = hashlib.sha256(
        json.dumps(
            aggregate_tree_material, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    builder = _git_builder_state(spec.repository_root)
    all_checks = (
        len(evidence) == 17
        and sum(item.observed_size_bytes for item in evidence) == expected_total
        and all(item.observed_md5 == item.expected_md5 for item in evidence)
        and sum(item.extracted_tree["total_bytes"] for item in evidence)
        == total_uncompressed
    )
    report: Mapping[str, object] = {
        "schema_version": 1,
        "evidence_type": "environmental_noise_archive_acquisition",
        "config_id": spec.config_id,
        "date": "2026-09-01",
        "question": (
            "Can all governed DEMAND 16 kHz archives be acquired and safely "
            "published without admitting audio to an experiment?"
        ),
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"] and all_checks
            else "complete_precommit_archive_acquisition"
        ),
        "configuration": {
            "path": _relative(spec.config_path, spec.repository_root),
            "sha256": _sha256_file(spec.config_path),
        },
        "frozen_source": {
            "governance_config_path": _relative(
                spec.source_config_path, spec.repository_root
            ),
            "governance_config_sha256": spec.source_config_sha256,
            "governance_receipt_path": _relative(
                spec.source_receipt_path, spec.repository_root
            ),
            "governance_receipt_sha256": spec.source_receipt_sha256,
            "canonical_verified_metadata_sha256": spec.canonical_metadata_sha256,
            "selection_rule": (
                "all_current_official_api_file_keys_matching__16k_zip"
            ),
        },
        "acquisition": {
            "transport": spec.transport,
            "archive_count": len(evidence),
            "expected_compressed_bytes": expected_total,
            "observed_compressed_bytes": sum(
                item.observed_size_bytes for item in evidence
            ),
            "downloaded_now_count": sum(
                not item.archive_reused for item in evidence
            ),
            "reused_archive_count": sum(item.archive_reused for item in evidence),
            "post_operation_reserve_bytes": spec.post_operation_reserve_bytes,
        },
        "extraction": {
            "archive_count": len(evidence),
            "archive_member_count": sum(
                int(item.inventory["archive_member_count"]) for item in evidence
            ),
            "file_count": sum(
                int(item.extracted_tree["file_count"]) for item in evidence
            ),
            "total_uncompressed_bytes": total_uncompressed,
            "extracted_now_count": sum(
                not item.extraction_reused for item in evidence
            ),
            "reused_extraction_count": sum(
                item.extraction_reused for item in evidence
            ),
            "suffix_counts": dict(sorted(suffix_counts.items())),
            "aggregate_tree_sha256": aggregate_tree_sha256,
        },
        "archives": archive_rows,
        "storage": {
            "free_bytes_before": free_before,
            "free_bytes_before_extraction": free_before_extraction,
            "free_bytes_after": free_after,
        },
        "acceptance": {
            "all_checks_passed": all_checks,
            "accepted_day26_inputs_exact": True,
            "selected_archive_count_exact": len(evidence) == 17,
            "published_sizes_exact": all(
                item.observed_size_bytes == item.expected_size_bytes
                for item in evidence
            ),
            "published_md5_values_exact": all(
                item.observed_md5 == item.expected_md5 for item in evidence
            ),
            "local_sha256_values_recorded": all(
                len(item.observed_sha256) == 64 for item in evidence
            ),
            "zip_paths_and_crc_verified": True,
            "extracted_trees_exact": all(
                len(str(item.extracted_tree["tree_sha256"])) == 64
                for item in evidence
            ),
        },
        "builder": builder,
        "scope_guard": {
            "noise_archives_acquired": True,
            "archives_extracted": True,
            "archive_checksums_verified": True,
            "extracted_tree_bytes_verified": True,
            "documentation_downloaded": False,
            "audio_decoded": False,
            "audio_properties_audited": False,
            "audio_channel_selected": False,
            "admitted_noise_manifest_created": False,
            "augmentation_role_assigned": False,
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
        "conclusion": (
            "All 17 governed DEMAND archives passed published identity, safe "
            "ZIP and extracted-tree verification. The audio remains unaudited "
            "and is not admitted to augmentation or any experiment."
        ),
    }
    _atomic_write_json(spec.receipt_path, report)
    return report
