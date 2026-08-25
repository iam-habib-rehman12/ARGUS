"""Official DEMAND metadata verification for the Day 26 noise-source gate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Mapping, Sequence
from uuid import uuid4


RECORD_ID = 1227121
EXPECTED_CREATORS = (
    "Thiemann, Joachim",
    "Ito, Nobutaka",
    "Vincent, Emmanuel",
)


@dataclass(frozen=True)
class NoiseArchiveSpec:
    """One official archive object selected for future acquisition."""

    name: str
    published_size_bytes: int
    expected_checksum: str
    url: str
    local_path: Path


@dataclass(frozen=True)
class DemandNoiseSourceSpec:
    """Reviewed official-source metadata and selection contract."""

    repository_root: Path
    config_path: Path
    config_id: str
    dataset_name: str
    official_record_url: str
    official_api_url: str
    doi: str
    concept_doi: str
    version: str
    publication_date: str
    creators: tuple[str, ...]
    description_recording_count: int
    description_channel_count: int
    description_rates_hz: tuple[int, ...]
    api_file_count: int
    api_total_bytes: int
    prose_license_spdx: str
    api_license_id: str
    project_compliance_basis: str
    selection_regex: str
    selected_archive_count: int
    selected_archive_total_bytes: int
    noise_role: str
    documentation_name: str
    documentation_size: int
    documentation_md5: str
    documentation_url: str
    archives: tuple[NoiseArchiveSpec, ...]
    report_path: Path


def _inside_repository(path: Path, repository_root: Path, name: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} must remain inside the repository") from error
    return resolved


def _table(payload: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid [{name}] table")
    return value


def _require_exact(
    observed: Mapping[str, object], expected: Mapping[str, object], name: str
) -> None:
    if dict(observed) != dict(expected):
        raise ValueError(f"{name} does not match the reviewed Day 26 contract")


def load_demand_noise_source_spec(
    config_path: Path, repository_root: Path
) -> DemandNoiseSourceSpec:
    """Load and validate the complete prospective source-selection contract."""

    root = repository_root.resolve()
    config = _inside_repository(config_path, root, "configuration path")
    with config.open("rb") as stream:
        payload = tomllib.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("Day 26 schema_version must be 1")
    if payload.get("config_id") != "demand-noise-source-verification-v1":
        raise ValueError("Unexpected Day 26 config_id")
    if payload.get("evidence_type") != "official_noise_source_metadata_verification":
        raise ValueError("Unexpected Day 26 evidence_type")

    record = _table(payload, "record")
    _require_exact(
        record,
        {
            "dataset_name": "DEMAND: a collection of multi-channel recordings of acoustic noise in diverse environments",
            "short_name": "DEMAND",
            "official_record_url": "https://zenodo.org/records/1227121",
            "official_api_url": "https://zenodo.org/api/records/1227121",
            "doi": "10.5281/zenodo.1227121",
            "concept_doi": "10.5281/zenodo.1227120",
            "zenodo_record_id": 1227121,
            "version": "1.0",
            "publication_date": "2013-06-09",
            "creators": list(EXPECTED_CREATORS),
            "official_description_recording_count": 15,
            "official_description_channel_count": 16,
            "official_description_rates_hz": [16000, 48000],
            "api_file_count": 37,
            "api_total_bytes": 7363293564,
        },
        "record",
    )
    license_table = _table(payload, "license")
    _require_exact(
        license_table,
        {
            "record_prose_name": "Creative Commons Attribution-ShareAlike 3.0 Unported",
            "record_prose_spdx": "CC-BY-SA-3.0",
            "record_prose_url": "https://creativecommons.org/licenses/by-sa/3.0/",
            "api_metadata_id": "cc-by-4.0",
            "status": "official_record_conflict_retained",
            "project_compliance_basis": "CC-BY-SA-3.0",
            "redistribution_authorized": False,
        },
        "license",
    )
    selection = _table(payload, "selection")
    _require_exact(
        selection,
        {
            "rule": "all_current_official_api_file_keys_matching__16k_zip",
            "filename_regex": "_16k\\.zip$",
            "selected_archive_count": 17,
            "selected_archive_total_bytes": 1767129401,
            "noise_role": "augmentation_noise_train_only",
            "actual_audio_properties": "unknown_until_acquisition_audit",
            "channel_policy": "unselected_until_acquisition_audit",
        },
        "selection",
    )
    documentation = _table(payload, "documentation")
    _require_exact(
        documentation,
        {
            "name": "DEMAND.pdf",
            "published_size_bytes": 87837,
            "checksum_algorithm": "md5",
            "expected_checksum": "a513afe131e08cdacf7c1854b174d5ab",
            "url": "https://zenodo.org/api/records/1227121/files/DEMAND.pdf/content",
            "downloaded": False,
        },
        "documentation",
    )
    scope = _table(payload, "scope")
    _require_exact(
        scope,
        {
            "query_official_metadata": True,
            "download_documentation": False,
            "download_noise_archives": False,
            "extract_archives": False,
            "decode_audio": False,
            "select_audio_channel": False,
            "create_noise_manifest": False,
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
    output = _table(payload, "output")
    if set(output) != {"report_path"}:
        raise ValueError("Unexpected Day 26 output fields")
    report_path = _inside_repository(
        root / str(output["report_path"]), root, "report path"
    )
    if report_path != (root / "data/manifests/demand_noise_source_verification_v1.json"):
        raise ValueError("Unexpected Day 26 report path")

    archive_payload = payload.get("archives")
    if not isinstance(archive_payload, list):
        raise ValueError("Day 26 requires [[archives]] entries")
    archives = []
    seen_names: set[str] = set()
    seen_paths: set[Path] = set()
    for entry in archive_payload:
        if not isinstance(entry, dict) or set(entry) != {
            "name",
            "published_size_bytes",
            "checksum_algorithm",
            "expected_checksum",
            "url",
            "local_path",
        }:
            raise ValueError("Invalid Day 26 archive entry")
        name = str(entry["name"])
        if not re.search(str(selection["filename_regex"]), name):
            raise ValueError(f"Selected archive is not a 16 kHz ZIP: {name}")
        if entry["checksum_algorithm"] != "md5":
            raise ValueError("DEMAND archive checksum algorithm must be md5")
        checksum = str(entry["expected_checksum"])
        if not re.fullmatch(r"[0-9a-f]{32}", checksum):
            raise ValueError(f"Invalid published MD5 for {name}")
        expected_url = f"https://zenodo.org/api/records/1227121/files/{name}/content"
        if entry["url"] != expected_url:
            raise ValueError(f"Unexpected official content URL for {name}")
        local_path = _inside_repository(root / str(entry["local_path"]), root, "archive path")
        expected_local = (root / f"data/raw/noise/demand/archives/{name}").resolve()
        if local_path != expected_local:
            raise ValueError(f"Unexpected local archive path for {name}")
        if name in seen_names or local_path in seen_paths:
            raise ValueError("Duplicate DEMAND archive name or local path")
        seen_names.add(name)
        seen_paths.add(local_path)
        archives.append(
            NoiseArchiveSpec(
                name=name,
                published_size_bytes=int(entry["published_size_bytes"]),
                expected_checksum=checksum,
                url=expected_url,
                local_path=local_path,
            )
        )
    archives.sort(key=lambda item: item.name)
    if len(archives) != int(selection["selected_archive_count"]):
        raise ValueError("Selected DEMAND archive count does not reconcile")
    if sum(item.published_size_bytes for item in archives) != int(
        selection["selected_archive_total_bytes"]
    ):
        raise ValueError("Selected DEMAND archive byte total does not reconcile")

    return DemandNoiseSourceSpec(
        repository_root=root,
        config_path=config,
        config_id=str(payload["config_id"]),
        dataset_name=str(record["dataset_name"]),
        official_record_url=str(record["official_record_url"]),
        official_api_url=str(record["official_api_url"]),
        doi=str(record["doi"]),
        concept_doi=str(record["concept_doi"]),
        version=str(record["version"]),
        publication_date=str(record["publication_date"]),
        creators=tuple(str(value) for value in record["creators"]),
        description_recording_count=int(record["official_description_recording_count"]),
        description_channel_count=int(record["official_description_channel_count"]),
        description_rates_hz=tuple(int(value) for value in record["official_description_rates_hz"]),
        api_file_count=int(record["api_file_count"]),
        api_total_bytes=int(record["api_total_bytes"]),
        prose_license_spdx=str(license_table["record_prose_spdx"]),
        api_license_id=str(license_table["api_metadata_id"]),
        project_compliance_basis=str(license_table["project_compliance_basis"]),
        selection_regex=str(selection["filename_regex"]),
        selected_archive_count=int(selection["selected_archive_count"]),
        selected_archive_total_bytes=int(selection["selected_archive_total_bytes"]),
        noise_role=str(selection["noise_role"]),
        documentation_name=str(documentation["name"]),
        documentation_size=int(documentation["published_size_bytes"]),
        documentation_md5=str(documentation["expected_checksum"]),
        documentation_url=str(documentation["url"]),
        archives=tuple(archives),
        report_path=report_path,
    )


def fetch_official_record(api_url: str, timeout_seconds: int = 60) -> Mapping[str, object]:
    """Fetch the exact official JSON API using curl with TLS verification enabled."""

    process = subprocess.run(
        [
            "curl.exe",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--max-time",
            str(timeout_seconds),
            "--header",
            "Accept: application/json",
            api_url,
        ],
        check=True,
        capture_output=True,
    )
    payload = json.loads(process.stdout.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Official Zenodo response must be a JSON object")
    return payload


def _file_rows(payload: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    files = payload.get("files")
    if not isinstance(files, list) or not all(isinstance(row, dict) for row in files):
        raise ValueError("Official Zenodo response has no valid files list")
    return tuple(files)


def verify_official_record(
    spec: DemandNoiseSourceSpec, payload: Mapping[str, object]
) -> Mapping[str, object]:
    """Fail closed unless the current official record matches the reviewed snapshot."""

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Official Zenodo response has no metadata object")
    creators = metadata.get("creators")
    if not isinstance(creators, list):
        raise ValueError("Official Zenodo response has no creator list")
    creator_names = tuple(
        str(row.get("name")) for row in creators if isinstance(row, dict)
    )
    expected_record = {
        "id": RECORD_ID,
        "doi": spec.doi,
        "conceptdoi": spec.concept_doi,
        "title": spec.dataset_name,
        "version": spec.version,
        "publication_date": spec.publication_date,
        "creators": spec.creators,
    }
    observed_record = {
        "id": payload.get("id"),
        "doi": payload.get("doi"),
        "conceptdoi": payload.get("conceptdoi"),
        "title": metadata.get("title"),
        "version": metadata.get("version"),
        "publication_date": metadata.get("publication_date"),
        "creators": creator_names,
    }
    if observed_record != expected_record:
        raise ValueError("Official DEMAND record identity drifted")
    description = metadata.get("description")
    if not isinstance(description, str):
        raise ValueError("Official DEMAND description is missing")
    required_description_fragments = (
        "This version provides 15 recordings",
        "16-channel environmental noise recordings",
        "both 48 kHz and 16 kHz sampling rates",
        "Creative Commons Attribution-ShareAlike 3.0 Unported License",
    )
    if any(fragment not in description for fragment in required_description_fragments):
        raise ValueError("Official DEMAND description facts or licence prose drifted")
    license_value = metadata.get("license")
    if not isinstance(license_value, dict) or license_value.get("id") != spec.api_license_id:
        raise ValueError("Official DEMAND API licence metadata drifted")

    files = _file_rows(payload)
    if len(files) != spec.api_file_count:
        raise ValueError("Official DEMAND API file count drifted")
    observed_total = sum(int(row.get("size", -1)) for row in files)
    if observed_total != spec.api_total_bytes:
        raise ValueError("Official DEMAND API total bytes drifted")
    by_name = {str(row.get("key")): row for row in files}
    if len(by_name) != len(files):
        raise ValueError("Official DEMAND API contains duplicate file keys")
    documentation = by_name.get(spec.documentation_name)
    if documentation is None:
        raise ValueError("Official DEMAND documentation object is missing")
    doc_link = documentation.get("links")
    if not isinstance(doc_link, dict):
        raise ValueError("Official DEMAND documentation link is missing")
    if (
        int(documentation.get("size", -1)) != spec.documentation_size
        or documentation.get("checksum") != f"md5:{spec.documentation_md5}"
        or doc_link.get("self") != spec.documentation_url
    ):
        raise ValueError("Official DEMAND documentation identity drifted")

    matching_names = sorted(
        name for name in by_name if re.search(spec.selection_regex, name)
    )
    selected_names = [archive.name for archive in spec.archives]
    if matching_names != selected_names:
        raise ValueError("Configuration does not contain all and only official 16 kHz archives")
    archive_rows = []
    for archive in spec.archives:
        observed = by_name[archive.name]
        links = observed.get("links")
        if not isinstance(links, dict):
            raise ValueError(f"Official content link is missing for {archive.name}")
        expected = {
            "name": archive.name,
            "published_size_bytes": archive.published_size_bytes,
            "checksum_algorithm": "md5",
            "expected_checksum": archive.expected_checksum,
            "url": archive.url,
        }
        actual = {
            "name": observed.get("key"),
            "published_size_bytes": int(observed.get("size", -1)),
            "checksum_algorithm": str(observed.get("checksum", "")).split(":", 1)[0],
            "expected_checksum": str(observed.get("checksum", "")).split(":", 1)[-1],
            "url": links.get("self"),
        }
        if actual != expected:
            raise ValueError(f"Official archive identity drifted for {archive.name}")
        archive_rows.append(expected)
    selected_total = sum(row["published_size_bytes"] for row in archive_rows)
    if len(archive_rows) != spec.selected_archive_count:
        raise ValueError("Verified selected archive count does not reconcile")
    if selected_total != spec.selected_archive_total_bytes:
        raise ValueError("Verified selected archive bytes do not reconcile")

    canonical = {
        "record": observed_record,
        "official_description": {
            "recording_count": spec.description_recording_count,
            "channel_count": spec.description_channel_count,
            "sampling_rates_hz": list(spec.description_rates_hz),
        },
        "license": {
            "record_prose_spdx": spec.prose_license_spdx,
            "api_metadata_id": spec.api_license_id,
            "conflict_status": "official_record_conflict_retained",
        },
        "api_inventory": {
            "file_count": len(files),
            "total_bytes": observed_total,
        },
        "documentation": {
            "name": spec.documentation_name,
            "published_size_bytes": spec.documentation_size,
            "checksum_algorithm": "md5",
            "expected_checksum": spec.documentation_md5,
            "url": spec.documentation_url,
        },
        "selected_archives": archive_rows,
    }
    canonical_bytes = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return {
        "canonical": canonical,
        "canonical_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        "selected_archive_count": len(archive_rows),
        "selected_archive_total_bytes": selected_total,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/data/noise_source.py",
        "scripts/verify_noise_source.py",
        "configs/data/demand_noise_source_v1.toml",
        "docs/noise_source_governance_protocol.md",
        "docs/noise_source_registry.md",
        "THIRD_PARTY_DATA.md",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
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
    preserved = [path for path in dirty_paths if path == "LICENSE"]
    expected_day26 = set(builder_paths) | {
        "README.md",
        "configs/README.md",
        "docs/data_card.md",
        "docs/day26_review.md",
        "docs/decision_log.md",
        "docs/definition_of_done.md",
        "docs/issue_tracker.md",
        "project/issues.json",
        "scripts/README.md",
        "tests/data/test_noise_source.py",
        "tests/test_repository_smoke.py",
        "data/manifests/demand_noise_source_verification_v1.json",
    }
    unexpected = [
        path for path in dirty_paths if path != "LICENSE" and path not in expected_day26
    ]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day26_builders": contained,
        "day26_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: hashlib.sha256(committed[path]).hexdigest()
            if path in committed and match
            else _sha256_file(repository_root / path)
            for path in builder_paths
            if (repository_root / path).exists()
        },
    }


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_noise_source_verification(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Query official metadata and write the portable Day 26 receipt."""

    spec = load_demand_noise_source_spec(config_path, repository_root)
    payload = fetch_official_record(spec.official_api_url)
    verified = verify_official_record(spec, payload)
    builder = _git_builder_state(spec.repository_root)
    report: dict[str, object] = {
        "schema_version": 1,
        "config_id": spec.config_id,
        "evidence_type": "official_noise_source_metadata_verification",
        "date": "2026-08-25",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_precommit_source_verification"
        ),
        "question": (
            "Can a real environmental-noise source be selected from exact official "
            "metadata without downloading audio or inventing licence resolution?"
        ),
        "configuration": {
            "path": _portable_path(spec.config_path, spec.repository_root),
            "sha256": _sha256_file(spec.config_path),
        },
        "builder": builder,
        "official_source": {
            "dataset_name": spec.dataset_name,
            "short_name": "DEMAND",
            "record_url": spec.official_record_url,
            "api_url": spec.official_api_url,
            "doi": spec.doi,
            "concept_doi": spec.concept_doi,
            "version": spec.version,
            "publication_date": spec.publication_date,
            "creators": list(spec.creators),
            "canonical_verified_metadata_sha256": verified["canonical_sha256"],
        },
        "selection": {
            "rule": "all_current_official_api_file_keys_matching__16k_zip",
            "filename_regex": spec.selection_regex,
            "selected_archive_count": verified["selected_archive_count"],
            "selected_archive_total_bytes": verified["selected_archive_total_bytes"],
            "noise_role_after_future_file_audit": spec.noise_role,
            "actual_audio_properties": "unknown_until_acquisition_audit",
            "channel_policy": "unselected_until_acquisition_audit",
            "selected_archives": verified["canonical"]["selected_archives"],
        },
        "official_evidence_discrepancies": {
            "description_recording_count": spec.description_recording_count,
            "current_api_16k_archive_object_count": verified["selected_archive_count"],
            "recording_count_reconciled": False,
            "recording_count_status": "retained_unresolved",
            "record_prose_license": spec.prose_license_spdx,
            "api_metadata_license_id": spec.api_license_id,
            "license_fields_agree": False,
            "license_status": "official_record_conflict_retained",
            "project_compliance_basis": spec.project_compliance_basis,
            "redistribution_authorized": False,
        },
        "official_api_inventory": {
            "file_count": verified["canonical"]["api_inventory"]["file_count"],
            "total_bytes": verified["canonical"]["api_inventory"]["total_bytes"],
            "documentation": verified["canonical"]["documentation"],
        },
        "acceptance": {
            "all_checks_passed": True,
            "record_identity_exact": True,
            "description_facts_present": True,
            "licence_discrepancy_retained": True,
            "documentation_identity_exact": True,
            "all_current_16k_archives_selected": True,
            "selected_count_and_bytes_reconciled": True,
            "unknown_audio_properties_retained": True,
        },
        "scope_guard": {
            "official_metadata_queried": True,
            "documentation_downloaded": False,
            "noise_archives_downloaded": False,
            "archives_extracted": False,
            "audio_decoded": False,
            "audio_channel_selected": False,
            "noise_manifest_created": False,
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
            "DEMAND version 1.0 is selected for a future governed acquisition, "
            "using all current official 16 kHz archive objects. No audio has been "
            "admitted, and official recording-count and licence-field discrepancies "
            "remain explicit."
        ),
    }
    _atomic_write_json(spec.report_path, report)
    return report
