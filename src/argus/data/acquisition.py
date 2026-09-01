"""Reproducible, fail-closed dataset acquisition and ZIP extraction."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tomllib
from typing import BinaryIO, Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, ZipInfo


@dataclass(frozen=True)
class ArchiveSpec:
    """Validated acquisition settings loaded from versioned TOML."""

    config_id: str
    dataset_name: str
    machine_type: str
    official_record_url: str
    doi: str
    license: str
    archive_name: str
    archive_source_record_url: str
    url: str
    expected_size_bytes: int
    expected_md5: str
    archive_path: Path
    extraction_path: Path
    receipt_path: Path
    transport: str
    chunk_bytes: int
    progress_bytes: int
    segment_bytes: int
    parallel_workers: int
    timeout_seconds: int
    low_speed_seconds: int
    low_speed_bytes_per_second: int
    minimum_free_bytes: int
    user_agent: str


@dataclass(frozen=True)
class FileChecksums:
    """Content identity calculated in one sequential read."""

    size_bytes: int
    md5: str
    sha256: str


@dataclass(frozen=True)
class DownloadEvidence:
    """Non-sensitive HTTP and local acquisition evidence."""

    transport: str
    final_url: str
    resumed_from_bytes: int
    downloaded_bytes: int
    response_status: int | None
    content_type: str | None
    content_length: str | None
    content_range: str | None
    etag: str | None
    last_modified: str | None
    accept_ranges: str | None


@dataclass(frozen=True)
class ExtractionInventory:
    """Archive-level inventory; the per-recording manifest is a later gate."""

    archive_member_count: int
    archive_file_count: int
    archive_directory_count: int
    total_uncompressed_bytes: int
    extracted_file_count: int
    extracted_total_bytes: int
    top_level_entries: tuple[str, ...]
    suffix_counts: Mapping[str, int]


@contextmanager
def exclusive_acquisition_lock(archive_path: Path):
    """Prevent multiple acquisition processes from writing one archive path.

    The lock is removed on normal completion and handled exceptions. An
    abruptly killed process deliberately leaves a stale lock that requires
    human review instead of silently risking a second writer.
    """

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = archive_path.with_name(archive_path.name + ".acquisition.lock")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        descriptor = os.open(lock_path, flags)
    except FileExistsError as error:
        raise RuntimeError(
            f"Acquisition lock already exists: {lock_path}. Confirm that no "
            "download process is running before removing a stale lock."
        ) from error

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        yield lock_path
    finally:
        lock_path.unlink(missing_ok=True)


def _repository_path(repository_root: Path, value: str, field: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be a repository-relative path: {value!r}")
    return repository_root / candidate


def load_archive_spec(config_path: Path, repository_root: Path) -> ArchiveSpec:
    """Load and validate the Day 3 dataset configuration."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported dataset configuration schema: "
            f"{payload.get('schema_version')!r}"
        )

    dataset = payload["dataset"]
    archive = payload["archive"]
    acquisition = payload["acquisition"]
    expected_md5 = str(archive["expected_checksum"]).lower()
    expected_size_bytes = int(archive["published_size_bytes"])
    if archive["checksum_algorithm"].lower() != "md5":
        raise ValueError("Day 3 currently requires the publisher's MD5 checksum")
    if len(expected_md5) != 32 or any(
        character not in "0123456789abcdef" for character in expected_md5
    ):
        raise ValueError("Expected MD5 must be 32 lowercase hexadecimal characters")
    if not str(archive["url"]).startswith("https://"):
        raise ValueError("Dataset acquisition URL must use HTTPS")
    if expected_size_bytes <= 0:
        raise ValueError("Published archive size must be a positive integer")

    archive_path = _repository_path(
        repository_root, archive["local_archive_path"], "local_archive_path"
    )
    extraction_path = _repository_path(
        repository_root, archive["extraction_path"], "extraction_path"
    )
    receipt_path = _repository_path(
        repository_root, archive["receipt_path"], "receipt_path"
    )
    if archive_path == extraction_path or archive_path in extraction_path.parents:
        raise ValueError("Extraction path cannot contain the archive file")

    return ArchiveSpec(
        config_id=str(payload["config_id"]),
        dataset_name=str(dataset["name"]),
        machine_type=str(dataset["machine_type"]),
        official_record_url=str(dataset["official_record_url"]),
        doi=str(dataset["doi"]),
        license=str(dataset["license"]),
        archive_name=str(archive["name"]),
        archive_source_record_url=str(archive["source_record_url"]),
        url=str(archive["url"]),
        expected_size_bytes=expected_size_bytes,
        expected_md5=expected_md5,
        archive_path=archive_path,
        extraction_path=extraction_path,
        receipt_path=receipt_path,
        transport=str(acquisition.get("transport", "auto")),
        chunk_bytes=int(acquisition["chunk_bytes"]),
        progress_bytes=int(acquisition["progress_bytes"]),
        segment_bytes=int(acquisition.get("segment_bytes", 8 * 1024 * 1024)),
        parallel_workers=int(acquisition.get("parallel_workers", 4)),
        timeout_seconds=int(acquisition["timeout_seconds"]),
        low_speed_seconds=int(acquisition.get("low_speed_seconds", 120)),
        low_speed_bytes_per_second=int(
            acquisition.get("low_speed_bytes_per_second", 1024)
        ),
        minimum_free_bytes=int(acquisition["minimum_free_bytes"]),
        user_agent=str(acquisition["user_agent"]),
    )


def available_bytes(path: Path) -> int:
    """Return available storage on the volume containing ``path``."""

    existing = path
    while not existing.exists():
        existing = existing.parent
    return shutil.disk_usage(existing).free


def require_free_space(path: Path, required_bytes: int, purpose: str) -> int:
    """Fail before an operation when its declared storage floor is unavailable."""

    free = available_bytes(path)
    if free < required_bytes:
        raise OSError(
            f"Insufficient free space for {purpose}: "
            f"required={required_bytes}, available={free}"
        )
    return free


def hash_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> FileChecksums:
    """Calculate MD5 and SHA-256 in a single pass."""

    md5 = hashlib.md5()  # noqa: S324 - required to verify the publisher checksum
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            md5.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return FileChecksums(
        size_bytes=size, md5=md5.hexdigest(), sha256=sha256.hexdigest()
    )


def verify_archive(
    path: Path, expected_md5: str, expected_size_bytes: int | None = None
) -> FileChecksums:
    """Return checksums or fail without accepting a mismatched archive."""

    checksums = hash_file(path)
    if (
        expected_size_bytes is not None
        and checksums.size_bytes != expected_size_bytes
    ):
        raise ValueError(
            f"Archive size mismatch for {path.name}: expected "
            f"{expected_size_bytes}, observed {checksums.size_bytes}"
        )
    if checksums.md5.lower() != expected_md5.lower():
        raise ValueError(
            f"Archive MD5 mismatch for {path.name}: expected {expected_md5}, "
            f"observed {checksums.md5}"
        )
    return checksums


def _header(headers: Mapping[str, str], name: str) -> str | None:
    return headers.get(name)


def _copy_response(
    response: BinaryIO,
    destination: BinaryIO,
    start_bytes: int,
    chunk_bytes: int,
    progress_bytes: int,
) -> int:
    total = start_bytes
    next_progress = ((total // progress_bytes) + 1) * progress_bytes
    while chunk := response.read(chunk_bytes):
        destination.write(chunk)
        total += len(chunk)
        if total >= next_progress:
            print(f"downloaded {total / (1024 ** 2):.1f} MiB", flush=True)
            next_progress += progress_bytes
    destination.flush()
    os.fsync(destination.fileno())
    return total


def _existing_archive_evidence(spec: ArchiveSpec, transport: str) -> DownloadEvidence:
    verify_archive(
        spec.archive_path, spec.expected_md5, spec.expected_size_bytes
    )
    return DownloadEvidence(
        transport=transport,
        final_url=spec.url,
        resumed_from_bytes=spec.archive_path.stat().st_size,
        downloaded_bytes=spec.archive_path.stat().st_size,
        response_status=None,
        content_type=None,
        content_length=None,
        content_range=None,
        etag=None,
        last_modified=None,
        accept_ranges=None,
    )


def _download_archive_python(spec: ArchiveSpec) -> DownloadEvidence:
    """Download through urllib, retaining a resumable ``.part`` file."""

    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    require_free_space(
        spec.archive_path.parent, spec.minimum_free_bytes, "archive acquisition"
    )

    if spec.archive_path.exists():
        return _existing_archive_evidence(spec, "python-urllib")

    partial_path = spec.archive_path.with_name(spec.archive_path.name + ".part")
    resume_from = partial_path.stat().st_size if partial_path.exists() else 0
    headers = {"User-Agent": spec.user_agent}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    request = Request(spec.url, headers=headers)
    try:
        response = urlopen(request, timeout=spec.timeout_seconds)
    except HTTPError as error:
        if error.code == 416 and partial_path.exists():
            verify_archive(
                partial_path, spec.expected_md5, spec.expected_size_bytes
            )
            os.replace(partial_path, spec.archive_path)
            return DownloadEvidence(
                transport="python-urllib",
                final_url=spec.url,
                resumed_from_bytes=resume_from,
                downloaded_bytes=spec.archive_path.stat().st_size,
                response_status=416,
                content_type=None,
                content_length=None,
                content_range=None,
                etag=None,
                last_modified=None,
                accept_ranges=None,
            )
        raise

    with response:
        status = getattr(response, "status", None)
        append = resume_from > 0 and status == 206
        if resume_from and not append:
            print("server did not honor Range; restarting partial download", flush=True)
            resume_from = 0
        mode = "ab" if append else "wb"
        with partial_path.open(mode) as destination:
            downloaded_bytes = _copy_response(
                response,
                destination,
                resume_from,
                spec.chunk_bytes,
                spec.progress_bytes,
            )
        evidence = DownloadEvidence(
            transport="python-urllib",
            final_url=response.geturl(),
            resumed_from_bytes=resume_from,
            downloaded_bytes=downloaded_bytes,
            response_status=status,
            content_type=_header(response.headers, "Content-Type"),
            content_length=_header(response.headers, "Content-Length"),
            content_range=_header(response.headers, "Content-Range"),
            etag=_header(response.headers, "ETag"),
            last_modified=_header(response.headers, "Last-Modified"),
            accept_ranges=_header(response.headers, "Accept-Ranges"),
        )

    verify_archive(partial_path, spec.expected_md5, spec.expected_size_bytes)
    os.replace(partial_path, spec.archive_path)
    return evidence


def _download_archive_curl(spec: ArchiveSpec) -> DownloadEvidence:
    """Download with system curl and retain a resumable ``.part`` file."""

    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    require_free_space(
        spec.archive_path.parent, spec.minimum_free_bytes, "archive acquisition"
    )
    if spec.archive_path.exists():
        return _existing_archive_evidence(spec, "curl")

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl transport requested but curl was not found")

    partial_path = spec.archive_path.with_name(spec.archive_path.name + ".part")
    resume_from = partial_path.stat().st_size if partial_path.exists() else 0
    command = [
        curl,
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--speed-time",
        str(spec.low_speed_seconds),
        "--speed-limit",
        str(spec.low_speed_bytes_per_second),
        "--user-agent",
        spec.user_agent,
        "--output",
        str(partial_path),
        "--write-out",
        "%{json}",
    ]
    if resume_from:
        command.extend(["--continue-at", "-"])
    command.append(spec.url)

    result = subprocess.run(
        command,
        cwd=spec.archive_path.parent,
        check=False,
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"curl acquisition failed with exit code {result.returncode}; "
            f"partial file retained at {partial_path}"
        )
    try:
        curl_metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("curl did not return parseable transfer metadata") from error

    verify_archive(partial_path, spec.expected_md5, spec.expected_size_bytes)
    os.replace(partial_path, spec.archive_path)
    return DownloadEvidence(
        transport="curl",
        final_url=str(curl_metadata.get("url_effective") or spec.url),
        resumed_from_bytes=resume_from,
        downloaded_bytes=spec.archive_path.stat().st_size,
        response_status=int(curl_metadata.get("http_code") or 0) or None,
        content_type=curl_metadata.get("content_type"),
        content_length=(
            str(curl_metadata["size_download"])
            if curl_metadata.get("size_download") is not None
            else None
        ),
        content_range=None,
        etag=None,
        last_modified=None,
        accept_ranges=None,
    )


def segment_ranges(
    total_bytes: int, segment_bytes: int
) -> tuple[tuple[int, int], ...]:
    """Return inclusive, gap-free byte ranges covering an exact object size."""

    if total_bytes <= 0 or segment_bytes <= 0:
        raise ValueError("total_bytes and segment_bytes must be positive")
    return tuple(
        (start, min(start + segment_bytes, total_bytes) - 1)
        for start in range(0, total_bytes, segment_bytes)
    )


def _download_curl_segment(
    curl: str,
    spec: ArchiveSpec,
    segment_path: Path,
    start: int,
    end: int,
) -> tuple[int, int]:
    expected_bytes = end - start + 1
    if segment_path.exists() and segment_path.stat().st_size == expected_bytes:
        return start, expected_bytes

    temporary_path = segment_path.with_name(
        f"{segment_path.name}.downloading-{os.getpid()}-{uuid4().hex}"
    )

    command = [
        curl,
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--speed-time",
        str(spec.low_speed_seconds),
        "--speed-limit",
        str(spec.low_speed_bytes_per_second),
        "--user-agent",
        spec.user_agent,
        "--range",
        f"{start}-{end}",
        "--output",
        str(temporary_path),
        spec.url,
    ]
    result = subprocess.run(
        command,
        cwd=segment_path.parent,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "no curl error text"
        raise RuntimeError(
            f"curl range {start}-{end} failed with exit code "
            f"{result.returncode}: {detail}"
        )
    observed_bytes = temporary_path.stat().st_size
    if observed_bytes != expected_bytes:
        raise ValueError(
            f"Range length mismatch for bytes {start}-{end}: expected "
            f"{expected_bytes}, observed {observed_bytes}"
        )
    os.replace(temporary_path, segment_path)
    return start, observed_bytes


def _download_archive_curl_segmented(spec: ArchiveSpec) -> DownloadEvidence:
    """Acquire exact ranges concurrently, assemble once, then verify globally."""

    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    require_free_space(
        spec.archive_path.parent,
        spec.minimum_free_bytes + spec.expected_size_bytes,
        "segmented archive acquisition",
    )
    if spec.archive_path.exists():
        return _existing_archive_evidence(spec, "curl-segmented")
    if not 1 <= spec.parallel_workers <= 32:
        raise ValueError("parallel_workers must be between 1 and 32")

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError(
            "segmented curl transport requested but curl was not found"
        )

    partial_path = spec.archive_path.with_name(spec.archive_path.name + ".part")
    if partial_path.exists():
        raise FileExistsError(
            f"Segment assembly requires a clean destination; review: {partial_path}"
        )
    segments_path = spec.archive_path.with_name(
        spec.archive_path.name + ".segments"
    )
    segments_path.mkdir(exist_ok=True)
    ranges = segment_ranges(spec.expected_size_bytes, spec.segment_bytes)
    segment_paths = tuple(
        segments_path / f"segment-{index:05d}.bin"
        for index in range(len(ranges))
    )
    reusable = tuple(
        path.exists() and path.stat().st_size == (end - start + 1)
        for path, (start, end) in zip(segment_paths, ranges, strict=True)
    )
    reused = sum(reusable)
    reused_bytes = sum(
        end - start + 1
        for is_reusable, (start, end) in zip(reusable, ranges, strict=True)
        if is_reusable
    )
    print(
        f"segmented transfer: {len(ranges)} ranges, "
        f"{spec.parallel_workers} workers, {reused} reusable segments",
        flush=True,
    )

    completed = reused
    failures: list[tuple[int, int, str]] = []
    with ThreadPoolExecutor(max_workers=spec.parallel_workers) as executor:
        futures = {
            executor.submit(
                _download_curl_segment, curl, spec, path, start, end
            ): (path, start, end)
            for path, (start, end), is_reusable in zip(
                segment_paths, ranges, reusable, strict=True
            )
            if not is_reusable
        }
        for future in as_completed(futures):
            _, start, end = futures[future]
            try:
                future.result()
            except (OSError, RuntimeError, ValueError) as error:
                failures.append((start, end, str(error)))
                continue
            completed += 1
            if completed % 8 == 0 or completed == len(ranges):
                print(
                    f"completed {completed}/{len(ranges)} exact ranges",
                    flush=True,
                )

    if failures:
        first_start, first_end, first_detail = failures[0]
        raise RuntimeError(
            f"{len(failures)} range requests failed; exact completed segments "
            f"were retained for a clean rerun. First failure "
            f"{first_start}-{first_end}: {first_detail}"
        )

    with partial_path.open("wb") as destination:
        for path in segment_paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination, length=spec.chunk_bytes)
        destination.flush()
        os.fsync(destination.fileno())

    verify_archive(partial_path, spec.expected_md5, spec.expected_size_bytes)
    os.replace(partial_path, spec.archive_path)
    cleanup_failed = False
    for path in (*segment_paths, *segments_path.glob("*.downloading-*")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            cleanup_failed = True
    try:
        segments_path.rmdir()
    except OSError:
        cleanup_failed = True
    if cleanup_failed:
        print(
            f"verified archive accepted; review retained transfer files in "
            f"{segments_path}",
            flush=True,
        )
    return DownloadEvidence(
        transport="curl-segmented",
        final_url=spec.url,
        resumed_from_bytes=reused_bytes,
        downloaded_bytes=spec.archive_path.stat().st_size,
        response_status=206,
        content_type="application/octet-stream",
        content_length=str(spec.expected_size_bytes),
        content_range=f"{len(ranges)} validated byte ranges",
        etag=None,
        last_modified=None,
        accept_ranges="bytes (observed HTTP 206)",
    )


def _download_archive_bits(spec: ArchiveSpec) -> DownloadEvidence:
    """Download with Windows BITS while preserving the common integrity gates."""

    if os.name != "nt":
        raise RuntimeError("BITS transport is available only on Windows")
    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    require_free_space(
        spec.archive_path.parent, spec.minimum_free_bytes, "archive acquisition"
    )
    if spec.archive_path.exists():
        return _existing_archive_evidence(spec, "windows-bits")

    powershell = shutil.which("powershell.exe")
    if powershell is None:
        raise RuntimeError(
            "BITS transport requested but powershell.exe was not found"
        )
    partial_path = spec.archive_path.with_name(spec.archive_path.name + ".part")
    if partial_path.exists():
        raise FileExistsError(
            f"BITS requires a clean destination; review the existing partial: "
            f"{partial_path}"
        )

    script = """
$ErrorActionPreference = 'Stop'
Import-Module BitsTransfer
Start-BitsTransfer `
    -Source $env:ARGUS_BITS_SOURCE_URL `
    -Destination $env:ARGUS_BITS_DESTINATION `
    -DisplayName $env:ARGUS_BITS_DISPLAY_NAME `
    -Description 'Verified MIMII DUE pump archive acquisition' `
    -Priority Foreground
$item = Get-Item -LiteralPath $env:ARGUS_BITS_DESTINATION
[pscustomobject]@{bytes=$item.Length; final_url=$env:ARGUS_BITS_SOURCE_URL} |
    ConvertTo-Json -Compress
"""
    environment = os.environ.copy()
    environment.update(
        {
            "ARGUS_BITS_SOURCE_URL": spec.url,
            "ARGUS_BITS_DESTINATION": str(partial_path),
            "ARGUS_BITS_DISPLAY_NAME": f"Argus-{spec.config_id}",
        }
    )
    result = subprocess.run(
        [
            powershell,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        cwd=spec.archive_path.parent,
        env=environment,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "no PowerShell error text"
        raise RuntimeError(
            f"BITS acquisition failed with exit code {result.returncode}: {detail}"
        )
    try:
        bits_metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("BITS did not return parseable transfer metadata") from error

    verify_archive(partial_path, spec.expected_md5, spec.expected_size_bytes)
    os.replace(partial_path, spec.archive_path)
    return DownloadEvidence(
        transport="windows-bits",
        final_url=str(bits_metadata.get("final_url") or spec.url),
        resumed_from_bytes=0,
        downloaded_bytes=spec.archive_path.stat().st_size,
        response_status=None,
        content_type=None,
        content_length=str(bits_metadata.get("bytes")),
        content_range=None,
        etag=None,
        last_modified=None,
        accept_ranges=None,
    )


def download_archive(spec: ArchiveSpec, transport: str = "python") -> DownloadEvidence:
    """Select a verified transport without changing integrity or extraction gates."""

    selected = transport.lower()
    if selected == "auto":
        selected = "curl" if os.name == "nt" else "python"
    if selected == "python":
        return _download_archive_python(spec)
    if selected == "curl":
        return _download_archive_curl(spec)
    if selected == "curl-segmented":
        return _download_archive_curl_segmented(spec)
    if selected == "bits":
        return _download_archive_bits(spec)
    raise ValueError(f"Unsupported download transport: {transport!r}")


def _safe_member_path(info: ZipInfo) -> PurePosixPath:
    raw_name = info.filename.replace("\\", "/")
    path = PurePosixPath(raw_name)
    if (
        not raw_name
        or raw_name.startswith("/")
        or path.is_absolute()
        or ".." in path.parts
        or (path.parts and ":" in path.parts[0])
    ):
        raise ValueError(f"Unsafe ZIP member path: {info.filename!r}")

    unix_mode = (info.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(unix_mode):
        raise ValueError(f"ZIP symbolic links are not permitted: {info.filename!r}")
    return path


def inspect_zip(archive_path: Path) -> tuple[tuple[ZipInfo, ...], ExtractionInventory]:
    """Validate paths, collisions, CRCs, and return an extraction inventory."""

    try:
        with ZipFile(archive_path) as archive:
            infos = tuple(archive.infolist())
            seen: set[str] = set()
            for info in infos:
                normalized = _safe_member_path(info).as_posix().casefold()
                if normalized in seen:
                    raise ValueError(
                        f"Duplicate or case-colliding ZIP member: {info.filename!r}"
                    )
                seen.add(normalized)
            bad_member = archive.testzip()
            if bad_member is not None:
                raise BadZipFile(f"CRC failure in ZIP member: {bad_member}")
    except BadZipFile:
        raise

    files = tuple(info for info in infos if not info.is_dir())
    directories = tuple(info for info in infos if info.is_dir())
    top_levels = sorted(
        {_safe_member_path(info).parts[0] for info in infos if info.filename}
    )
    suffix_counts = Counter(
        PurePosixPath(info.filename).suffix.lower() or "[no suffix]" for info in files
    )
    inventory = ExtractionInventory(
        archive_member_count=len(infos),
        archive_file_count=len(files),
        archive_directory_count=len(directories),
        total_uncompressed_bytes=sum(info.file_size for info in files),
        extracted_file_count=0,
        extracted_total_bytes=0,
        top_level_entries=tuple(top_levels),
        suffix_counts=dict(sorted(suffix_counts.items())),
    )
    return infos, inventory


def extract_archive_safely(
    archive_path: Path, extraction_path: Path, minimum_free_bytes: int
) -> ExtractionInventory:
    """Extract into a staging directory and atomically publish on success."""

    if extraction_path.exists():
        raise FileExistsError(
            f"Extraction destination already exists; refusing overwrite: "
            f"{extraction_path}"
        )
    staging_path = extraction_path.with_name(extraction_path.name + ".extracting")
    if staging_path.exists():
        raise FileExistsError(
            f"Stale extraction staging directory requires review: {staging_path}"
        )

    infos, pre_inventory = inspect_zip(archive_path)
    required = pre_inventory.total_uncompressed_bytes + minimum_free_bytes
    require_free_space(extraction_path.parent, required, "safe archive extraction")
    staging_path.mkdir(parents=True)

    with ZipFile(archive_path) as archive:
        for index, info in enumerate(infos, start=1):
            archive.extract(info, staging_path)
            if index % 500 == 0:
                print(f"extracted {index}/{len(infos)} ZIP members", flush=True)

    extracted_files = tuple(path for path in staging_path.rglob("*") if path.is_file())
    extracted_total = sum(path.stat().st_size for path in extracted_files)
    if len(extracted_files) != pre_inventory.archive_file_count:
        raise ValueError(
            "Extracted file count does not match validated ZIP inventory: "
            f"expected={pre_inventory.archive_file_count}, "
            f"observed={len(extracted_files)}"
        )
    if extracted_total != pre_inventory.total_uncompressed_bytes:
        raise ValueError(
            "Extracted byte total does not match validated ZIP inventory: "
            f"expected={pre_inventory.total_uncompressed_bytes}, "
            f"observed={extracted_total}"
        )

    extraction_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_path, extraction_path)
    return ExtractionInventory(
        **{
            **asdict(pre_inventory),
            "extracted_file_count": len(extracted_files),
            "extracted_total_bytes": extracted_total,
        }
    )


def write_receipt(
    spec: ArchiveSpec,
    repository_root: Path,
    checksums: FileChecksums,
    download: DownloadEvidence,
    inventory: ExtractionInventory,
    free_bytes_before: int,
    free_bytes_after: int,
) -> None:
    """Write portable, machine-readable Day 3 acquisition evidence."""

    def relative(path: Path) -> str:
        return path.relative_to(repository_root).as_posix()

    payload = {
        "schema_version": 1,
        "evidence_type": "dataset_acquisition_receipt",
        "config_id": spec.config_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": spec.dataset_name,
            "machine_type": spec.machine_type,
            "official_record_url": spec.official_record_url,
            "doi": spec.doi,
            "license": spec.license,
        },
        "archive": {
            "name": spec.archive_name,
            "source_record_url": spec.archive_source_record_url,
            "relative_path": relative(spec.archive_path),
            "expected_size_bytes": spec.expected_size_bytes,
            "expected_md5": spec.expected_md5,
            **asdict(checksums),
        },
        "download": asdict(download),
        "extraction": {
            "relative_path": relative(spec.extraction_path),
            **asdict(inventory),
        },
        "storage": {
            "free_bytes_before": free_bytes_before,
            "free_bytes_after": free_bytes_after,
        },
        "scope_guard": {
            "audio_metadata_audited": False,
            "recording_manifest_created": False,
            "split_created": False,
            "model_trained": False,
        },
    }
    spec.receipt_path.parent.mkdir(parents=True, exist_ok=True)
    spec.receipt_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
