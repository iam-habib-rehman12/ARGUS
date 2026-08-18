"""Dataset acquisition, metadata, audit, and split utilities."""

from .acquisition import (
    ArchiveSpec,
    DownloadEvidence,
    ExtractionInventory,
    FileChecksums,
    download_archive,
    extract_archive_safely,
    hash_file,
    load_archive_spec,
    verify_archive,
)

__all__ = [
    "ArchiveSpec",
    "DownloadEvidence",
    "ExtractionInventory",
    "FileChecksums",
    "download_archive",
    "extract_archive_safely",
    "hash_file",
    "load_archive_spec",
    "verify_archive",
]
