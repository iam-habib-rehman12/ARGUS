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
from .manifest import (
    MANIFEST_COLUMNS,
    ManifestRow,
    ManifestSpec,
    build_manifest_rows,
    generate_manifest,
    load_manifest_spec,
    parse_filename,
    sha256_text_lf,
    validate_manifest_rows,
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
    "MANIFEST_COLUMNS",
    "ManifestRow",
    "ManifestSpec",
    "build_manifest_rows",
    "generate_manifest",
    "load_manifest_spec",
    "parse_filename",
    "sha256_text_lf",
    "validate_manifest_rows",
]
