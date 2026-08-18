"""Acquire and verify the registered MIMII DUE pump development archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.acquisition import (  # noqa: E402
    available_bytes,
    download_archive,
    exclusive_acquisition_lock,
    extract_archive_safely,
    hash_file,
    load_archive_spec,
    write_receipt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download, checksum, and safely extract the registered MIMII DUE "
            "pump archive. Existing final archives or extraction trees are "
            "never overwritten."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/mimii_due_pump.toml"),
        help="Repository-relative acquisition TOML.",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "python", "curl", "curl-segmented", "bits"),
        default=None,
        help="Override the configured transfer transport.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    spec = load_archive_spec(config_path, PROJECT_ROOT)
    with exclusive_acquisition_lock(spec.archive_path):
        free_before = available_bytes(spec.archive_path.parent)
        print(
            f"available storage before acquisition: "
            f"{free_before / (1024 ** 3):.2f} GiB",
            flush=True,
        )
        print(f"official record: {spec.official_record_url}", flush=True)
        print(f"archive: {spec.archive_name}", flush=True)
        print(f"expected bytes: {spec.expected_size_bytes}", flush=True)
        print(f"expected MD5: {spec.expected_md5}", flush=True)

        download = download_archive(
            spec, transport=args.transport or spec.transport
        )
        checksums = hash_file(spec.archive_path, spec.chunk_bytes)
        print(f"verified archive bytes: {checksums.size_bytes}", flush=True)
        print(f"verified MD5: {checksums.md5}", flush=True)
        print(f"local SHA-256: {checksums.sha256}", flush=True)

        inventory = extract_archive_safely(
            spec.archive_path, spec.extraction_path, spec.minimum_free_bytes
        )
        free_after = available_bytes(spec.archive_path.parent)
        write_receipt(
            spec,
            PROJECT_ROOT,
            checksums,
            download,
            inventory,
            free_before,
            free_after,
        )
        print(f"extracted files: {inventory.extracted_file_count}", flush=True)
        print(f"extracted bytes: {inventory.extracted_total_bytes}", flush=True)
        print(
            f"receipt: {spec.receipt_path.relative_to(PROJECT_ROOT).as_posix()}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
