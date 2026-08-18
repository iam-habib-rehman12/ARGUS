"""Build the Day 4 MIMII DUE pump per-recording manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.manifest import generate_manifest, load_manifest_spec  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic, SHA-256-based per-file manifest without "
            "opening or decoding audio."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/mimii_due_pump_manifest.toml"),
        help="Repository-relative Day 4 manifest TOML.",
    )
    parser.add_argument(
        "--created-at-utc",
        default=None,
        help="Optional ISO timestamp override for deterministic test builds.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    spec = load_manifest_spec(config_path, PROJECT_ROOT)
    metadata = generate_manifest(
        spec,
        PROJECT_ROOT,
        config_path,
        created_at_utc=args.created_at_utc,
    )
    manifest = metadata["manifest"]
    print(f"manifest: {manifest['relative_path']}")
    print(f"rows: {manifest['row_count']}")
    print(f"raw bytes represented: {manifest['total_file_bytes']}")
    print(f"manifest SHA-256: {manifest['sha256']}")
    print(
        f"metadata: {spec.metadata_path.relative_to(PROJECT_ROOT).as_posix()}"
    )
    print("audio decoded: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
