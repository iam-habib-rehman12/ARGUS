"""Run the configuration-driven Day 5 decoded-audio audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.audio_audit import (  # noqa: E402
    generate_audio_audit,
    load_audio_audit_spec,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify every Day 4 file, decode PCM WAV properties, measure "
            "full-recording levels, and report exact byte duplicates."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/mimii_due_pump_audio_audit.toml"),
        help="Repository-relative Day 5 audit TOML.",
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
    spec = load_audio_audit_spec(config_path, PROJECT_ROOT)
    metadata = generate_audio_audit(
        spec,
        PROJECT_ROOT,
        config_path,
        created_at_utc=args.created_at_utc,
    )
    summary = metadata["observed_summary"]
    duplicates = metadata["exact_duplicate_summary"]
    print(f"overall status: {metadata['overall_status']}")
    print(f"audit rows: {metadata['audit']['row_count']}")
    print(f"integrity: {summary['integrity_status_counts']}")
    print(f"decoding: {summary['decode_status_counts']}")
    print(f"sample rates: {summary['sample_rate_hz_counts']}")
    print(f"channels: {summary['channel_count_counts']}")
    print(f"PCM subtypes: {summary['pcm_subtype_counts']}")
    print(
        "exact duplicate groups: "
        f"{duplicates['exact_duplicate_group_count']}"
    )
    print(f"audit CSV SHA-256: {metadata['audit']['csv_sha256']}")
    print("experimental split created: no")
    print("preprocessing performed: no")
    print("model trained: no")
    return 0 if metadata["overall_status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
