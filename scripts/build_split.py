"""Build the frozen Day 6 recording-level data-role split."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.split import generate_split, load_split_spec  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assign every verified recording to one deterministic fit, "
            "development, calibration, reserved, or final-test role."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/splits/mimii_due_pump_primary_v1.toml"),
        help="Repository-relative Day 6 split TOML.",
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
    spec = load_split_spec(config_path, PROJECT_ROOT)
    metadata = generate_split(
        spec,
        PROJECT_ROOT,
        config_path,
        created_at_utc=args.created_at_utc,
    )
    print(f"split: {metadata['split']['csv_path']}")
    print(f"rows: {metadata['split']['row_count']}")
    for role, count in metadata["role_counts"].items():
        print(f"{role}: {count}")
    print(f"final-test recordings: {metadata['final_test']['file_count']}")
    print(f"split CSV SHA-256: {metadata['split']['csv_sha256']}")
    print("audio windowed: no")
    print("normalization fitted: no")
    print("threshold fitted: no")
    print("model trained: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
