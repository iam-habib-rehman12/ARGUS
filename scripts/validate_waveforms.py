"""Run the deterministic Day 8 waveform and window smoke validation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.audio.waveform import (  # noqa: E402
    load_waveform_spec,
    write_waveform_smoke,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify approved training waveforms and build guarded windows."
    )
    parser.add_argument(
        "--config",
        default="configs/preprocessing/mimii_due_pump_waveform_v1.toml",
        help="Repository-relative Day 8 waveform TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_waveform_spec(config_path, REPOSITORY_ROOT)
    metadata = write_waveform_smoke(spec, config_path)
    metadata_bytes = (
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    print(
        "window manifest: "
        f"{spec.output_csv_path.relative_to(REPOSITORY_ROOT).as_posix()}"
    )
    print(f"recordings decoded: {metadata['observed_summary']['recording_count']}")
    print(f"windows created: {metadata['observed_summary']['window_count']}")
    print(
        "window manifest SHA-256: "
        f"{metadata['window_manifest']['csv_sha256']}"
    )
    print(f"metadata SHA-256: {hashlib.sha256(metadata_bytes).hexdigest()}")
    print(
        "Day 7-guarded window rows: "
        f"{metadata['scope_guard']['real_window_rows_checked_by_day7_guard']}"
    )
    print("recordings resampled: 0")
    print("features extracted: no")
    print("model trained: no")
    print("final test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
