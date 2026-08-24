"""Generate deterministic Day 10 audio visual-sanity evidence."""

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

from argus.audio.visualization import (  # noqa: E402
    load_visual_spec,
    write_visual_sanity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render guarded Day 10 waveform, spectrum, and log-mel sanity plots."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/preprocessing/mimii_due_pump_visual_v1.toml",
        help="Repository-relative Day 10 visual TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_visual_spec(config_path, REPOSITORY_ROOT)
    metadata = write_visual_sanity(spec, config_path)
    metadata_bytes = (
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    print(
        "visual output directory: "
        f"{spec.output_directory.relative_to(REPOSITORY_ROOT).as_posix()}"
    )
    print(f"real training windows visualized: {metadata['observed_summary']['real_artifact_count']}")
    print(f"synthetic references visualized: {metadata['observed_summary']['synthetic_artifact_count']}")
    for artifact in metadata["artifacts"]:
        print(f"{artifact['path']}: {artifact['sha256']}")
    print(f"metadata SHA-256: {hashlib.sha256(metadata_bytes).hexdigest()}")
    print("human visual review: required; record findings in docs/day10_review.md")
    print("dataset normalization fitted: no")
    print("model trained: no")
    print("target adaptation accessed: no")
    print("final test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
