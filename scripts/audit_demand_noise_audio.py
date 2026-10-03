"""Run the configuration-driven Day 28 DEMAND waveform audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.demand_noise_audio_audit import (  # noqa: E402
    generate_demand_noise_audio_audit,
    load_demand_noise_audio_audit_spec,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify Day 27 DEMAND extracted-file identities and audit PCM WAV "
            "properties without admitting or modifying audio."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/demand_noise_audio_audit_v1.toml"),
        help="Repository-relative Day 28 audit TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = REPOSITORY_ROOT / config_path
    spec = load_demand_noise_audio_audit_spec(config_path, REPOSITORY_ROOT)
    metadata = generate_demand_noise_audio_audit(spec, config_path)
    summary = metadata["observed_summary"]
    tree = metadata["extraction_tree_observation"]
    print(f"run status: {metadata['run_status']}")
    print(f"overall audit status: {metadata['overall_status']}")
    print(f"candidate files: {summary['candidate_file_count']}")
    print(f"integrity: {summary['integrity_status_counts']}")
    print(f"decode: {summary['decode_status_counts']}")
    print(f"sample rates Hz: {summary['sample_rate_hz_counts']}")
    print(f"channels per file: {summary['channel_count_counts']}")
    print(f"duration seconds: {summary['duration_seconds']}")
    print(f"exact duplicate groups: {summary['exact_duplicate_group_count']}")
    print(
        "extraction tree: "
        f"exact={tree['exact_file_inventory_match']}, "
        f"missing={len(tree['missing_expected_paths'])}, "
        f"unlisted={len(tree['unlisted_regular_file_paths'])}, "
        f"symlinked={len(tree['symlink_paths'])}"
    )
    print("audio admitted/selected/mixed/augmented/modelled: no")
    print(
        "candidate CSV SHA-256: "
        f"{metadata['candidate_manifest']['csv_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
