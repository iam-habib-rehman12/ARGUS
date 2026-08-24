"""Build or verify the governed Day 21 full 2D log-mel cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.features.logmel_cache import (  # noqa: E402
    build_logmel_cache,
    verify_existing_logmel_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/preprocessing/day21_logmel_cache_v1.toml"),
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Hash-check and memory-map the existing cache without rebuilding audio.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    if args.verify_existing:
        report = verify_existing_logmel_cache(config, PROJECT_ROOT)
    else:
        report = build_logmel_cache(config, PROJECT_ROOT, progress=print)
    cache = report["local_cache"]
    parity = report["parity"]
    print(f"run status: {report['run_status']}")
    print(f"cache shape/dtype: {cache['shape']} {cache['dtype']}")
    print(f"cache bytes: {cache['byte_count']}; SHA-256: {cache['sha256']}")
    print(
        "parity max errors: "
        f"summary={parity['all_window_summary_max_abs_error']:.3g}, "
        f"reference={parity['complete_reference_max_abs_error']:.3g}, "
        f"float32={parity['float32_roundtrip_max_abs_error']:.3g}"
    )
    print("model training: none; target/final access: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
