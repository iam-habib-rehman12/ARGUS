"""Build deterministic Day 9 log-mel and handcrafted feature evidence."""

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

from argus.features.logmel import (  # noqa: E402
    load_feature_spec,
    write_feature_smoke,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract guarded Day 9 features from the approved Day 8 windows."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/preprocessing/mimii_due_pump_features_v1.toml",
        help="Repository-relative Day 9 feature TOML.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_feature_spec(config_path, REPOSITORY_ROOT)
    metadata = write_feature_smoke(spec, config_path)
    metadata_bytes = (
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    observed = metadata["observed_summary"]
    print(
        "feature manifest: "
        f"{spec.output_csv_path.relative_to(REPOSITORY_ROOT).as_posix()}"
    )
    print(f"feature rows: {observed['feature_row_count']}")
    print(
        "feature matrix shape: "
        f"{observed['feature_matrix_shape'][0]}x"
        f"{observed['feature_matrix_shape'][1]}"
    )
    print(
        "log-mel shapes: "
        f"{json.dumps(observed['log_mel_shape_counts'], sort_keys=True)}"
    )
    print(
        "MFCC shapes: "
        f"{json.dumps(observed['mfcc_shape_counts'], sort_keys=True)}"
    )
    print(f"feature CSV SHA-256: {metadata['feature_csv']['sha256']}")
    print(f"metadata SHA-256: {hashlib.sha256(metadata_bytes).hexdigest()}")
    print(
        "Day 7-guarded feature rows: "
        f"{metadata['scope_guard']['real_feature_rows_checked_by_day7_guard']}"
    )
    print("dataset normalization fitted: no")
    print("model trained: no")
    print("plots created: no")
    print("final test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
