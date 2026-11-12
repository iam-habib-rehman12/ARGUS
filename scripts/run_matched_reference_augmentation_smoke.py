"""Run generated WAVs through matched-reference B5 augmentation training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml")
    args = parser.parse_args()
    from argus.models.matched_reference_augmentation import (
        load_augmentation_bridge_spec, run_augmentation_bridge_smoke,
    )

    receipt = run_augmentation_bridge_smoke(load_augmentation_bridge_spec(args.config, ROOT))
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
