"""Train generated B5 fixtures through paired clean-cache/identity-hook paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from argus.models.matched_reference_training import (  # noqa: E402
    load_training_parity_spec, run_training_parity_smoke,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/b5_matched_reference_training_parity_v1.toml")
    args = parser.parse_args()
    receipt = run_training_parity_smoke(load_training_parity_spec(args.config, ROOT))
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
