"""Run the synthetic-only three-cohort B5 comparison; print a JSON receipt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from argus.models.matched_reference_comparison import (  # noqa: E402
    load_comparison_smoke_spec, run_comparison_smoke,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml",
        help="Synthetic smoke configuration; no dataset or checkpoint path is accepted.",
    )
    args = parser.parse_args()
    spec = load_comparison_smoke_spec(args.config, ROOT)
    receipt = run_comparison_smoke(spec)
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
