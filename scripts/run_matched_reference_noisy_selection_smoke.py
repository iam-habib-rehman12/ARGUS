"""Run the complete paired B5 selection grid with generated WAV fixtures only."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/b5_generated_noisy_selection_v1.toml")
    args = parser.parse_args()
    from argus.models.matched_reference_noisy_selection import load_noisy_selection_spec, run_generated_noisy_selection
    print(json.dumps(run_generated_noisy_selection(load_noisy_selection_spec(args.config, ROOT)),
                     indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
