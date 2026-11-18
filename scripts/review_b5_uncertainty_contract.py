"""Validate the B5 review draft and list decisions blocking future stages."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=ROOT / "configs/evaluation/b5_uncertainty_admission_contract_v1.json")
    args = parser.parse_args()
    from argus.governance.b5_contract import load_and_assess_review_contract
    print(json.dumps(load_and_assess_review_contract(args.contract, ROOT), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
