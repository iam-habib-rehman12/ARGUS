"""Inspect prospective B5 source/environment/commit bindings without data access."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-committed", action="store_true")
    parser.add_argument("--expected-commit")
    args = parser.parse_args()
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    print(json.dumps(inspect_b5_software_preflight(
        ROOT, require_committed=args.require_committed, expected_commit=args.expected_commit,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
