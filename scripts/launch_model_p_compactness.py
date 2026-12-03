"""Print the exact clean Model P scope or execute its committed approval."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from argus.governance.model_p_compactness_launch import ModelPAttemptFailed, execute_approved, inspect_launch

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-committed", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = execute_approved(ROOT) if args.execute else inspect_launch(ROOT, require_committed=args.require_committed)
    except ModelPAttemptFailed as error:
        print(json.dumps(error.receipt, indent=2, sort_keys=True))
        return 1
    except PermissionError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
