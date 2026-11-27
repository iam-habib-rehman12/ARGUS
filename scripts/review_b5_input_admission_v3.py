"""Review B5 v3 by default. Batch invocation requires sealed scope approval."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-committed", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    if args.execute:
        from argus.governance.b5_input_admission_v3_execution import execute_once
        from argus.governance.matched_reference_input_read import MatchedReferenceInputReadFailed

        try:
            result = execute_once(ROOT)
        except MatchedReferenceInputReadFailed as error:
            print(error.outcome_json)
            return 1
        except PermissionError as error:
            parser.error(str(error))
        print(result.outcome_json)
        return 0

    from argus.governance.b5_input_admission_v3_request import inspect_request

    result = inspect_request(ROOT, require_committed=args.require_committed)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
