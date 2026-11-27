"""Review the B5 training-noise scope or invoke its approved verification."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from argus.governance import b5_training_noise_verification as verification

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-committed", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = (verification.execute_approved(ROOT) if args.execute
                  else verification.inspect_scope(ROOT, require_committed=args.require_committed))
    except PermissionError as error:
        parser.error(str(error))
    except verification.TrainingNoiseVerificationFailed as error:
        print(json.dumps(error.report, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
