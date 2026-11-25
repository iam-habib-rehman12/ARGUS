"""Source-only v2 scope review by default; unapproved --execute always refuses."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from argus.governance.b5_input_admission_v2_request import inspect_request
from argus.governance.b5_input_admission_v2_execution import execute_once, B5V2ExecutionFailed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(inspect_request(ROOT), sort_keys=True, indent=2))
        return 0
    try:
        result = execute_once(ROOT, execute=True)
    except B5V2ExecutionFailed as error:
        print(error.outcome_json)
        return 1
    # Initial delivery from returned buffers only. No output rereads or new
    # summaries over spent-grant packages are introduced by this CLI.
    print(json.dumps({'machine_package': json.loads(result.machine_package_bytes),
                      'noise_package': json.loads(result.noise_package_bytes),
                      **result.to_dict()}, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
