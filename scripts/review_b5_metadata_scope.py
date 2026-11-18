"""Inspect the approved metadata scope and missing input; no input/read options."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from argus.governance.b5_metadata_access import inspect_approved_metadata_scope
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    preflight = inspect_b5_software_preflight(ROOT)
    assessment = inspect_approved_metadata_scope(ROOT)
    print(json.dumps({"schema_version": 1, "record_kind": "approved_b5_metadata_scope_review",
                      "software_preflight": preflight, "metadata_scope_assessment": assessment},
                     indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
