"""Review the administrative sidecar-export proposal; no real export option."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from argus.governance.selection_sidecar_production import inspect_administrative_export_proposal
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    preflight = inspect_b5_software_preflight(ROOT)
    proposal = inspect_administrative_export_proposal(ROOT)
    print(json.dumps({"software_preflight": preflight, "administrative_export_proposal": proposal},
                     sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
