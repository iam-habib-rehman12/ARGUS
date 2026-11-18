"""Preview only hard-coded generated grouping designs; no dataset input options."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from argus.evaluation.generated_resampling_feasibility import REQUIRED_CELLS, analyze_generated_support
    from argus.governance.b5_contract import CONTRACT_PATH, load_and_assess_review_contract
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight

    preflight = inspect_b5_software_preflight(ROOT)
    assessment = load_and_assess_review_contract(ROOT / CONTRACT_PATH, ROOT)
    raw = (ROOT / CONTRACT_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != assessment["configuration_sha256"]:
        raise ValueError("Review draft changed during preview")
    replicates = json.loads(raw)["proposal"]["replicates"]
    designs = {
        "cross_section_mixed_class_units": {f"synthetic:unit:{i}": REQUIRED_CELLS for i in range(2)},
        "class_specific_units": {
            f"synthetic:unit:{label}": tuple(cell for cell in REQUIRED_CELLS if cell.endswith(":" + label))
            for label in ("normal", "anomaly")},
        "cell_specific_units": {f"synthetic:unit:{cell}:{i}": (cell,) for cell in REQUIRED_CELLS for i in range(2)},
        "overlapping_units": {"synthetic:unit:all": REQUIRED_CELLS,
                              "synthetic:unit:first": REQUIRED_CELLS[:3], "synthetic:unit:last": REQUIRED_CELLS[3:]},
        "original_missing_cell": {f"synthetic:unit:{i}": REQUIRED_CELLS[:-1] for i in range(2)},
    }
    report = {"schema_version": 1, "record_kind": "generated_b5_support_feasibility_preview",
              "software_preflight": preflight, "review_contract_assessment": assessment,
              "designs": {name: analyze_generated_support(units, replicates=replicates) for name, units in designs.items()}}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
