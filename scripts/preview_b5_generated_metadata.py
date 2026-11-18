"""Review hard-coded generated selection metadata; no input or execution options."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def generated_examples():
    """Construct software witnesses without a metadata file or recording source."""
    parents = []
    for unit in range(2):
        for section in ("00", "01", "02"):
            for label in ("normal", "anomaly"):
                parents.append({
                    "parent_id": f"synthetic:parent:{unit}:{section}:{label}",
                    "role": "model_selection_source", "domain": "source",
                    "section": section, "label": label,
                    "recording_id": f"synthetic:recording:{unit}:{section}:{label}",
                    "session_id": f"synthetic:session:{unit}",
                    "machine_id": f"synthetic:machine:{unit}",
                    "proposed_unit_id": f"synthetic:unit:{unit}",
                    "evidence_refs": [f"synthetic:evidence:{unit}:{section}:{label}"],
                    "relations": [],
                })
    complete = {"schema_version": 1, "mode": "generated_metadata_contract_only", "parents": parents}
    unknown = deepcopy(complete)
    unknown["parents"][0]["session_id"] = None
    unknown["parents"][0]["evidence_refs"] = []
    split = deepcopy(complete)
    split["parents"][0]["proposed_unit_id"] = "synthetic:unit:1"
    related = deepcopy(complete)
    related["parents"][0]["relations"] = [{
        "other_parent_id": parents[-1]["parent_id"], "kind": "related_channel",
        "evidence_ref": "synthetic:evidence:related-channel",
    }]
    related["parents"][0]["evidence_refs"].append("synthetic:evidence:related-channel")
    missing = deepcopy(complete)
    missing["parents"] = [row for row in missing["parents"] if not (row["section"] == "02" and row["label"] == "anomaly")]
    class_specific = deepcopy(complete)
    for row in class_specific["parents"]:
        row["proposed_unit_id"] = f"synthetic:unit:{row['label']}"
        row["machine_id"] = f"synthetic:machine:{row['label']}"
        row["session_id"] = f"synthetic:session:{row['label']}"
    return {
        "complete_cross_section_units": complete,
        "unknown_lineage_and_evidence": unknown,
        "split_known_session_and_machine": split,
        "related_channels_across_units": related,
        "missing_original_cell": missing,
        "class_specific_units": class_specific,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from argus.evaluation.generated_resampling_feasibility import analyze_generated_support
    from argus.governance.b5_contract import CONTRACT_PATH, load_and_assess_review_contract
    from argus.governance.b5_generated_metadata import review_generated_metadata
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight

    preflight = inspect_b5_software_preflight(ROOT)
    assessment = load_and_assess_review_contract(ROOT / CONTRACT_PATH, ROOT)
    raw = (ROOT / CONTRACT_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != assessment["configuration_sha256"]:
        raise ValueError("Review draft changed during metadata preview")
    replicates = json.loads(raw)["proposal"]["replicates"]
    examples = {}
    for name, payload in generated_examples().items():
        snapshot = review_generated_metadata(payload)
        review = snapshot.to_dict()
        examples[name] = {
            "metadata_review": review,
            "metadata_review_sha256": snapshot.sha256,
            "generated_feasibility": (
                analyze_generated_support(review["support_units"], replicates=replicates)
                if review["generated_support_complete"] else None
            ),
        }
    print(json.dumps({
        "schema_version": 1, "record_kind": "generated_b5_metadata_support_preview",
        "software_preflight": preflight, "review_contract_assessment": assessment,
        "examples": examples,
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
