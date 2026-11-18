"""Review the fixed administrative grant; --execute spends its one attempt."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Use the already approved one-file metadata export")
    args = parser.parse_args()
    if args.execute and ROOT != Path("D:/FYP/Argus"):
        parser.error("The administrative grant is bound to D:/FYP/Argus; copied checkouts are review-only")
    from argus.governance.selection_sidecar_production import (
        EXECUTION_RECEIPT_PATH, export_approved_shared_split_once, inspect_administrative_export_approval,
    )
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    if not args.execute:
        approval = inspect_administrative_export_approval(ROOT)
        preflight = inspect_b5_software_preflight(ROOT)
        result = {"status": "APPROVED_SOURCE_ONLY_REVIEW", "approval": approval,
                  "data_content_read_by_this_review": False, "attempt_spent_by_this_review": False,
                  "execution_accounting_inspected": False,
                  "source_binding_count": len(preflight["source_hashes"]),
                  "working_tree_clean": preflight["working_tree_clean"], "gate0_passed": False}
    else:
        exported = export_approved_shared_split_once(ROOT, execute=True)
        # The returned audit contains no rows. Do not read any produced file.
        audit = json.loads(exported.execution_receipt_json)
        producer = audit["producer_receipt"]
        result = {"status": audit["status"], "administrative_attempts_spent": 1,
                  "approved_sidecar_read_attempts_spent": 0,
                  "selected_parent_count": producer["selected_parent_count"],
                  "source_raw_sha256": producer["source_raw_sha256"],
                  "source_canonical_lf_sha256": producer["source_canonical_lf_sha256"],
                  "source_byte_count": producer["source_byte_count"],
                  "sidecar_sha256": producer["sidecar_sha256"], "sidecar_byte_count": producer["sidecar_byte_count"],
                  "sidecar_path": audit["sidecar_path"], "execution_receipt_path": str(ROOT / EXECUTION_RECEIPT_PATH),
                  "protected_role_metadata_read_and_administratively_processed": True,
                  "audio_noise_features_or_scores_read": False, "gate0_passed": False}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
