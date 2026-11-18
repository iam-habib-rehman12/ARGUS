"""Review the fixed metadata admission; --execute uses its approved sole read."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Spend the previously approved metadata read attempt")
    args = parser.parse_args()
    from argus.governance.selection_metadata_admission import (
        EXECUTION_RECEIPT_PATH, inspect_selection_metadata_admission, read_admitted_selection_metadata_once,
    )
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    if not args.execute:
        admission = inspect_selection_metadata_admission(ROOT)
        preflight = inspect_b5_software_preflight(ROOT)
        result = {"status": "SOURCE_ONLY_METADATA_ADMISSION_REVIEW", "admission": admission,
                  "source_binding_count": len(preflight["source_hashes"]), "working_tree_clean": preflight["working_tree_clean"],
                  "attempt_spent_by_this_review": False, "data_content_read_by_this_review": False}
    else:
        read = read_admitted_selection_metadata_once(ROOT, execute=True)
        audit = json.loads(read.execution_receipt_json)
        result = {"status": audit["status"], "metadata_attempts_spent": audit["metadata_attempts_spent"],
                  "administrative_export_attempts_spent": audit["administrative_export_attempts_spent"],
                  "structural_summary": audit["structural_summary"],
                  "metadata_report_path": audit["metadata_report_path"],
                  "metadata_report_sha256": audit["metadata_report_sha256"],
                  "execution_receipt_path": str(ROOT / EXECUTION_RECEIPT_PATH),
                  "execution_receipt_sha256": hashlib.sha256(read.execution_receipt_json.encode("utf-8")).hexdigest(),
                  "audio_noise_features_or_scores_read": False, "gate0_passed": False}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
