"""Review the paired fit prerequisites without opening runtime artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from argus.governance import b5_training_noise_verification as noise
    from argus.governance.b5_waveform_verification import _source_bytes
    from argus.governance.matched_reference_admitted_packages import _pinned_object
    from argus.models.matched_reference_fit_runner import PAIRED_SEEDS, RUNNER_ID

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-committed", action="store_true")
    args = parser.parse_args()
    plan = noise.inspect_scope(ROOT, require_committed=args.require_committed)
    noise_closure_path = Path(noise.APPROVAL_PATH).with_name("closure.json")
    noise_closure_sha = "f02ca2439c8a827b098a84e200c7d6f9cfe54f3118edd0e0c8e60704ea113fa9"
    training = _pinned_object(_source_bytes(ROOT, noise_closure_path), noise_closure_sha,
                              "Training noise closure")
    machine = _pinned_object(_source_bytes(ROOT, noise.MACHINE_CLOSURE), noise.MACHINE_CLOSURE_SHA256,
                             "Machine closure")
    if (training["scope_sha256"] != plan["scope_sha256"]
            or any(not record["source_execution_closed"] or record["initial_outcome"]["status"] != "COMPLETED"
                   for record in (training, machine))
            or plan["scope"]["paired_comparison_plan"]["recipe"]["paired_seeds"] != list(PAIRED_SEEDS)):
        raise ValueError("Fit prerequisites differ from closed evidence and the paired recipe")
    print(json.dumps({
        "runner_id": RUNNER_ID,
        "runner_sha256": hashlib.sha256(
            _source_bytes(ROOT, "src/argus/models/matched_reference_fit_runner.py")
        ).hexdigest(),
        "producing_commit": plan["producing_commit"],
        "working_tree_clean": plan["working_tree_clean"],
        "plan_sha256": plan["scope_sha256"],
        "machine_lineage_sha256": machine["initial_outcome"]["result_sha256"],
        "training_noise_lineage_sha256": training["initial_outcome"]["result_sha256"],
        "paired_seeds": list(PAIRED_SEEDS),
        "required_frozen_states": 6,
        "real_fit_authorized": False,
        "reserved_evaluation_authorized": False,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
