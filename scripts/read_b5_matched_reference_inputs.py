"""Review the approved metadata grant; --execute invokes its single attempt."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    from argus.governance.b5_input_admission_activation import (
        PROJECT_ROOT, B5InputAdmissionExecutionFailed, EXECUTION_CLOSED,
        inspect_approved_b5_input_admission, read_approved_b5_input_admission_once)
    from argus.governance.matched_reference_input_read import (
        MatchedReferenceInputReadFailed, MatchedReferenceInputAttemptUnavailable)
    if not args.execute:
        result = inspect_approved_b5_input_admission(ROOT)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0
    if ROOT != PROJECT_ROOT or EXECUTION_CLOSED:
        parser.error('Metadata execution is bound to the original root and an unspent grant')
    try:
        read = read_approved_b5_input_admission_once(ROOT, execute=True)
    except (B5InputAdmissionExecutionFailed, MatchedReferenceInputReadFailed) as error:
        result = json.loads(error.outcome_json)
        print(json.dumps({'initial_failure_delivery': result, 'new_audio_or_training_access': False},
                         sort_keys=True, indent=2, allow_nan=False))
        return 1
    except MatchedReferenceInputAttemptUnavailable:
        print(json.dumps({'status': 'GRANT_OR_DESTINATION_ALREADY_RESERVED_NO_RETRY',
                          'input_content_opens_by_this_invocation': 0, 'retry_permitted': False}))
        return 1
    # Everything below uses returned bytes. No input/package/audit is reopened.
    machine = json.loads(read.machine_package_bytes)
    noise = json.loads(read.noise_package_bytes)
    audit, outcome = json.loads(read.audit_json), json.loads(read.outcome_json)
    cells = Counter((r['split_role'], r['section'], r['condition_label']) for r in machine['records'])
    unknowns = Counter(field for r in machine['records'] for field in (
        'parent_recording_lineage', 'exact_duplicate_group_id')
        if r[field].strip().lower() in {'', 'unknown', 'not_provided', 'none'})
    result = {'status': outcome['status'], 'batch_attempts_spent': outcome['batch_attempts_spent'],
        'input_content_open_attempts': outcome['input_content_open_attempts'],
        'input_indices_read_completed': outcome['input_indices_read_completed'],
        'machine_parent_count': len(machine['records']),
        'machine_cell_counts': [{'role': k[0], 'section': k[1], 'condition': k[2], 'parents': v}
                               for k, v in sorted(cells.items())],
        'machine_unknown_declaration_counts': dict(unknowns),
        'noise_parent_count': len(noise['records']),
        'noise_eligible_counts': audit['noise_projection']['eligible_candidate_counts'],
        'noise_ineligible_count': sum(not r['eligible_under_carried_forward_rule'] for r in noise['records']),
        'machine_package_path': audit['machine_package_path'], 'noise_package_path': audit['noise_package_path'],
        'machine_package_sha256': audit['machine_package_sha256'], 'noise_package_sha256': audit['noise_package_sha256'],
        'audit_sha256': hashlib.sha256(read.audit_json.encode()).hexdigest(),
        'outcome_sha256': hashlib.sha256(read.outcome_json.encode()).hexdigest(),
        'independence_or_audio_identity_verified': False, 'new_audio_or_training_access': False,
        'initial_delivery_from_returned_buffers': True, 'output_rereads': 0}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
