"""Review the source-bound two-file B5 metadata request without content access."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Unavailable pending a new attributable metadata approval')
    args = parser.parse_args()
    if args.execute:
        parser.error('The new two-file metadata request is unapproved; execution is disabled')
    from argus.governance.b5_input_admission import inspect_b5_input_admission_request
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    request = inspect_b5_input_admission_request(ROOT)
    software = inspect_b5_software_preflight(ROOT)
    print(json.dumps({'request_review': request, 'source_binding_count': len(software['source_hashes']),
                      'working_tree_clean': software['working_tree_clean'],
                      'all_sources_match_producing_commit': software['all_sources_match_producing_commit'],
                      'data_content_opens_by_this_review': 0, 'attempts_spent_by_this_review': 0},
                     sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
