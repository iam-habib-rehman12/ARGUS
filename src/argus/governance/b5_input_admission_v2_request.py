"""Exact source-only preparation for a new metadata allowance, never a retry."""

import hashlib
import json
from pathlib import Path

from argus.governance import b5_input_admission as historical

REQUEST_ID = 'b5-matched-reference-input-admission-02-v2'
REQUEST_PATH = 'configs/evaluation/b5_matched_reference_input_admission_v2.json'
OUTPUT_DIRECTORY = 'outputs/b5_matched_reference_input_admission_v2'
APPROVAL_PATH = 'docs/audits/b5_input_admission_v2_2026_11_25/approval.json'
CLOSURE_PATH = 'docs/audits/b5_input_admission_activation_2026_11_19_v1/closure.json'
CLOSURE_SHA256 = '126315b214cdf466ae0ba91b1ff219064818eee1e081271ba781065f358dc78f'
CHECKPOINT = Path('D:/FYP/Argus/tmp/b5-readiness-source-checkpoint')
APPROVAL_QUESTION = (
    'Approve one new B5 v2 administrative metadata batch (grant '
    'b5-matched-reference-input-admission-02-v2), with at most one sequential '
    'content open per file: D:/FYP/Argus/data/splits/mimii_due_pump_primary_v1.csv '
    '(canonical LF SHA-256 80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e), '
    'including the four protected machine roles solely for CSV shape/routing and '
    'projection, exporting only source training normals, source calibration normals '
    'and source selection declarations; then '
    'D:/FYP/Argus/data/manifests/demand_noise_audio_audit_v1.csv '
    '(canonical LF SHA-256 38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034), '
    'explicitly including reserved evaluation-noise metadata before batch freeze, '
    'with outputs exclusively in D:/FYP/Argus/outputs/b5_matched_reference_input_admission_v2? '
    'The batch stops on first failure; invocation spends the allowance even before '
    'durable reservation, with no retry, refund, preliminary input hash read or '
    'reopening of previous/runtime outputs. This grants no audio, features, scores, '
    'training, threshold fitting, benchmark evaluation or protected machine audio access.'
)

# The approval seal is excluded to avoid a circular approval/request hash. It is
# the only source changed to pin the later actual human decision and to close
# execution. All executable wrapper/reader bytes are bound below before approval.
SOURCE_PATHS = historical.SOURCE_PATHS | {
    historical.PROPOSAL_PATH, CLOSURE_PATH,
    'configs/evaluation/b5_input_admission_diagnostics_v2.json',
    'configs/evaluation/b5_input_admission_reader_v2.json',
    'src/argus/governance/matched_reference_input_projection_v2.py',
    'src/argus/governance/matched_reference_input_diagnostics_v2.py',
    'src/argus/governance/matched_reference_input_read_v2.py',
    'src/argus/governance/b5_input_admission_v2_request.py',
    'src/argus/governance/b5_input_admission_v2_execution.py',
    'src/argus/models/matched_reference_preflight.py',
    'scripts/read_b5_matched_reference_inputs_v2.py',
}


def expected_request():
    request = historical.expected_request()
    request.update(schema_version=2, request_id=REQUEST_ID, prepared_date='2026-11-25',
                   status='PREPARED_AWAITING_NEW_METADATA_EXCEPTION_V2',
                   output_directory=OUTPUT_DIRECTORY,
                   reader_contract_id='b5-input-admission-reader-v2',
                   execution_wrapper_id='b5-input-admission-execution-v2',
                   approval_path=APPROVAL_PATH, approval_question=APPROVAL_QUESTION,
                   prior_grant_closure_path=CLOSURE_PATH, prior_grant_closure_sha256=CLOSURE_SHA256,
                   prior_real_failure_cause_established=False,
                   approval_seal_policy='only_later_actual_human_decision_pin_and_execution_closure',
                   checkpoint_directory=CHECKPOINT.as_posix())
    request['output_names'] = ['machine_inputs.json', 'noise_inputs.json'] + [
        REQUEST_ID + suffix for suffix in ('.debit.json', '.input_01.attempt.json', '.input_01.complete.json',
            '.input_02.attempt.json', '.input_02.complete.json', '.audit.json', '.outcome.prepared.json', '.outcome.json')]
    request['query_policy']['initial_report_delivery'] = 'returned_in_memory_once_without_runtime_rereads'
    request['query_policy']['pre_kernel_invocation_accounting'] = 'immutable_in_process_identity_then_operator_source_closure'
    return request


def source_bytes(root, relative):
    if relative not in SOURCE_PATHS | {REQUEST_PATH, APPROVAL_PATH}:
        raise ValueError('V2 inspector accepts fixed source paths only')
    path = root / relative
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError('V2 source binding missing or redirected')
    return path.read_bytes()


def inspect_request(root):
    """Inspect source evidence only, without even statting real metadata/outputs."""
    root = root.resolve()
    raw = source_bytes(root, REQUEST_PATH)
    record = json.loads(raw, object_pairs_hook=historical._unique_keys,
                        parse_constant=historical._reject_constant)
    expected = expected_request()
    if (type(record) is not dict or set(record) != set(expected) | {'source_bindings'}
            or historical._canonical({key: record[key] for key in expected}) != historical._canonical(expected)):
        raise ValueError('V2 request differs from the exact prepared scope')
    pins = record['source_bindings']
    if type(pins) is not dict or set(pins) != SOURCE_PATHS:
        raise ValueError('V2 request source inventory differs')
    for relative, pin in pins.items():
        if type(pin) is not str or hashlib.sha256(source_bytes(root, relative)).hexdigest() != pin:
            raise ValueError('V2 request source binding differs: ' + relative)
    historical.inspect_b5_input_admission_request(root)
    closure_raw = source_bytes(root, CLOSURE_PATH)
    closure = json.loads(closure_raw)
    if (hashlib.sha256(closure_raw).hexdigest() != CLOSURE_SHA256
            or closure['execution_closed_in_both_source_copies'] is not True
            or closure['remaining_batch_attempts'] != 0 or closure['retry_permitted'] is not False):
        raise ValueError('Prior grant closure must remain unchanged and spent')
    return {'schema_version': 2, 'status': 'SOURCE_ONLY_V2_PREPARATION_NOT_APPROVED',
            'request_id': REQUEST_ID, 'request_sha256': hashlib.sha256(raw).hexdigest(),
            'source_bindings': pins, 'inputs': record['inputs'], 'output_directory': OUTPUT_DIRECTORY,
            'query_policy': record['query_policy'], 'limits': record['limits'],
            'prior_grant_remains_closed': True, 'real_metadata_or_runtime_outputs_inspected': False,
            'new_attempt_created': False}
