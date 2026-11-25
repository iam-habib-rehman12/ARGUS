"""Prepared fixed-scope execution wrapper; real access stays disabled by seal."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Lock
import tomllib

from argus.governance import b5_input_admission_v2_request as request
from argus.governance import b5_input_admission_v2_seal as seal
from argus.governance.b5_input_admission import _canonical, _unique_keys, _reject_constant
from argus.governance.matched_reference_input_diagnostics_v2 import diagnostic_failure_record
from argus.governance.matched_reference_input_projection import ArchiveRoleBinding
from argus.governance.matched_reference_input_read_v2 import (
    MatchedReferenceInputReadBinding, MatchedReferenceInputReadFailed,
    MatchedReferenceInputAttemptUnavailable, read_bound_matched_reference_inputs_once,
)
from argus.models.matched_reference_preflight import CONFIG_PATH, inspect_b5_software_preflight

PROJECT_ROOT = Path('D:/FYP/Argus')
CHECKPOINT = request.CHECKPOINT
_INVOKED = set()
_LOCK = Lock()


class B5V2ExecutionFailed(ValueError):
    """Sanitized initial outcome, including failures before durable reservation."""
    def __init__(self, outcome_json):
        self.outcome_json = outcome_json
        super().__init__('V2 metadata invocation failed; allowance spent, no retry permitted')


def inspect_approval(root):
    """Require a source-pinned actual decision; pending seal refuses before I/O."""
    pin = seal.APPROVAL_SHA256
    if type(pin) is not str or re.fullmatch('[0-9a-f]{64}', pin) is None:
        raise PermissionError('B5 v2 metadata exception has not been approved; execution disabled')
    raw = request.source_bytes(root, request.APPROVAL_PATH)
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('V2 approval digest differs')
    decision = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    required = {'schema_version', 'approved', 'request_id', 'request_sha256', 'original_project_root',
                'output_directory', 'source_bindings', 'tested_checkpoint_commit', 'verification_path',
                'verification_sha256', 'conversation_evidence'}
    if (type(decision) is not dict or set(decision) != required or type(decision['schema_version']) is not int
            or decision['schema_version'] != 2 or decision['approved'] is not True
            or decision['request_id'] != request.REQUEST_ID
            or decision['original_project_root'] != request.historical.PROJECT_ROOT.as_posix()
            or decision['output_directory'] != request.OUTPUT_DIRECTORY):
        raise ValueError('V2 approval differs from the prepared scope')
    evidence = decision['conversation_evidence']
    if (type(evidence) is not dict or set(evidence) != {'actor', 'exact_question', 'exact_reply', 'decision_date'}
            or evidence['actor'] != 'Habib' or evidence['exact_question'] != request.APPROVAL_QUESTION
            or type(evidence['exact_reply']) is not str or evidence['exact_reply'].strip().lower() != 'yes'
            or type(evidence['decision_date']) is not str
            or re.fullmatch(r'\d{4}-\d{2}-\d{2}', evidence['decision_date']) is None):
        raise ValueError('V2 approval must preserve the direct human question and reply')
    prepared = request.inspect_request(root)
    if (decision['request_sha256'] != prepared['request_sha256']
            or decision['source_bindings'] != prepared['source_bindings']
            or type(decision['tested_checkpoint_commit']) is not str
            or re.fullmatch('[0-9a-f]{40}', decision['tested_checkpoint_commit']) is None):
        raise ValueError('V2 approval does not bind the tested request and source')
    verification_path = 'docs/environment/b5_input_admission_v2_preparation_2026_11_25.json'
    if decision['verification_path'] != verification_path:
        raise ValueError('V2 approval verification path differs')
    path = root / verification_path
    if path.is_symlink() or path.resolve() != path:
        raise ValueError('V2 verification source cannot be redirected')
    verification_raw = path.read_bytes()
    if hashlib.sha256(verification_raw).hexdigest() != decision['verification_sha256']:
        raise ValueError('V2 preparation verification digest differs')
    verification = json.loads(verification_raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    if (verification['status'] != 'V2_EXECUTION_PACKAGE_GENERATED_VERIFICATION_PASSED'
            or verification['request_sha256'] != prepared['request_sha256']
            or verification['tested_checkpoint_commit'] != decision['tested_checkpoint_commit']
            or verification['failures'] != 0 or verification['errors'] != 0 or verification['skipped'] != 0
            or verification['real_metadata_execution_enabled'] is not False):
        raise ValueError('V2 preparation verification cannot establish an approved source snapshot')
    # Check the exact approved source bytes against the tested commit without
    # ever materializing tracked data or archived runtime results.
    for relative, source_pin in prepared['source_bindings'].items():
        committed = subprocess.run(['git', 'show', decision['tested_checkpoint_commit'] + ':' + relative],
            cwd=CHECKPOINT, check=True, capture_output=True).stdout
        current = request.source_bytes(root, relative)
        if committed.replace(b'\r\n', b'\n') != current.replace(b'\r\n', b'\n'):
            raise ValueError('V2 source differs from its approved tested commit')
    return {**prepared, 'approval_sha256': pin, 'tested_checkpoint_commit': decision['tested_checkpoint_commit']}


def verify_checkpoint(root):
    """Require matching original bytes and a clean current producing checkout."""
    original = inspect_b5_software_preflight(root)
    checkpoint = inspect_b5_software_preflight(CHECKPOINT, require_committed=True)
    if set(original['source_hashes']) != set(checkpoint['source_hashes']):
        raise ValueError('V2 execution/checkpoint inventories differ')
    for relative in original['source_hashes']:
        if relative == CONFIG_PATH:
            left = tomllib.loads((root / relative).read_text(encoding='utf-8'))
            right = tomllib.loads((CHECKPOINT / relative).read_text(encoding='utf-8'))
            if {k: v for k, v in left.items() if k != 'sources'} != {k: v for k, v in right.items() if k != 'sources'}:
                raise ValueError('V2 execution/checkpoint environment or scope differs')
            continue
        left, right = (root / relative).read_bytes(), (CHECKPOINT / relative).read_bytes()
        if relative in {'pyproject.toml', 'src/argus/__init__.py'}:
            left = left.replace(b'\r\n', b'\n')
        if left != right:
            raise ValueError('V2 execution bytes differ from the clean checkpoint')
    return checkpoint


def execute_once(root, *, execute=False):
    """Invoke only the new fixed grant, after real human authority is pinned."""
    if seal.APPROVAL_SHA256 is None:
        raise PermissionError('B5 v2 metadata exception has not been approved; execution disabled')
    if seal.EXECUTION_CLOSED is not False:
        raise MatchedReferenceInputAttemptUnavailable('V2 metadata execution is closed; no retry permitted')
    if execute is not True or not isinstance(root, Path) or root != PROJECT_ROOT or '..' in root.parts:
        raise ValueError('V2 execution requires literal confirmation and the fixed original root')
    if root.resolve() != root or root.is_symlink():
        raise ValueError('V2 original root cannot be redirected')
    # Bind the invocation to the immutable grant, not caller casing or a path
    # inferred from the absence of runtime files. A fresh process requires the
    # operator's source closure; no wrapper infers a refund from missing files.
    with _LOCK:
        if request.REQUEST_ID in _INVOKED:
            raise MatchedReferenceInputAttemptUnavailable('V2 metadata grant already invoked; no retry permitted')
        _INVOKED.add(request.REQUEST_ID)
    stage = 'approved_source_scope_verification'
    try:
        approval = inspect_approval(root)
        stage = 'fixed_destination_identity_check'
        if os.path.lexists(root / request.OUTPUT_DIRECTORY):
            raise MatchedReferenceInputAttemptUnavailable('V2 destination already reserved; no retry permitted')
        stage = 'clean_source_environment_verification'
        verify_checkpoint(root)
        stage = 'fixed_source_archive_roles'
        roles = tomllib.loads(request.source_bytes(root, request.historical.ARCHIVE_ROLE_CONFIG).decode('utf-8'))
        binding = MatchedReferenceInputReadBinding(request.REQUEST_ID, root / request.historical.SPLIT_PATH,
            request.historical.SPLIT_CANONICAL_SHA256, root / request.historical.NOISE_PATH,
            request.historical.NOISE_CANONICAL_SHA256, request.REQUEST_ID + ':approval-sha256:' + approval['approval_sha256'],
            root / request.OUTPUT_DIRECTORY, ArchiveRoleBinding(tuple(roles['archive_groups']['training']),
                tuple(roles['archive_groups']['evaluation']), request.historical.ARCHIVE_ROLE_CONFIG_SHA256))
        stage = 'v2_two_input_kernel'
        return read_bound_matched_reference_inputs_once(binding)
    except MatchedReferenceInputReadFailed as error:
        outcome_json = error.outcome_json
    except Exception as error:
        outcome_json = _canonical({'schema_version': 2, 'contract_id': 'b5-input-admission-execution-v2',
            'grant_id': request.REQUEST_ID, 'status': 'FAILED_ATTEMPT_SPENT_BEFORE_METADATA_CONTENT_OPEN',
            'batch_attempts_spent': 1, 'input_content_open_attempts': 0, 'input_indices_content_open_attempted': [],
            'packages_admitted': False, 'failure_stage': stage, 'diagnostic': diagnostic_failure_record(error),
            'refund': False, 'retry_permitted': False})
    raise B5V2ExecutionFailed(outcome_json) from None
