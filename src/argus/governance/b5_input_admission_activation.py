"""Byte-bound activation of the owner's one-attempt administrative exception.

This grants only the two already specified metadata buffers, not audio or a
real model experiment. The historical pending request remains unchanged.
Execution is fixed to the original checkout; source inspection is read-only.
An invoked attempt is never refunded. The operator seals this source version
after the single invocation, including failures before durable reservation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import tomllib

from argus.governance import b5_input_admission as pending
from argus.governance.matched_reference_input_projection import ArchiveRoleBinding
from argus.governance.matched_reference_input_read import (
    MatchedReferenceInputAttemptUnavailable, MatchedReferenceInputReadBinding,
    MatchedReferenceInputReadFailed, read_bound_matched_reference_inputs_once,
)
from argus.models.matched_reference_preflight import CONFIG_PATH, inspect_b5_software_preflight

ORIGINAL_ROOT_TEXT = 'D:/FYP/Argus'
PROJECT_ROOT = Path(ORIGINAL_ROOT_TEXT)
SOURCE_CHECKPOINT = Path('D:/FYP/Argus/tmp/b5-readiness-source-checkpoint')
APPROVAL_PATH = 'docs/audits/b5_input_admission_activation_2026_11_19_v1/approval.json'
APPROVAL_SHA256 = '2965c76eec7dd0b57eb4ac005181f8e358fafafede3a645f4991205288a68c89'
REQUEST_SHA256 = '3a02e162723b5b9ee86f7e54c9f2cf3af740ee6a168e00b577d1fe7b868a4d3e'
REQUEST_DOCUMENT_PATH = 'docs/b5_matched_reference_input_admission.md'
REQUEST_DOCUMENT_SHA256 = '1f84acfcf8823cff0215e6aae3e1fe90ae7aba4910aea75d50c4ab7ba6d93d4f'
PREPARATION_VERIFICATION_PATH = 'docs/environment/b5_input_admission_preparation_v1_verification_2026_11_18.json'
PREPARATION_VERIFICATION_SHA256 = 'f73dc540a49b9a74a462356690ab144164a48f0cdf3525582dd74f72c44d584b'
TESTED_SOURCE_COMMIT = '08cc6db9b2180b171b04fea858d1714bee90642e'
APPROVAL_SOURCE_PATHS = pending.SOURCE_PATHS | {
    pending.PROPOSAL_PATH, REQUEST_DOCUMENT_PATH, PREPARATION_VERIFICATION_PATH}
# Sealed to True by the operator after the one approved invocation. Reopening
# requires a new human grant and reviewed source, never a runtime flag.
EXECUTION_CLOSED = False
_INVOKED_ROOTS: set[str] = set()
_INVOCATION_LOCK = Lock()


class B5InputAdmissionExecutionFailed(ValueError):
    """Retained initial failure/accounting; no runtime reread or refund."""

    def __init__(self, outcome_json: str):
        self.outcome_json = outcome_json
        super().__init__('Approved metadata invocation failed; attempt spent, no retry permitted')


def _source_bytes(root: Path, relative: str) -> bytes:
    if relative not in APPROVAL_SOURCE_PATHS | {APPROVAL_PATH}:
        raise ValueError('Activation inspector accepts fixed source paths only')
    path = root / relative
    if path.is_symlink() or path.resolve() != path:
        raise ValueError('Activation source cannot be redirected through links')
    if not path.is_file():
        raise ValueError('Activation source file missing')
    return path.read_bytes()


def inspect_approved_b5_input_admission(root: Path) -> dict[str, object]:
    """Verify the direct decision and old snapshot without data/runtime access."""
    root = root.resolve()
    raw = _source_bytes(root, APPROVAL_PATH)
    if hashlib.sha256(raw).hexdigest() != APPROVAL_SHA256:
        raise ValueError('Metadata approval SHA-256 mismatch; edits cannot grant access')
    record = json.loads(raw, object_pairs_hook=pending._unique_keys, parse_constant=pending._reject_constant)
    expected_query = {'approved_batch_attempt_allowance': 1, 'maximum_input_content_open_attempts': 2,
        'maximum_opens_per_input': 1, 'sequential_stop_on_first_input_failure': True,
        'failures_spend_attempt': True, 'refunds': False, 'retries': 0,
        'later_reinspection_or_reanalysis': 'requires_separate_scope_and_accounting'}
    if (record['schema_version'] != 1 or record['grant_id'] != pending.REQUEST_ID
            or record['original_project_root'] != ORIGINAL_ROOT_TEXT
            or record['output_directory'] != pending.OUTPUT_DIRECTORY
            or record['request_path'] != pending.PROPOSAL_PATH or record['request_sha256'] != REQUEST_SHA256
            or record['request_document_path'] != REQUEST_DOCUMENT_PATH
            or record['request_document_sha256'] != REQUEST_DOCUMENT_SHA256
            or record['tested_source_snapshot_commit'] != TESTED_SOURCE_COMMIT
            or record['verification_sha256'] != PREPARATION_VERIFICATION_SHA256
            or record['conversation_evidence']['exact_reply'] != 'yes'
            or pending._canonical(record['query_policy']) != pending._canonical(expected_query)):
        raise ValueError('Metadata approval differs from the original human scope and snapshot')
    hashes = record['source_bindings']
    if type(hashes) is not dict or set(hashes) != APPROVAL_SOURCE_PATHS:
        raise ValueError('Metadata approval source inventory differs')
    for relative, digest in hashes.items():
        source = _source_bytes(root, relative)
        if type(digest) is not str or hashlib.sha256(source).hexdigest() != digest:
            raise ValueError('Approved source SHA-256 mismatch: ' + relative)
    if (hashes[pending.PROPOSAL_PATH] != REQUEST_SHA256
            or hashes[REQUEST_DOCUMENT_PATH] != REQUEST_DOCUMENT_SHA256
            or hashes[PREPARATION_VERIFICATION_PATH] != PREPARATION_VERIFICATION_SHA256):
        raise ValueError('Metadata approval changed its tested request or document')
    request = pending.inspect_b5_input_admission_request(root)
    if request['request_sha256'] != REQUEST_SHA256:
        raise ValueError('Approved pending request bytes differ')
    specs = pending.expected_request()
    if (pending._canonical(record['approved_input_specs']) != pending._canonical(specs['inputs'])
            or record['approved_output_names'] != specs['output_names']
            or record['approved_scope']['shared_protected_machine_metadata_for_shape_routing_and_projection'] is not True
            or record['approved_scope']['reserved_evaluation_noise_metadata_before_batch_freeze'] is not True
            or record['approved_scope']['audio_noise_waveforms_features_scores_or_training'] is not False
            or record['limits']['real_experiment_query_budget'] != 0):
        raise ValueError('Metadata approval cannot broaden inputs, output names or real-experiment authority')
    return {'schema_version': 1, 'status': 'APPROVED_METADATA_SCOPE_SOURCE_VERIFIED',
        'approval_path': APPROVAL_PATH, 'approval_sha256': APPROVAL_SHA256,
        'request_sha256': REQUEST_SHA256, 'grant_id': pending.REQUEST_ID,
        'original_project_root': ORIGINAL_ROOT_TEXT, 'output_directory': pending.OUTPUT_DIRECTORY,
        'approved_input_specs': record['approved_input_specs'], 'source_bindings': dict(hashes),
        'approved_batch_attempt_allowance': 1, 'data_content_read_by_inspector': False,
        'runtime_accounting_inspected': False, 'execution_closed_in_this_source': EXECUTION_CLOSED,
        'new_attempt_created_by_inspector': False, 'gate0_passed': False, 'real_experiment_query_budget': 0}


def verify_activation_source_checkpoint(root: Path, original_preflight: dict) -> dict[str, object]:
    """Tie original execution bytes to the current clean source-only checkout."""
    snapshot = inspect_b5_software_preflight(SOURCE_CHECKPOINT, require_committed=True)
    if set(snapshot['source_hashes']) != set(original_preflight['source_hashes']):
        raise ValueError('Original and clean source checkpoint inventories differ')
    for relative in snapshot['source_hashes']:
        if relative == CONFIG_PATH:
            # The two retained CRLF source files have different raw-byte pins,
            # so their per-checkout preflight source tables necessarily differ.
            original_config = tomllib.loads((root / relative).read_text(encoding='utf-8'))
            checkpoint_config = tomllib.loads((SOURCE_CHECKPOINT / relative).read_text(encoding='utf-8'))
            if {k: v for k, v in original_config.items() if k != 'sources'} != {
                k: v for k, v in checkpoint_config.items() if k != 'sources'}:
                raise ValueError('Execution/checkpoint preflight configuration scope differs')
            continue
        original_raw = (root / relative).read_bytes()
        committed_raw = (SOURCE_CHECKPOINT / relative).read_bytes()
        if relative in {'pyproject.toml', 'src/argus/__init__.py'}:
            original_raw = original_raw.replace(b'\r\n', b'\n')
        if original_raw != committed_raw:
            raise ValueError('Execution bytes differ from clean activation source: ' + relative)
    return {'producing_commit': snapshot['producing_commit'], 'working_tree_clean': True,
        'all_sources_match_producing_commit': True, 'source_binding_count': len(snapshot['source_hashes'])}


def read_approved_b5_input_admission_once(root: Path, *, execute: bool = False):
    """Invoke the fixed metadata grant once; never construct a new destination."""
    if execute is not True:
        raise ValueError('Approved metadata execution requires literal --execute confirmation')
    if EXECUTION_CLOSED:
        raise MatchedReferenceInputAttemptUnavailable('The approved metadata grant is closed; no retry permitted')
    if not isinstance(root, Path) or root != PROJECT_ROOT or '..' in root.parts:
        raise ValueError('Metadata execution is bound to D:/FYP/Argus; copied checkouts are review-only')
    if root.resolve() != root or root.is_symlink():
        raise ValueError('Original metadata execution root cannot be redirected')
    # Authority is authenticated before treating an invocation as a grant use.
    approval = inspect_approved_b5_input_admission(root)
    # The caller may use Windows casing aliases; the immutable grant root is
    # the one invocation identity after Path equality has authenticated it.
    key = PROJECT_ROOT.as_posix()
    with _INVOCATION_LOCK:
        if key in _INVOKED_ROOTS:
            raise MatchedReferenceInputAttemptUnavailable('The metadata grant was already invoked; no retry permitted')
        _INVOKED_ROOTS.add(key)
    stage = 'reserved_destination_check'
    try:
        if os.path.lexists(root / pending.OUTPUT_DIRECTORY):
            raise MatchedReferenceInputAttemptUnavailable('Metadata destination already reserved; no retry permitted')
        stage = 'source_environment_preflight'
        preflight = inspect_b5_software_preflight(root)
        stage = 'clean_activation_source_checkpoint_verification'
        verify_activation_source_checkpoint(root, preflight)
        stage = 'fixed_archive_role_binding'
        role_source = tomllib.loads(_source_bytes(root, pending.ARCHIVE_ROLE_CONFIG).decode('utf-8'))
        roles = ArchiveRoleBinding(tuple(role_source['archive_groups']['training']),
            tuple(role_source['archive_groups']['evaluation']), pending.ARCHIVE_ROLE_CONFIG_SHA256)
        binding = MatchedReferenceInputReadBinding(pending.REQUEST_ID, root / pending.SPLIT_PATH,
            pending.SPLIT_CANONICAL_SHA256, root / pending.NOISE_PATH, pending.NOISE_CANONICAL_SHA256,
            'b5-matched-reference-input-admission-01-v1:approval-sha256:' + approval['approval_sha256'],
            root / pending.OUTPUT_DIRECTORY, roles)
        stage = 'approved_two_file_kernel_invocation'
        return read_bound_matched_reference_inputs_once(binding)
    except (MatchedReferenceInputReadFailed, MatchedReferenceInputAttemptUnavailable):
        raise
    except Exception:
        # No additional runtime destination or output inspection. An invoked
        # preflight/reservation failure still spends the human attempt; source
        # closure follows even if no durable receipt could be written.
        outcome = {'schema_version': 1, 'grant_id': pending.REQUEST_ID,
            'status': 'FAILED_ATTEMPT_SPENT_BEFORE_METADATA_CONTENT_OPEN', 'batch_attempts_spent': 1,
            'input_content_open_attempts': 0, 'input_indices_content_open_attempted': [],
            'packages_admitted': False, 'failure_stage': stage, 'refund': False, 'retry_permitted': False}
        raise B5InputAdmissionExecutionFailed(pending._canonical(outcome)) from None
