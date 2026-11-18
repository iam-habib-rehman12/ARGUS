"""Source-only request for a new B5 administrative metadata stage.

The adopted descriptive amendment grants no content access. This version is
deliberately unable to execute the pending request; editing a caller flag or
proposal cannot activate it. A later attributable, byte-bound human decision
and separately reviewed activation are required before the read kernel runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib

PROJECT_ROOT = Path('D:/FYP/Argus')
REQUEST_ID = 'b5-matched-reference-input-admission-01-v1'
PROPOSAL_PATH = 'configs/evaluation/b5_matched_reference_input_admission_v1.json'
ADOPTED_SCOPE_PATH = 'docs/audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.json'
ADOPTED_SCOPE_SHA256 = '8f6421133365ed6632d158f090c60b947d25844fb35ee432da58deb012246141'
PROTOCOL_PROPOSAL_PATH = 'docs/audits/b5_selection_readiness_2026_11_18_v1/protocol_disposition_draft.md'
PROTOCOL_PROPOSAL_SHA256 = '84c9c9e9254ce6abe97865790b1fdb27acf1ee7141ff5db7273e2555bc8104e4'
LEGACY_SOURCE_CONFIG = 'configs/experiments/due_demand_b5_augmentation_v1.toml'
ARCHIVE_ROLE_CONFIG = 'configs/data/demand_archive_roles_v1.toml'
ARCHIVE_ROLE_CONFIG_SHA256 = '6e1fb300d3eac5200963132aa53d312f5b5d1188c570a0ffe2da8cf00c9b7640'
SPLIT_PATH = 'data/splits/mimii_due_pump_primary_v1.csv'
SPLIT_CANONICAL_SHA256 = '80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e'
NOISE_PATH = 'data/manifests/demand_noise_audio_audit_v1.csv'
NOISE_CANONICAL_SHA256 = '38254cec2d41e104ce2852b20630cc5b4514a44093576bae6b02f000dd349034'
OUTPUT_DIRECTORY = 'outputs/b5_matched_reference_input_admission_v1'
SOURCE_PATHS = frozenset({
    'AGENTS.md', ADOPTED_SCOPE_PATH, PROTOCOL_PROPOSAL_PATH, LEGACY_SOURCE_CONFIG,
    ARCHIVE_ROLE_CONFIG, 'docs/noise_source_registry.md',
    'configs/data/demand_noise_audio_audit_v1.toml',
    'configs/splits/mimii_due_pump_primary_v1.toml',
    'src/argus/data/split.py', 'src/argus/data/demand_noise_audio_audit.py',
    'src/argus/data/audio_audit.py', 'src/argus/data/manifest.py',
    'src/argus/audio/mimii_demand_dataset.py', 'src/argus/audio/due_demand_augmentation.py',
    'src/argus/governance/matched_reference_input_projection.py',
    'src/argus/governance/matched_reference_input_read.py',
    'src/argus/governance/selection_metadata_read.py',
    'src/argus/governance/b5_input_admission.py', 'scripts/review_b5_input_admission.py',
})


class B5InputAdmissionNotApproved(ValueError):
    """The pending request cannot be executed by this source version."""


def expected_request() -> dict[str, object]:
    """Exact fixed scope; source hashes are supplied as review evidence only."""
    return {
        'schema_version': 1, 'request_id': REQUEST_ID,
        'status': 'PREPARED_AWAITING_NEW_METADATA_EXCEPTION',
        'prepared_date': '2026-11-18', 'original_project_root': PROJECT_ROOT.as_posix(),
        'adopted_descriptive_scope_path': ADOPTED_SCOPE_PATH,
        'adopted_descriptive_scope_sha256': ADOPTED_SCOPE_SHA256,
        'inputs': [
            {'ordinal': 1, 'path': SPLIT_PATH, 'canonical_lf_sha256': SPLIT_CANONICAL_SHA256,
             'byte_capacity': 64 * 1024 * 1024,
             'proposed_exception': 'one_shared_split_metadata_read_including_four_protected_machine_roles_before_projection',
             'export_roles': ['model_train_source_normal', 'threshold_calibration_source', 'model_selection_source'],
             'normal_only_export_roles': ['model_train_source_normal', 'threshold_calibration_source'],
             'protected_rows_values_or_role_summaries_exported': False},
            {'ordinal': 2, 'path': NOISE_PATH, 'canonical_lf_sha256': NOISE_CANONICAL_SHA256,
             'byte_capacity': 64 * 1024 * 1024,
             'proposed_exception': 'one_training_and_reserved_evaluation_noise_metadata_read_before_batch_freeze',
             'archive_role_source': ARCHIVE_ROLE_CONFIG,
             'archive_role_source_sha256': ARCHIVE_ROLE_CONFIG_SHA256,
             'audio_channel_selection_or_listening': False},
        ],
        'output_directory': OUTPUT_DIRECTORY,
        'output_names': ['machine_inputs.json', 'noise_inputs.json', REQUEST_ID + '.debit.json',
            REQUEST_ID + '.input_01.attempt.json', REQUEST_ID + '.input_01.complete.json',
            REQUEST_ID + '.input_02.attempt.json', REQUEST_ID + '.input_02.complete.json',
            REQUEST_ID + '.audit.json', REQUEST_ID + '.outcome.prepared.json', REQUEST_ID + '.outcome.json'],
        'query_policy': {'proposed_batch_attempt_allowance': 1, 'approved_batch_attempt_allowance': 0,
            'maximum_input_content_open_attempts': 2, 'maximum_opens_per_input': 1,
            'exclusive_output_directory_reservation': True, 'durable_debit_before_any_input_open': True,
            'failure_before_durable_reservation': 'stop_without_input_open_or_retry; no_human_attempt_refund',
            'sequential_stop_on_first_input_failure': True, 'failures_spend_reserved_attempt': True,
            'refunds': False, 'retries': 0, 'preliminary_input_hash_or_inventory_reads': False,
            'input_hash_parse_and_projection_from_same_read_buffer': True,
            'durable_prepared_outcome_before_atomic_no_replace_success_publication': True,
            'initial_report_delivery': 'returned_in_memory_under_proposed_stage',
            'later_content_reinspection_or_reanalysis': 'requires_separate_scope_and_accounting'},
        'limits': {'new_metadata_exception_approved': False, 'real_metadata_execution_enabled': False,
            'prior_spent_grants_renewed': False, 'audio_noise_waveform_or_score_access': False,
            'protected_machine_audio_access': False, 'training_or_threshold_fitting': False,
            'real_metrics_or_inference': False, 'real_experiment_query_budget': 0,
            'gate0_passed': False, 'global_protocol_frozen': False,
            'existing_csv_loader_or_data_receipt_reads': False},
        'provenance_limits': {
            'pins_are_source_declarations_until_checked_from_authorized_buffers': True,
            'machine_sample_bounds_and_headers_present_in_split': False,
            'physical_recording_session_machine_id_inferred': False,
            'protected_vs_exported_duplicate_isolation_verified_by_projection': False,
            'underlying_audio_identity_or_independence_verified': False,
            'noise_holdout_is_verified_unseen_environment': False},
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate input-admission request key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('Non-finite input-admission request value')


def _canonical(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _source_bytes(root: Path, relative: str) -> bytes:
    if relative not in SOURCE_PATHS | {PROPOSAL_PATH}:
        raise ValueError('Input-admission inspector accepts source allowlist paths only')
    unresolved = root / relative
    if unresolved.is_symlink() or unresolved.resolve() != unresolved:
        raise ValueError('Input-admission source cannot be redirected through links')
    if not unresolved.is_file():
        raise ValueError('Input-admission source file missing')
    return unresolved.read_bytes()


def inspect_b5_input_admission_request(root: Path) -> dict[str, object]:
    """Inspect source/config only; never open/stat data or runtime ledgers."""
    root = root.resolve()
    raw = _source_bytes(root, PROPOSAL_PATH)
    record = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    expected = expected_request()
    if (type(record) is not dict or set(record) != set(expected) | {'source_bindings'}
            or _canonical({key: record[key] for key in expected}) != _canonical(expected)):
        raise ValueError('Input-admission request changed its fixed scope, inputs or pending authority')
    hashes = record['source_bindings']
    if type(hashes) is not dict or set(hashes) != SOURCE_PATHS:
        raise ValueError('Input-admission request source inventory differs')
    source = {}
    for relative, digest in hashes.items():
        source[relative] = _source_bytes(root, relative)
        if type(digest) is not str or hashlib.sha256(source[relative]).hexdigest() != digest:
            raise ValueError('Input-admission request source SHA-256 mismatch: ' + relative)
    if (hashes[ADOPTED_SCOPE_PATH] != ADOPTED_SCOPE_SHA256
            or hashes[PROTOCOL_PROPOSAL_PATH] != PROTOCOL_PROPOSAL_SHA256
            or hashes[ARCHIVE_ROLE_CONFIG] != ARCHIVE_ROLE_CONFIG_SHA256):
        raise ValueError('Input-admission research/source authority binding differs')
    adopted = json.loads(source[ADOPTED_SCOPE_PATH], object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    if (adopted.get('adopted') is not True
            or adopted.get('scope_adopted') != 'descriptive first comparison on exact fixed source-development panel'
            or adopted['authorization_limits']['new_metadata_access_authorised'] is not False
            or adopted['authorization_limits']['real_experiment_query_budget'] != 0):
        raise ValueError('Descriptive research choice cannot authorize the pending metadata request')
    legacy = tomllib.loads(source[LEGACY_SOURCE_CONFIG].decode('utf-8'))
    for key, path, digest in (
        ('split_csv', SPLIT_PATH, SPLIT_CANONICAL_SHA256),
        ('demand_audit_manifest', NOISE_PATH, NOISE_CANONICAL_SHA256),
        ('demand_archive_roles', ARCHIVE_ROLE_CONFIG, ARCHIVE_ROLE_CONFIG_SHA256),
    ):
        if legacy['inputs'][key + '_path'] != path or legacy['inputs'][key + '_sha256'] != digest:
            raise ValueError('Input-admission source-declared pin or path drifted')
    roles = tomllib.loads(source[ARCHIVE_ROLE_CONFIG].decode('utf-8'))
    if (set(roles) != {'schema_version', 'config_id', 'source', 'assignment', 'archive_groups'}
            or roles['schema_version'] != 1 or roles['config_id'] != 'due-demand-archive-roles-v1'
            or roles['source']['audit_manifest_csv'] != NOISE_PATH
            or roles['source']['audit_manifest_sha256'] != NOISE_CANONICAL_SHA256
            or roles['assignment']['evaluation_access'] != 'final_noise_evaluation_only_after_frozen_batch'):
        raise ValueError('Input-admission archive-role source drifted')
    training, evaluation = roles['archive_groups']['training'], roles['archive_groups']['evaluation']
    assignment = roles['assignment']
    ranked = sorted(training + evaluation, key=lambda digest: (
        hashlib.sha256((assignment['seed'] + '\0' + digest).encode()).hexdigest(), digest))
    if (assignment['algorithm'] != 'sha256(seed + NUL + archive_sha256), ascending digest'
            or len(set(training + evaluation)) != roles['source']['expected_archive_group_count']
            or len(training) != assignment['training_group_count']
            or len(evaluation) != assignment['evaluation_group_count']
            or training != ranked[:len(training)] or evaluation != ranked[len(training):]):
        raise ValueError('Input-admission archive assignment is not the fixed source partition')
    return {'schema_version': 1, 'status': 'SOURCE_ONLY_REVIEW_PENDING_NEW_METADATA_APPROVAL',
            'request_id': REQUEST_ID, 'request_path': PROPOSAL_PATH,
            'request_sha256': hashlib.sha256(raw).hexdigest(), 'source_bindings': hashes,
            'adopted_descriptive_scope_verified': True, 'fixed_input_paths_and_source_pins': record['inputs'],
            'declared_archive_role_counts': {'training': len(training), 'evaluation': len(evaluation)},
            'archive_role_counts_basis': 'source_configuration_only_not_fresh_inventory',
            'query_policy': record['query_policy'], 'limits': record['limits'],
            'input_data_content_read_by_inspector': False, 'runtime_ledger_or_output_inspected': False,
            'new_grant_or_attempt_created': False}


def read_approved_b5_inputs_once(root: Path, *, execute: bool = False):
    """Fail before all source/input/output I/O in the pending-authority version."""
    raise B5InputAdmissionNotApproved(
        'The two-file administrative metadata request is not approved; this version cannot execute it')
