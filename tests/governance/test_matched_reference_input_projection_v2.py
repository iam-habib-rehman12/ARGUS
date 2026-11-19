"""Generated typed classifications and unchanged v1 acceptance/output policy."""

from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import pytest

from argus.governance import matched_reference_input_projection as v1
from argus.governance import matched_reference_input_projection_v2 as v2
from argus.governance.matched_reference_input_diagnostics_v2 import (
    DiagnosticCode, InputAdmissionRejected, diagnostic_failure_record,
)
from tests.governance.test_matched_reference_input_projection import (
    canonical_sha, csv_bytes, digest, machine_rows, noise_row, noise_rows,
)

_PRIVATE = 'PRIVATE_SOURCE_SENTINEL_7da632bb'
_PROVENANCE = 'generated-fixture-evidence'


@pytest.fixture
def roles():
    return v1.ArchiveRoleBinding((digest('generated-train-archive'),),
                                 (digest('generated-eval-archive'),), digest('generated-role-config'))


def _machine(module, raw, *, pin=None, provenance=_PROVENANCE):
    return module.project_machine_inputs(raw, expected_canonical_sha256=canonical_sha(raw) if pin is None else pin,
                                         provenance_ref=provenance)


def _noise(module, raw, roles, *, pin=None, provenance=_PROVENANCE):
    return module.project_noise_inputs(raw, expected_canonical_sha256=canonical_sha(raw) if pin is None else pin,
                                       provenance_ref=provenance, archive_roles=roles)


def _machine_raw(rows=None, newline='\n'):
    return csv_bytes(v1.SPLIT_COLUMNS, machine_rows() if rows is None else rows, newline)


def _noise_raw(roles, rows=None, newline='\n'):
    return csv_bytes(v1.DEMAND_AUDIT_COLUMNS, noise_rows(roles) if rows is None else rows, newline)


def _assert_sanitized(operation, code):
    with pytest.raises(InputAdmissionRejected) as caught:
        operation()
    error = caught.value
    assert type(error) is InputAdmissionRejected
    assert error.code is code
    assert str(error) == code.value
    assert repr(error) == f'InputAdmissionRejected({code.value})'
    assert error.args == (code.value,)
    assert error.__cause__ is None
    assert error.__context__ is None
    formatted = ''.join(traceback.format_exception(error))
    outcome = json.dumps(diagnostic_failure_record(error), sort_keys=True)
    assert _PRIVATE not in str(error) + repr(error) + formatted + outcome
    assert json.loads(outcome) == {
        'schema_version': 2,
        'contract_id': 'b5-input-admission-diagnostics-v2',
        'status': 'REJECTED',
        'diagnostic_code': code.value,
        'source_values_or_exception_text_included': False,
        'access_permission_granted': False,
    }
    return error


def _without_file_io(operation):
    """Assert spies stayed unused even if the codec swallows a spy failure."""
    with ExitStack() as stack:
        spies = [stack.enter_context(patch(target, side_effect=AssertionError('File I/O')))
                 for target in ('builtins.open', 'io.open', 'os.open')]
        spies += [stack.enter_context(patch.object(Path, method, side_effect=AssertionError('File I/O')))
                  for method in ('open', 'read_bytes', 'read_text', 'write_bytes', 'write_text')]
        try:
            return operation()
        finally:
            for spy in spies:
                spy.assert_not_called()


def _assert_parity(expected, actual):
    assert type(expected) is type(actual) is v1.MatchedReferenceInputProjection
    assert actual.package_bytes == expected.package_bytes
    assert actual.receipt_json == expected.receipt_json
    assert actual.package_sha256 == expected.package_sha256
    receipt = json.loads(actual.receipt_json)
    for flag in ('upstream_file_io_performed_by_codec', 'output_file_io_performed_by_codec',
                 'access_permission_granted_by_codec', 'audio_bytes_verified',
                 'independence_verified', 'metrics_or_inference_computed'):
        assert receipt[flag] is False


def _reject_both(v1_operation, v2_operation, code):
    with pytest.raises(ValueError):
        _without_file_io(v1_operation)
    return _assert_sanitized(lambda: _without_file_io(v2_operation), code)


@pytest.mark.parametrize('newline', ['\n', '\r\n'])
@pytest.mark.parametrize('known_lineage', [False, True])
def test_machine_success_retains_v1_types_and_exact_package_receipt_bytes(newline, known_lineage):
    rows = machine_rows()
    if known_lineage:
        rows[0]['parent_recording_lineage'] = rows[1]['parent_recording_lineage'] = 'generated-known-parent'
    protected = dict.fromkeys(v1.SPLIT_COLUMNS, _PRIVATE)
    protected['split_role'] = 'final_target_test'
    rows.append(protected)
    raw = _machine_raw(rows, newline)
    expected, actual = _machine(v1, raw), _machine(v2, raw)
    assert type(actual) is v1.MatchedReferenceInputProjection
    assert actual.package_bytes == expected.package_bytes
    assert actual.receipt_json == expected.receipt_json
    assert actual.package_sha256 == expected.package_sha256


@pytest.mark.parametrize('mode', ['ordinary', 'near_full_scale', 'near_full_scale_unknown', 'evaluation_excluded'])
@pytest.mark.parametrize('newline', ['\n', '\r\n'])
def test_noise_success_retains_v1_types_and_exact_package_receipt_bytes(roles, mode, newline):
    rows = noise_rows(roles)
    if mode == 'near_full_scale':
        rows[0]['near_full_scale_candidate'] = 'true'
    elif mode == 'near_full_scale_unknown':
        rows[0]['near_full_scale_candidate'] = 'unknown'
    elif mode == 'evaluation_excluded':
        rows[2]['silent_candidate'] = 'unknown'
    raw = _noise_raw(roles, rows, newline)
    expected, actual = _noise(v1, raw, roles), _noise(v2, raw, roles)
    assert type(actual) is v1.MatchedReferenceInputProjection
    assert actual.package_bytes == expected.package_bytes
    assert actual.receipt_json == expected.receipt_json


def test_v1_dataclasses_and_policy_constants_are_reused(roles):
    assert v2.ArchiveRoleBinding is v1.ArchiveRoleBinding
    assert v2.MatchedReferenceInputProjection is v1.MatchedReferenceInputProjection
    for name in ('MAX_MACHINE_INPUT_BYTES', 'MAX_NOISE_INPUT_BYTES', 'MACHINE_ROLES', 'TRAIN_NOISE_ROLE',
                 'EVAL_NOISE_ROLE', 'SPLIT_COLUMNS', 'REQUIRED_ROLES', 'DEMAND_AUDIT_COLUMNS'):
        assert getattr(v2, name) is getattr(v1, name)
    assert v2.validate_archive_role_binding(roles) is None


@pytest.mark.parametrize('code', [
    DiagnosticCode.BUFFER_INVALID, DiagnosticCode.PIN_INVALID, DiagnosticCode.PROVENANCE_INVALID,
    DiagnosticCode.UTF8_INVALID, DiagnosticCode.DIGEST_MISMATCH, DiagnosticCode.SCHEMA_MISMATCH,
    DiagnosticCode.CSV_MALFORMED, DiagnosticCode.ROUTING_INVALID, DiagnosticCode.SEMANTICS_INVALID,
    DiagnosticCode.IDENTITY_CONFLICT, DiagnosticCode.MISSING_REQUIRED_CELL,
])
def test_machine_rejection_sites_supply_explicit_codes_without_private_values(code):
    raw, pin, provenance = _machine_raw(), None, _PROVENANCE
    if code is DiagnosticCode.BUFFER_INVALID:
        raw, pin = _PRIVATE, '0' * 64
    elif code is DiagnosticCode.PIN_INVALID:
        pin = _PRIVATE
    elif code is DiagnosticCode.PROVENANCE_INVALID:
        provenance = _PRIVATE + '\n'
    elif code is DiagnosticCode.UTF8_INVALID:
        raw, pin = _PRIVATE.encode() + b'\xff', '0' * 64
    elif code is DiagnosticCode.DIGEST_MISMATCH:
        pin = digest(_PRIVATE)
    elif code is DiagnosticCode.SCHEMA_MISMATCH:
        raw = raw.replace(b'file_id,', _PRIVATE.encode() + b',', 1)
    elif code is DiagnosticCode.CSV_MALFORMED:
        raw += b'"' + _PRIVATE.encode() + b'\n'
    elif code is DiagnosticCode.ROUTING_INVALID:
        rows = machine_rows()
        private = dict.fromkeys(v1.SPLIT_COLUMNS, _PRIVATE)
        rows.append(private)
        raw = _machine_raw(rows)
    elif code is DiagnosticCode.SEMANTICS_INVALID:
        rows = machine_rows()
        rows[0]['domain'] = _PRIVATE
        raw = _machine_raw(rows)
    elif code is DiagnosticCode.IDENTITY_CONFLICT:
        rows = machine_rows()
        rows[0]['file_id'] = rows[3]['file_id'] = _PRIVATE
        raw = _machine_raw(rows)
    elif code is DiagnosticCode.MISSING_REQUIRED_CELL:
        raw = _machine_raw(machine_rows()[:-1])
    if pin is None:
        pin = canonical_sha(raw)
    # The same invalid generated input remains rejected by the original policy.
    with pytest.raises(ValueError):
        _machine(v1, raw, pin=pin, provenance=provenance)
    _assert_sanitized(lambda: _machine(v2, raw, pin=pin, provenance=provenance), code)


@pytest.mark.parametrize('binding_change', ['digest', 'mutable_groups', 'overlap', 'config_id'])
def test_archive_binding_rejections_are_typed_at_the_binding_validation_site(roles, binding_change):
    if binding_change == 'digest':
        altered = replace(roles, role_config_sha256=_PRIVATE)
    elif binding_change == 'mutable_groups':
        altered = replace(roles, training_archive_sha256s=[_PRIVATE])
    elif binding_change == 'overlap':
        altered = replace(roles, evaluation_archive_sha256s=roles.training_archive_sha256s)
    else:
        altered = replace(roles, role_config_id=_PRIVATE)
    with pytest.raises(ValueError):
        v1.validate_archive_role_binding(altered)
    _assert_sanitized(lambda: v2.validate_archive_role_binding(altered), DiagnosticCode.ARCHIVE_BINDING_INVALID)


@pytest.mark.parametrize('field,value', [
    ('integrity_status', _PRIVATE), ('expected_file_sha256', _PRIVATE),
    ('sample_rate_hz', '8000'), ('duration_seconds', '1.5'), ('rms', _PRIVATE),
    ('near_full_scale_candidate', _PRIVATE), ('relative_path', 'data/raw/' + _PRIVATE + './fixture.wav'),
    ('silent_candidate', 'true'),
])
def test_noise_semantic_failures_retain_the_v1_rejection_policy_with_fixed_code(roles, field, value):
    rows = noise_rows(roles)
    rows[0][field] = value
    raw = _noise_raw(roles, rows)
    with pytest.raises(ValueError):
        _noise(v1, raw, roles)
    _assert_sanitized(lambda: _noise(v2, raw, roles), DiagnosticCode.SEMANTICS_INVALID)


def test_noise_inventory_and_identity_failures_are_distinguished(roles):
    rows = noise_rows(roles)
    rows[0]['archive_sha256'] = digest(_PRIVATE)
    raw = _noise_raw(roles, rows)
    _assert_sanitized(lambda: _noise(v2, raw, roles), DiagnosticCode.ARCHIVE_BINDING_INVALID)
    rows = noise_rows(roles)
    rows[2]['expected_file_sha256'] = rows[2]['observed_file_sha256'] = rows[0]['observed_file_sha256']
    raw = _noise_raw(roles, rows)
    _assert_sanitized(lambda: _noise(v2, raw, roles), DiagnosticCode.IDENTITY_CONFLICT)


def test_cross_dataset_declared_byte_conflict_is_distinct_and_success_still_matches_v1(roles):
    machine = _machine(v1, _machine_raw())
    noise = _noise(v1, _noise_raw(roles), roles)
    assert v1.validate_machine_noise_byte_isolation(machine, noise) is None
    assert v2.validate_machine_noise_byte_isolation(machine, noise) is None
    rows = noise_rows(roles)
    rows[2]['expected_file_sha256'] = rows[2]['observed_file_sha256'] = machine_rows()[0]['file_sha256']
    noisy_overlap = _noise(v1, _noise_raw(roles, rows), roles)
    with pytest.raises(ValueError):
        v1.validate_machine_noise_byte_isolation(machine, noisy_overlap)
    _assert_sanitized(lambda: v2.validate_machine_noise_byte_isolation(machine, noisy_overlap),
                      DiagnosticCode.CROSS_DATASET_CONFLICT)


def test_unexpected_failures_are_generic_without_message_matching_or_exception_chaining(monkeypatch):
    def implementation_fault(*args, **kwargs):
        # Deliberately resemble a known old rejection; never classify this text.
        raise ValueError('Metadata columns differ from the exact source schema: ' + _PRIVATE)
    monkeypatch.setattr(v2, '_finish', implementation_fault)
    raw = _machine_raw()
    _assert_sanitized(lambda: _machine(v2, raw), DiagnosticCode.INTERNAL_ERROR)


def test_typed_rejection_code_args_and_message_are_immutable():
    raw = _machine_raw()
    error = _assert_sanitized(lambda: _machine(v2, raw, pin=_PRIVATE), DiagnosticCode.PIN_INVALID)
    for field, value in (('code', DiagnosticCode.INTERNAL_ERROR), ('_code', DiagnosticCode.INTERNAL_ERROR),
                         ('args', (_PRIVATE,))):
        with pytest.raises(AttributeError):
            setattr(error, field, value)


def test_success_and_rejection_use_only_generated_buffers_without_file_io(roles):
    machine_raw, noise_raw = _machine_raw(), _noise_raw(roles)
    with patch.object(Path, 'open', side_effect=AssertionError('File I/O')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('File I/O')), \
            patch('builtins.open', side_effect=AssertionError('File I/O')):
        machine = _machine(v2, machine_raw)
        noise = _noise(v2, noise_raw, roles)
        assert v2.validate_machine_noise_byte_isolation(machine, noise) is None
        with pytest.raises(InputAdmissionRejected) as caught:
            _machine(v2, machine_raw, pin=_PRIVATE)
        assert caught.value.code is DiagnosticCode.PIN_INVALID


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'])
def test_discarded_machine_rows_and_calibration_anomalies_keep_exact_v1_outputs(newline):
    rows = machine_rows()
    for role in ('normal_validation_source', 'reserved_target_adaptation_normal',
                 'final_source_test', 'final_target_test'):
        row = dict.fromkeys(v1.SPLIT_COLUMNS, _PRIVATE)
        row['split_role'] = role
        rows.append(row)
    calibration = dict.fromkeys(v1.SPLIT_COLUMNS, _PRIVATE)
    calibration.update(split_role='threshold_calibration_source', condition_label='anomaly')
    rows.append(calibration)
    raw = _machine_raw(rows, newline)
    expected = _without_file_io(lambda: _machine(v1, raw))
    actual = _without_file_io(lambda: _machine(v2, raw))
    _assert_parity(expected, actual)
    package, receipt = json.loads(actual.package_bytes), json.loads(actual.receipt_json)
    assert len(package['records']) == receipt['projected_parent_count'] == 12
    assert _PRIVATE not in actual.package_bytes.decode() + actual.receipt_json
    assert package['protected_role_routing_only'] is True
    assert receipt['protected_rows_values_or_counts_forwarded'] is False
    assert receipt['cross_protected_identity_isolation_verified'] is False


def test_lf_and_crlf_share_canonical_package_but_preserve_raw_receipts(roles):
    for raw_lf, raw_crlf, project in (
        (_machine_raw(), _machine_raw(newline='\r\n'), lambda module, raw: _machine(module, raw)),
        (_noise_raw(roles), _noise_raw(roles, newline='\r\n'),
         lambda module, raw: _noise(module, raw, roles)),
    ):
        results = {}
        for newline, raw in (('lf', raw_lf), ('crlf', raw_crlf)):
            expected = _without_file_io(lambda: project(v1, raw))
            actual = _without_file_io(lambda: project(v2, raw))
            _assert_parity(expected, actual)
            results[newline] = actual
        assert results['lf'].package_bytes == results['crlf'].package_bytes
        lf, crlf = (json.loads(results[key].receipt_json) for key in ('lf', 'crlf'))
        assert lf['source_canonical_lf_sha256'] == crlf['source_canonical_lf_sha256']
        assert lf['source_raw_sha256'] != crlf['source_raw_sha256']
        assert lf['source_byte_count'] < crlf['source_byte_count']


@pytest.mark.parametrize('row_index', range(12))
def test_every_required_machine_role_section_class_cell_remains_required(row_index):
    rows = machine_rows()
    rows.pop(row_index)
    raw = _machine_raw(rows)
    _reject_both(lambda: _machine(v1, raw), lambda: _machine(v2, raw),
                 DiagnosticCode.MISSING_REQUIRED_CELL)


@pytest.mark.parametrize('field,value', [
    ('domain', _PRIVATE), ('section', '03'), ('condition_label', _PRIVATE),
    ('condition_label', 'anomaly'), ('provided_partition', 'source_test'),
    ('task_role', 'test'), ('access_class', 'development'), ('file_id', ''),
    ('file_id', _PRIVATE + '\n'), ('file_sha256', _PRIVATE),
    ('parent_recording_lineage', _PRIVATE + '\n'),
    ('exact_duplicate_group_id', 'unknown'), ('exact_duplicate_group_id', 'not_provided'),
    ('exact_duplicate_group_id', _PRIVATE),
    ('relative_path', '../' + _PRIVATE + '.wav'),
    ('relative_path', 'D:/' + _PRIVATE + '.wav'),
    ('relative_path', 'data/raw/./' + _PRIVATE + '.wav'),
    ('relative_path', 'data/raw/' + _PRIVATE + '.env'),
    ('relative_path', 'data/raw/folder./' + _PRIVATE + '.wav'),
    ('relative_path', 'data/raw/folder /' + _PRIVATE + '.wav'),
    ('relative_path', 'data/raw/CON.wav'),
    ('relative_path', 'data/raw/COM1/' + _PRIVATE + '.wav'),
    ('relative_path', 'data/raw/' + _PRIVATE + '?.wav'),
])
def test_machine_semantic_and_path_validation_sites_keep_v1_rejections(field, value):
    rows = machine_rows()
    rows[0][field] = value
    raw = _machine_raw(rows)
    _reject_both(lambda: _machine(v1, raw), lambda: _machine(v2, raw),
                 DiagnosticCode.SEMANTICS_INVALID)


@pytest.mark.parametrize('field', ['file_id', 'file_sha256', 'relative_path',
                                   'parent_recording_lineage', 'exact_duplicate_group_id'])
def test_machine_identity_alias_and_cross_role_lineage_sites_are_distinct(field):
    rows = machine_rows()
    # Calibration and selection allow declared duplicate groups, so this reaches
    # the cross-role identity check rather than the training-only none rule.
    left, right = 3, 6
    if field in {'parent_recording_lineage', 'exact_duplicate_group_id'}:
        rows[left][field] = _PRIVATE
    rows[right][field] = rows[left][field]
    if field == 'relative_path':
        rows[right][field] = rows[right][field].upper().replace('DATA/RAW/', 'data/raw/')
    raw = _machine_raw(rows)
    _reject_both(lambda: _machine(v1, raw), lambda: _machine(v2, raw),
                 DiagnosticCode.IDENTITY_CONFLICT)


@pytest.mark.parametrize('field', ['parent_recording_lineage', 'exact_duplicate_group_id'])
def test_machine_same_role_known_groups_preserve_declarations_without_independence(field):
    rows = machine_rows()
    rows[3][field] = rows[4][field] = 'generated-known-group'
    raw = _machine_raw(rows)
    expected = _without_file_io(lambda: _machine(v1, raw))
    actual = _without_file_io(lambda: _machine(v2, raw))
    _assert_parity(expected, actual)
    assert sum(row[field] == 'generated-known-group'
               for row in json.loads(actual.package_bytes)['records']) == 2
    assert json.loads(actual.receipt_json)['physical_relationship_completeness_verified'] is False


@pytest.mark.parametrize('kind', ['machine', 'noise'])
@pytest.mark.parametrize('site', ['empty', 'wrong_type', 'capacity', 'pin', 'provenance', 'utf8',
                                  'digest', 'header', 'row_width', 'syntax'])
def test_buffer_validation_sites_classify_identically_without_reading_files(roles, monkeypatch, kind, site):
    raw = _machine_raw() if kind == 'machine' else _noise_raw(roles)
    pin, provenance = None, _PROVENANCE
    if site == 'empty':
        raw, pin, code = b'', '0' * 64, DiagnosticCode.BUFFER_INVALID
    elif site == 'wrong_type':
        raw, pin, code = bytearray(raw), '0' * 64, DiagnosticCode.BUFFER_INVALID
    elif site == 'capacity':
        capacity = 'MAX_MACHINE_INPUT_BYTES' if kind == 'machine' else 'MAX_NOISE_INPUT_BYTES'
        monkeypatch.setattr(v1, capacity, len(raw) - 1)
        monkeypatch.setattr(v2, capacity, len(raw) - 1)
        code = DiagnosticCode.BUFFER_INVALID
    elif site == 'pin':
        pin, code = _PRIVATE, DiagnosticCode.PIN_INVALID
    elif site == 'provenance':
        provenance, code = _PRIVATE + '\n', DiagnosticCode.PROVENANCE_INVALID
    elif site == 'utf8':
        raw, pin, code = _PRIVATE.encode() + b'\xff', '0' * 64, DiagnosticCode.UTF8_INVALID
    elif site == 'digest':
        pin, code = digest(_PRIVATE), DiagnosticCode.DIGEST_MISMATCH
    elif site == 'header':
        raw = raw.replace(b'file_id,', _PRIVATE.encode() + b',', 1)
        code = DiagnosticCode.SCHEMA_MISMATCH
    elif site == 'row_width':
        raw += _PRIVATE.encode() + b',extra\n'
        code = DiagnosticCode.SCHEMA_MISMATCH
    else:
        raw += b'"' + _PRIVATE.encode() + b'\n'
        code = DiagnosticCode.CSV_MALFORMED
    if pin is None:
        pin = canonical_sha(raw)
    def project(module):
        if kind == 'machine':
            return _machine(module, raw, pin=pin, provenance=provenance)
        return _noise(module, raw, roles, pin=pin, provenance=provenance)
    _reject_both(lambda: project(v1), lambda: project(v2), code)


@pytest.mark.parametrize('field', ['silent_candidate', 'digital_endpoint_hit', 'is_exact_duplicate'])
@pytest.mark.parametrize('value', ['true', 'unknown'])
def test_noise_training_stop_and_evaluation_exclusion_preserve_v1_asymmetry(roles, field, value):
    rows = noise_rows(roles)
    rows[0][field] = value
    raw = _noise_raw(roles, rows)
    _reject_both(lambda: _noise(v1, raw, roles), lambda: _noise(v2, raw, roles),
                 DiagnosticCode.SEMANTICS_INVALID)
    rows[0][field], rows[2][field] = 'false', value
    raw = _noise_raw(roles, rows)
    expected = _without_file_io(lambda: _noise(v1, raw, roles))
    actual = _without_file_io(lambda: _noise(v2, raw, roles))
    _assert_parity(expected, actual)
    excluded = next(row for row in json.loads(actual.package_bytes)['records']
                    if row['file_id'] == rows[2]['file_id'])
    assert excluded[field] == value
    assert excluded['eligible_under_carried_forward_rule'] is False
    assert excluded['eligibility_exclusion_reasons'] == [field]
    assert json.loads(actual.receipt_json)['eligible_candidate_counts'][v1.EVAL_NOISE_ROLE] == 1


@pytest.mark.parametrize('warning', ['true', 'false', 'unknown'])
@pytest.mark.parametrize('historical', ['true', 'false', 'unknown'])
def test_noise_warning_and_historical_admission_are_preserved_without_authority(roles, warning, historical):
    rows = noise_rows(roles)
    rows[0]['near_full_scale_candidate'] = warning
    rows[0]['admitted_for_augmentation'] = historical
    rows[0]['duplicate_across_archives'] = 'unknown'
    raw = _noise_raw(roles, rows)
    expected = _without_file_io(lambda: _noise(v1, raw, roles))
    actual = _without_file_io(lambda: _noise(v2, raw, roles))
    _assert_parity(expected, actual)
    declared = next(row for row in json.loads(actual.package_bytes)['records']
                    if row['file_id'] == rows[0]['file_id'])
    assert declared['near_full_scale_candidate'] == warning
    assert declared['admitted_for_augmentation'] == historical
    assert declared['duplicate_across_archives'] == 'unknown'
    assert declared['eligible_under_carried_forward_rule'] is True
    assert declared['eligibility_exclusion_reasons'] == []
    receipt = json.loads(actual.receipt_json)
    assert receipt['historical_admission_flags_preserved'] is True
    assert receipt['near_full_scale_warning_preserved_without_exclusion'] is True
    assert receipt['channels_selected_or_mixed'] is False


@pytest.mark.parametrize('field,value', [
    ('file_id', _PRIVATE + '\n'), ('source_version', ''), ('archive_name', ''),
    ('candidate_status', _PRIVATE + '\n'), ('archive_relative_path', '../' + _PRIVATE),
    ('archive_member_path', 'D:/' + _PRIVATE), ('expected_file_sha256', _PRIVATE),
    ('observed_file_sha256', 'f' * 64), ('expected_size_bytes', '0'), ('observed_size_bytes', '32043'),
    ('expected_crc32', _PRIVATE), ('observed_crc32', '123456ac'),
    ('integrity_status', 'unknown'), ('decode_status', 'unreadable'),
    ('container', _PRIVATE), ('compression_type', _PRIVATE), ('sample_width_bytes', '1'),
    ('bit_depth', '8'), ('pcm_subtype', _PRIVATE), ('channel_count', '2'),
    ('sample_rate_hz', '8000'), ('frame_count', '0'), ('sample_count', '15999'),
    ('decoded_audio_bytes', '2'), ('duration_seconds', '1.5'), ('duration_seconds', _PRIVATE),
    ('peak_absolute', '-1'), ('peak_fraction_full_scale', 'nan'),
    ('rms', _PRIVATE), ('rms_fraction_full_scale', 'inf'),
    ('admitted_for_augmentation', _PRIVATE), ('near_full_scale_candidate', _PRIVATE),
    ('duplicate_across_archives', _PRIVATE), ('silent_candidate', _PRIVATE),
    ('digital_endpoint_hit', _PRIVATE), ('is_exact_duplicate', _PRIVATE),
])
def test_noise_identity_integrity_dimension_level_and_flag_sites_keep_v1_rejections(roles, field, value):
    rows = noise_rows(roles)
    rows[0][field] = value
    raw = _noise_raw(roles, rows)
    _reject_both(lambda: _noise(v1, raw, roles), lambda: _noise(v2, raw, roles),
                 DiagnosticCode.SEMANTICS_INVALID)


@pytest.mark.parametrize('change', ['wrong_type', 'empty', 'invalid_hash', 'duplicate_hash',
                                    'missing_eval', 'mutable_eval', 'invalid_config_hash'])
def test_archive_binding_direct_validation_keeps_v1_rejections(roles, change):
    if change == 'wrong_type':
        altered = {'role_config_id': _PRIVATE}
    elif change == 'empty':
        altered = replace(roles, training_archive_sha256s=())
    elif change == 'invalid_hash':
        altered = replace(roles, training_archive_sha256s=(_PRIVATE,))
    elif change == 'duplicate_hash':
        altered = replace(roles, training_archive_sha256s=roles.training_archive_sha256s * 2)
    elif change == 'missing_eval':
        altered = replace(roles, evaluation_archive_sha256s=())
    elif change == 'mutable_eval':
        altered = replace(roles, evaluation_archive_sha256s=list(roles.evaluation_archive_sha256s))
    else:
        altered = replace(roles, role_config_sha256=_PRIVATE)
    _reject_both(lambda: v1.validate_archive_role_binding(altered),
                 lambda: v2.validate_archive_role_binding(altered), DiagnosticCode.ARCHIVE_BINDING_INVALID)


@pytest.mark.parametrize('change,code', [
    ('unassigned_archive', DiagnosticCode.ARCHIVE_BINDING_INVALID),
    ('missing_archive', DiagnosticCode.ARCHIVE_BINDING_INVALID),
    ('no_eligible_evaluation', DiagnosticCode.MISSING_REQUIRED_CELL),
    ('duplicate_id', DiagnosticCode.IDENTITY_CONFLICT),
    ('path_case_alias', DiagnosticCode.IDENTITY_CONFLICT),
    ('member_case_alias', DiagnosticCode.IDENTITY_CONFLICT),
    ('archive_name_conflict', DiagnosticCode.IDENTITY_CONFLICT),
    ('archive_path_conflict', DiagnosticCode.IDENTITY_CONFLICT),
    ('cross_archive_path_alias', DiagnosticCode.IDENTITY_CONFLICT),
    ('eligible_same_role_bytes', DiagnosticCode.IDENTITY_CONFLICT),
    ('cross_role_bytes', DiagnosticCode.IDENTITY_CONFLICT),
    ('cross_role_excluded_bytes', DiagnosticCode.IDENTITY_CONFLICT),
])
def test_noise_inventory_identity_and_byte_conflicts_keep_v1_rejections(roles, change, code):
    rows = noise_rows(roles)
    if change == 'unassigned_archive':
        rows[0]['archive_sha256'] = digest(_PRIVATE)
    elif change == 'missing_archive':
        rows = rows[:2]
    elif change == 'no_eligible_evaluation':
        rows[2]['silent_candidate'] = rows[3]['silent_candidate'] = 'unknown'
    elif change == 'duplicate_id':
        rows[1]['file_id'] = rows[0]['file_id'] = _PRIVATE
    elif change == 'path_case_alias':
        rows[1]['relative_path'] = rows[0]['relative_path'].replace('generated-train', 'GENERATED-TRAIN')
    elif change == 'member_case_alias':
        rows[1]['archive_member_path'] = rows[0]['archive_member_path'].upper()
    elif change == 'archive_name_conflict':
        rows[1]['archive_name'] = _PRIVATE
    elif change == 'archive_path_conflict':
        rows[1]['archive_relative_path'] = 'data/raw/generated/' + _PRIVATE + '.zip'
    elif change == 'cross_archive_path_alias':
        rows[2]['archive_relative_path'] = rows[0]['archive_relative_path'].upper().replace('DATA/RAW/', 'data/raw/')
    else:
        index = 1 if change == 'eligible_same_role_bytes' else 2
        rows[index]['expected_file_sha256'] = rows[index]['observed_file_sha256'] = rows[0]['observed_file_sha256']
        if change == 'cross_role_excluded_bytes':
            rows[index]['is_exact_duplicate'] = 'unknown'
    raw = _noise_raw(roles, rows)
    _reject_both(lambda: _noise(v1, raw, roles), lambda: _noise(v2, raw, roles), code)


@pytest.mark.parametrize('excluded_index', [2, 3])
def test_evaluation_ineligible_duplicate_bytes_preserve_existing_same_role_policy(roles, excluded_index):
    rows = noise_rows(roles)
    rows[3]['expected_file_sha256'] = rows[3]['observed_file_sha256'] = rows[2]['observed_file_sha256']
    rows[excluded_index]['silent_candidate'] = 'unknown'
    raw = _noise_raw(roles, rows)
    expected = _without_file_io(lambda: _noise(v1, raw, roles))
    actual = _without_file_io(lambda: _noise(v2, raw, roles))
    _assert_parity(expected, actual)
    assert json.loads(actual.receipt_json)['eligible_candidate_counts'][v1.EVAL_NOISE_ROLE] == 1


def test_all_generated_archive_siblings_and_expanded_inventory_retain_v1_roles(roles):
    expanded = replace(roles, training_archive_sha256s=roles.training_archive_sha256s + (digest('generated-train-extra'),),
                       evaluation_archive_sha256s=roles.evaluation_archive_sha256s + (digest('generated-eval-extra'),))
    rows = [noise_row(archive, f'generated-sibling-{role}-{index}-{sibling}')
            for role, archives in (('train', expanded.training_archive_sha256s),
                                   ('evaluation', expanded.evaluation_archive_sha256s))
            for index, archive in enumerate(archives) for sibling in range(2)]
    raw = _noise_raw(expanded, rows)
    expected = _without_file_io(lambda: _noise(v1, raw, expanded))
    actual = _without_file_io(lambda: _noise(v2, raw, expanded))
    _assert_parity(expected, actual)
    for row in json.loads(actual.package_bytes)['records']:
        role = v1.TRAIN_NOISE_ROLE if row['archive_sha256'] in expanded.training_archive_sha256s else v1.EVAL_NOISE_ROLE
        assert row['pool_role'] == role


@pytest.mark.parametrize('change,code', [
    ('wrong_type', DiagnosticCode.BUFFER_INVALID),
    ('wrong_machine_kind', DiagnosticCode.SCHEMA_MISMATCH),
    ('wrong_noise_kind', DiagnosticCode.SCHEMA_MISMATCH),
    ('invalid_machine_hash', DiagnosticCode.SEMANTICS_INVALID),
    ('invalid_noise_hash', DiagnosticCode.SEMANTICS_INVALID),
    ('declared_overlap', DiagnosticCode.CROSS_DATASET_CONFLICT),
])
def test_cross_dataset_validation_sites_keep_v1_rejections_without_io(roles, change, code):
    machine = _machine(v1, _machine_raw())
    noise = _noise(v1, _noise_raw(roles), roles)
    machine_package, noise_package = json.loads(machine.package_bytes), json.loads(noise.package_bytes)
    if change == 'wrong_type':
        machine = {'package_bytes': _PRIVATE}
    elif change == 'wrong_machine_kind':
        machine_package['package_kind'] = _PRIVATE
    elif change == 'wrong_noise_kind':
        noise_package['package_kind'] = _PRIVATE
    elif change == 'invalid_machine_hash':
        machine_package['records'][0]['file_sha256'] = _PRIVATE
    elif change == 'invalid_noise_hash':
        noise_package['records'][0]['observed_file_sha256'] = _PRIVATE
    else:
        noise_package['records'][0]['observed_file_sha256'] = machine_package['records'][0]['file_sha256']
    if change != 'wrong_type':
        machine = replace(machine, package_bytes=json.dumps(machine_package).encode())
    noise = replace(noise, package_bytes=json.dumps(noise_package).encode())
    _reject_both(lambda: v1.validate_machine_noise_byte_isolation(machine, noise),
                 lambda: v2.validate_machine_noise_byte_isolation(machine, noise), code)


@pytest.mark.parametrize('site', ['machine_finish', 'noise_finish', 'csv_reader', 'string_io',
                                  'decode_stage', 'noise_identity', 'canonical_json', 'isolation_json'])
def test_unknown_implementation_faults_never_classify_source_text_or_keep_decoder_context(roles, monkeypatch, site):
    raw_machine, raw_noise = _machine_raw(), _noise_raw(roles)
    machine, noise = _machine(v1, raw_machine), _noise(v1, raw_noise, roles)
    def implementation_fault(*args, **kwargs):
        if site == 'decode_stage':
            raise UnicodeDecodeError('utf-8', _PRIVATE.encode() + b'\xff', 0, 1, _PRIVATE)
        if site == 'csv_reader':
            raise v2.csv.Error('Metadata columns differ from the exact source schema: ' + _PRIVATE)
        raise ValueError('PIN_INVALID UTF8_INVALID Metadata columns differ from the exact source schema: ' + _PRIVATE)
    target, attribute = {
        'machine_finish': (v2, '_finish'), 'noise_finish': (v2, '_finish'),
        'csv_reader': (v2.csv, 'reader'), 'string_io': (v2, 'StringIO'),
        'decode_stage': (v2, '_csv'), 'noise_identity': (v2, '_noise_identity'),
        'canonical_json': (v2, '_canonical'), 'isolation_json': (v2.json, 'loads'),
    }[site]
    def operation():
        # Reset shared standard-library patches before formatting the safe
        # exception and failure JSON; only the codec call is under the fault.
        with monkeypatch.context() as scoped:
            scoped.setattr(target, attribute, implementation_fault)
            with pytest.raises(InputAdmissionRejected) as caught:
                if site == 'isolation_json':
                    _without_file_io(lambda: v2.validate_machine_noise_byte_isolation(machine, noise))
                elif site in {'noise_finish', 'noise_identity'}:
                    _without_file_io(lambda: _noise(v2, raw_noise, roles))
                else:
                    _without_file_io(lambda: _machine(v2, raw_machine))
        raise caught.value
    _assert_sanitized(operation, DiagnosticCode.INTERNAL_ERROR)


@pytest.mark.parametrize('malformed', ['invalid_json', 'missing_records', 'wrong_container'])
def test_unrecognized_in_memory_package_faults_are_generic_and_sanitized(roles, malformed):
    machine = _machine(v1, _machine_raw())
    noise = _noise(v1, _noise_raw(roles), roles)
    if malformed == 'invalid_json':
        raw = b'{' + _PRIVATE.encode()
    elif malformed == 'missing_records':
        raw = json.dumps({'package_kind': 'matched_reference_machine_input_declarations',
                          'private': _PRIVATE}).encode()
    else:
        raw = json.dumps([_PRIVATE]).encode()
    machine = replace(machine, package_bytes=raw)
    _assert_sanitized(lambda: _without_file_io(lambda: v2.validate_machine_noise_byte_isolation(machine, noise)),
                      DiagnosticCode.INTERNAL_ERROR)
