"""Generated/source-only checks for the pending two-file request boundary."""

import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest

from argus.governance import b5_input_admission as admission

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def source_fixture(tmp_path):
    for relative in admission.SOURCE_PATHS:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
    request = admission.expected_request()
    request['source_bindings'] = {
        p: hashlib.sha256((tmp_path / p).read_bytes()).hexdigest() for p in sorted(admission.SOURCE_PATHS)}
    path = tmp_path / admission.PROPOSAL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request), encoding='utf-8')
    return tmp_path, path, request


def test_source_review_does_not_open_or_stat_data_or_live_accounting(source_fixture):
    root, _, _ = source_fixture
    originals = {name: getattr(Path, name) for name in ('read_bytes', 'exists', 'is_file', 'is_symlink', 'resolve')}
    visited = []
    def checked(method):
        def spy(path, *args, **kwargs):
            if path != root:
                relative = path.relative_to(root).as_posix()
                assert relative in admission.SOURCE_PATHS | {admission.PROPOSAL_PATH}
            visited.append((method, path))
            return originals[method](path, *args, **kwargs)
        return spy
    with patch.object(Path, 'read_bytes', checked('read_bytes')), \
            patch.object(Path, 'exists', checked('exists')), \
            patch.object(Path, 'is_file', checked('is_file')), \
            patch.object(Path, 'is_symlink', checked('is_symlink')), \
            patch.object(Path, 'resolve', checked('resolve')):
        result = admission.inspect_b5_input_admission_request(root)
    assert result['adopted_descriptive_scope_verified'] is True
    assert result['input_data_content_read_by_inspector'] is False
    assert result['runtime_ledger_or_output_inspected'] is False
    assert result['new_grant_or_attempt_created'] is False
    assert result['query_policy']['approved_batch_attempt_allowance'] == 0
    assert result['declared_archive_role_counts'] == {'training': 10, 'evaluation': 7}
    assert visited


@pytest.mark.parametrize('root', [ROOT, admission.PROJECT_ROOT, Path('D:/generated-copy')])
@pytest.mark.parametrize('execute', [False, True, 1, 'true'])
def test_pending_admission_cannot_be_activated_and_stops_before_all_io(root, execute):
    with patch.object(Path, 'read_bytes', side_effect=AssertionError('Source/content read')), \
            patch.object(Path, 'resolve', side_effect=AssertionError('Root/path inspected')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch.object(Path, 'open', side_effect=AssertionError('Content or ledger opened')), \
            patch('builtins.open', side_effect=AssertionError('File opened')), \
            pytest.raises(admission.B5InputAdmissionNotApproved, match='cannot execute'):
        admission.read_approved_b5_inputs_once(root, execute=execute)


@pytest.mark.parametrize('field,value', [
    ('status', 'APPROVED'), ('original_project_root', 'D:/generated-copy'),
    ('output_directory', 'outputs/new-ledger'), ('schema_version', True),
    ('adopted_descriptive_scope_sha256', '0' * 64),
])
def test_top_level_request_changes_cannot_grant_or_redirect_access(source_fixture, field, value):
    root, path, payload = source_fixture
    payload[field] = value
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='fixed scope'):
        admission.inspect_b5_input_admission_request(root)


@pytest.mark.parametrize('parent,field,value', [
    ('limits', 'new_metadata_exception_approved', True),
    ('limits', 'real_metadata_execution_enabled', True),
    ('limits', 'audio_noise_waveform_or_score_access', True),
    ('limits', 'real_experiment_query_budget', 1),
    ('query_policy', 'approved_batch_attempt_allowance', 1),
    ('query_policy', 'maximum_input_content_open_attempts', 3),
    ('query_policy', 'retries', 1), ('query_policy', 'refunds', True),
    ('provenance_limits', 'underlying_audio_identity_or_independence_verified', True),
])
def test_nested_readiness_flags_are_not_permission(source_fixture, parent, field, value):
    root, path, payload = source_fixture
    payload[parent][field] = value
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='fixed scope'):
        admission.inspect_b5_input_admission_request(root)


@pytest.mark.parametrize('ordinal', [0, 1])
@pytest.mark.parametrize('field,value', [('path', 'data/other.csv'), ('canonical_lf_sha256', '0' * 64),
                                        ('byte_capacity', 1), ('ordinal', 3)])
def test_input_list_is_exactly_bound_before_content_access(source_fixture, ordinal, field, value):
    root, path, payload = source_fixture
    payload['inputs'][ordinal][field] = value
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='fixed scope'):
        admission.inspect_b5_input_admission_request(root)


def test_request_cannot_add_data_source_binding(source_fixture):
    root, path, payload = source_fixture
    payload['source_bindings']['data/protected.csv'] = '0' * 64
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='source inventory'):
        admission.inspect_b5_input_admission_request(root)


def test_source_drift_is_detected_without_rebinding_human_evidence(source_fixture):
    root, _, _ = source_fixture
    target = root / 'src/argus/governance/matched_reference_input_projection.py'
    target.write_text('# Generated changed source\n', encoding='utf-8')
    with pytest.raises(ValueError, match='source SHA-256 mismatch'):
        admission.inspect_b5_input_admission_request(root)


@pytest.mark.parametrize('relative', [admission.ADOPTED_SCOPE_PATH, admission.PROTOCOL_PROPOSAL_PATH,
                                    admission.ARCHIVE_ROLE_CONFIG])
def test_source_repinning_cannot_replace_adopted_choice_or_archive_assignment(source_fixture, relative):
    root, path, payload = source_fixture
    target = root / relative
    target.write_bytes(target.read_bytes() + b'\n')
    payload['source_bindings'][relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='authority binding differs'):
        admission.inspect_b5_input_admission_request(root)


def test_source_path_redirection_is_refused_before_read(source_fixture):
    root, _, _ = source_fixture
    target = root / admission.ARCHIVE_ROLE_CONFIG
    original = Path.resolve
    def resolve(path, *args, **kwargs):
        return root / 'data/protected.csv' if path == target else original(path, *args, **kwargs)
    with patch.object(Path, 'resolve', resolve), pytest.raises(ValueError, match='redirected'):
        admission.inspect_b5_input_admission_request(root)


@pytest.mark.parametrize('extra', ['"schema_version":1,', '"extra":NaN,', '"extra":Infinity,'])
def test_duplicate_or_nonfinite_source_request_keys_are_rejected(source_fixture, extra):
    root, path, _ = source_fixture
    path.write_text('{' + extra + path.read_text(encoding='utf-8')[1:], encoding='utf-8')
    with pytest.raises(ValueError):
        admission.inspect_b5_input_admission_request(root)


def test_cli_execute_is_unavailable_before_admission_or_preflight(capsys):
    script = ROOT / 'scripts/review_b5_input_admission.py'
    main = runpy.run_path(str(script))['main']
    with patch.object(sys, 'argv', [str(script), '--execute']), \
            patch.object(admission, 'inspect_b5_input_admission_request', side_effect=AssertionError('Source inspected')), \
            patch.object(admission, 'read_approved_b5_inputs_once', side_effect=AssertionError('Kernel activated')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Content read')), \
            patch('builtins.open', side_effect=AssertionError('File opened')), pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'execution is disabled' in capsys.readouterr().err


def test_cli_defaults_to_source_review_and_preserves_pending_state(capsys):
    from argus.models import matched_reference_preflight
    script = ROOT / 'scripts/review_b5_input_admission.py'
    main = runpy.run_path(str(script))['main']
    with patch.object(sys, 'argv', [str(script)]), \
            patch.object(admission, 'inspect_b5_input_admission_request', return_value={'pending': True}), \
            patch.object(matched_reference_preflight, 'inspect_b5_software_preflight', return_value={
                'source_hashes': {}, 'working_tree_clean': False, 'all_sources_match_producing_commit': False}), \
            patch.object(admission, 'read_approved_b5_inputs_once', side_effect=AssertionError('Kernel activated')):
        assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result['data_content_opens_by_this_review'] == 0
    assert result['attempts_spent_by_this_review'] == 0
