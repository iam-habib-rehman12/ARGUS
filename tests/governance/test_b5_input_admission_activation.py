"""Generated/source-only tests for the attributable two-file activation."""

import hashlib
import json
from pathlib import Path
import runpy
import sys
import threading
import tomllib
import traceback
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from argus.governance import b5_input_admission as pending
from argus.governance import b5_input_admission_activation as activation
from argus.governance import matched_reference_input_read as kernel

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def source_fixture(tmp_path):
    relatives = set(pending.SOURCE_PATHS) | {
        pending.PROPOSAL_PATH, 'docs/b5_matched_reference_input_admission.md', activation.APPROVAL_PATH,
        'docs/environment/b5_input_admission_preparation_v1_verification_2026_11_18.json'}
    assert all(Path(p).parts[0] not in {'data', 'outputs', 'results'} for p in relatives)
    assert all(not p.endswith(('.debit.json', '.outcome.json', '/execution.json')) for p in relatives)
    for relative in relatives:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    return tmp_path, relatives


def generated_result():
    return kernel.MatchedReferenceInputReadResult(
        b'{"generated_machine_package":true}', b'{"generated_noise_package":true}',
        '{"generated_audit":true}', '{"status":"COMPLETED","generated_outcome":true}')


@pytest.fixture
def generated_execution_root(source_fixture, monkeypatch):
    root, _ = source_fixture
    approved = activation.inspect_approved_b5_input_admission(root)
    monkeypatch.setattr(activation, 'PROJECT_ROOT', root)
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', False)
    monkeypatch.setattr(activation, '_INVOKED_ROOTS', set())
    return root, approved


@pytest.mark.parametrize('execute', [False, None, 1, 0, 'true', [], {}])
def test_execution_requires_literal_true_before_any_io(execute):
    with patch.object(Path, 'resolve', side_effect=AssertionError('Root/path resolved')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Source/content read')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch('builtins.open', side_effect=AssertionError('Content opened')), \
            patch.object(activation, 'inspect_approved_b5_input_admission', side_effect=AssertionError('Approval inspected')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.read_approved_b5_input_admission_once(activation.PROJECT_ROOT, execute=execute)


@pytest.mark.parametrize('root', [Path('D:/FYP/Argus/tmp/b5-readiness-source-checkpoint'),
                                  Path('D:/generated-copy'), Path('relative-copy'),
                                  Path('D:/FYP/Argus/../Argus')])
def test_fixed_original_root_cannot_be_redirected_before_source_or_content_io(root, monkeypatch):
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', False)
    with patch.object(Path, 'resolve', side_effect=AssertionError('Copied root resolved')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Source/content read')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch('builtins.open', side_effect=AssertionError('File opened')), \
            patch.object(activation, 'inspect_approved_b5_input_admission', side_effect=AssertionError('Approval inspected')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.read_approved_b5_input_admission_once(root, execute=True)


def test_closed_execution_refuses_before_any_source_or_content_io(monkeypatch):
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', True)
    with patch.object(Path, 'resolve', side_effect=AssertionError('Root/path resolved')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Source/content read')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch('builtins.open', side_effect=AssertionError('Content opened')), \
            patch.object(activation, 'inspect_approved_b5_input_admission', side_effect=AssertionError('Approval inspected')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.read_approved_b5_input_admission_once(activation.PROJECT_ROOT, execute=True)


def test_approved_inspector_reads_only_source_and_never_touches_data_or_live_accounting(source_fixture):
    root, allowed = source_fixture
    original = {name: getattr(Path, name) for name in ('read_bytes', 'exists', 'is_file', 'is_symlink', 'resolve')}
    observed = []
    def checked(name):
        def inspect(path, *args, **kwargs):
            if path != root:
                assert path.relative_to(root).as_posix() in allowed
            observed.append((name, path))
            return original[name](path, *args, **kwargs)
        return inspect
    with patch.object(Path, 'read_bytes', checked('read_bytes')), \
            patch.object(Path, 'exists', checked('exists')), \
            patch.object(Path, 'is_file', checked('is_file')), \
            patch.object(Path, 'is_symlink', checked('is_symlink')), \
            patch.object(Path, 'resolve', checked('resolve')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch('builtins.open', side_effect=AssertionError('Extra content opened')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')):
        reviewed = activation.inspect_approved_b5_input_admission(root)
    assert reviewed
    assert any(path == root / activation.APPROVAL_PATH for _, path in observed)
    assert not (root / pending.OUTPUT_DIRECTORY).exists()


@pytest.mark.parametrize('target', ['approval', 'request'])
def test_missing_approval_or_request_stops_without_fallback_or_kernel(source_fixture, target):
    root, _ = source_fixture
    relative = activation.APPROVAL_PATH if target == 'approval' else pending.PROPOSAL_PATH
    (root / relative).unlink()
    with patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Fallback kernel')), \
            pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)
    assert not (root / pending.OUTPUT_DIRECTORY).exists()


@pytest.mark.parametrize('field,value', [('approved', False), ('grant_id', 'generated-new-grant'),
                                       ('original_project_root', 'D:/generated-copy'),
                                       ('output_directory', 'outputs/generated-new-ledger'),
                                       ('real_experiment_query_budget', 1), ('schema_version', True)])
def test_approval_edits_cannot_create_or_redirect_authority(source_fixture, field, value):
    root, _ = source_fixture
    path = root / activation.APPROVAL_PATH
    record = json.loads(path.read_bytes())
    record[field] = value
    path.write_text(json.dumps(record), encoding='utf-8')
    with patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)


@pytest.mark.parametrize('parent,field,value', [
    ('limits', 'real_metadata_execution_enabled', True),
    ('limits', 'audio_noise_waveform_or_score_access', True),
    ('limits', 'real_experiment_query_budget', 1),
    ('query_policy', 'approved_batch_attempt_allowance', 1),
    ('query_policy', 'maximum_input_content_open_attempts', 3),
    ('query_policy', 'retries', 1), ('query_policy', 'refunds', True),
])
def test_old_request_flags_remain_historical_and_cannot_expand_approved_scope(source_fixture, parent, field, value):
    root, _ = source_fixture
    path = root / pending.PROPOSAL_PATH
    request = json.loads(path.read_bytes())
    request[parent][field] = value
    path.write_text(json.dumps(request), encoding='utf-8')
    with patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('field,value', [('path', 'data/generated-other.csv'), ('canonical_lf_sha256', '0' * 64),
                                       ('byte_capacity', 1), ('ordinal', 3)])
def test_request_input_pins_and_open_limits_are_exact(source_fixture, index, field, value):
    root, _ = source_fixture
    path = root / pending.PROPOSAL_PATH
    request = json.loads(path.read_bytes())
    request['inputs'][index][field] = value
    path.write_text(json.dumps(request), encoding='utf-8')
    with patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)


def test_rebinding_edited_source_in_request_cannot_replace_approved_producer(source_fixture):
    root, _ = source_fixture
    relative = 'src/argus/governance/matched_reference_input_projection.py'
    target = root / relative
    target.write_text('# Generated changed source\n', encoding='utf-8')
    path = root / pending.PROPOSAL_PATH
    request = json.loads(path.read_bytes())
    request['source_bindings'][relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    path.write_text(json.dumps(request), encoding='utf-8')
    with pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)


@pytest.mark.parametrize('relative', [pending.ADOPTED_SCOPE_PATH, pending.ARCHIVE_ROLE_CONFIG,
                                    'src/argus/governance/matched_reference_input_read.py'])
def test_approved_source_drift_stops_before_content_or_runtime_paths(source_fixture, relative):
    root, _ = source_fixture
    with (root / relative).open('ab') as stream:
        stream.write(b'\n# Generated source drift\n')
    with patch('builtins.open', side_effect=AssertionError('Content or ledger opened')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            pytest.raises(ValueError):
        activation.inspect_approved_b5_input_admission(root)


def test_execution_constructs_exact_binding_and_calls_kernel_once_without_extra_outputs(generated_execution_root):
    root, approved = generated_execution_root
    delivered = generated_result()
    source_open = Path.open
    def permitted_source(path, *args, **kwargs):
        assert path == root / pending.ARCHIVE_ROLE_CONFIG, 'Activation opened an unapproved content path'
        return source_open(path, *args, **kwargs)
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved) as inspector, \
            patch.object(activation, 'inspect_b5_software_preflight', return_value={'generated_preflight': True}) as preflight, \
            patch.object(activation, 'verify_activation_source_checkpoint', return_value={'generated_source_proof': True}) as proof, \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', return_value=delivered) as read, \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Activation created extra output')), \
            patch.object(Path, 'open', permitted_source), \
            patch('builtins.open', side_effect=AssertionError('Activation opened content')):
        result = activation.read_approved_b5_input_admission_once(root, execute=True)
    assert result is delivered
    inspector.assert_called_once_with(root)
    preflight.assert_called_once_with(root)
    proof.assert_called_once_with(root, {'generated_preflight': True})
    read.assert_called_once()
    bound = read.call_args.args[0]
    assert type(bound) is kernel.MatchedReferenceInputReadBinding
    assert bound.grant_id == pending.REQUEST_ID
    assert bound.split_input_path == root / pending.SPLIT_PATH
    assert bound.split_expected_canonical_sha256 == pending.SPLIT_CANONICAL_SHA256
    assert bound.noise_input_path == root / pending.NOISE_PATH
    assert bound.noise_expected_canonical_sha256 == pending.NOISE_CANONICAL_SHA256
    assert bound.output_directory == root / pending.OUTPUT_DIRECTORY
    assert bound.archive_roles.role_config_sha256 == pending.ARCHIVE_ROLE_CONFIG_SHA256
    roles = tomllib.loads((root / pending.ARCHIVE_ROLE_CONFIG).read_text(encoding='utf-8'))['archive_groups']
    assert bound.archive_roles.training_archive_sha256s == tuple(roles['training'])
    assert bound.archive_roles.evaluation_archive_sha256s == tuple(roles['evaluation'])
    assert not set(bound.archive_roles.training_archive_sha256s) & set(bound.archive_roles.evaluation_archive_sha256s)
    assert not (root / pending.OUTPUT_DIRECTORY).exists()


@pytest.mark.parametrize('failure_kind', ['spent', 'read_failure'])
def test_kernel_failure_or_spent_attempt_never_retries_or_writes_extra_artifacts(generated_execution_root, failure_kind):
    root, approved = generated_execution_root
    error = (kernel.MatchedReferenceInputAttemptUnavailable('Generated spent attempt') if failure_kind == 'spent'
             else kernel.MatchedReferenceInputReadFailed('{"status":"FAILED_ATTEMPT_SPENT","generated":true}'))
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', return_value={'generated_preflight': True}), \
            patch.object(activation, 'verify_activation_source_checkpoint', return_value={'generated_source_proof': True}), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=error) as read, \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Extra destination created')), \
            patch('builtins.open', side_effect=AssertionError('Extra content opened')), \
            pytest.raises(type(error)) as raised:
        activation.read_approved_b5_input_admission_once(root, execute=True)
    assert raised.value is error
    read.assert_called_once()
    assert not (root / pending.OUTPUT_DIRECTORY).exists()


def test_preflight_failure_stops_before_binding_kernel_or_any_destination(generated_execution_root):
    root, approved = generated_execution_root
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', side_effect=ValueError('Generated preflight mismatch')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Destination created')), \
            patch('builtins.open', side_effect=AssertionError('Content opened')), \
            pytest.raises(ValueError) as error:
        activation.read_approved_b5_input_admission_once(root, execute=True)
    outcome = json.loads(error.value.outcome_json)
    assert outcome['batch_attempts_spent'] == 1
    assert outcome['input_content_open_attempts'] == 0
    assert outcome['failure_stage'] == 'source_environment_preflight'
    assert outcome['retry_permitted'] is False


def test_source_checkpoint_failure_is_sanitized_and_spends_invocation_without_kernel(generated_execution_root):
    root, approved = generated_execution_root
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', return_value={'generated_preflight': True}), \
            patch.object(activation, 'verify_activation_source_checkpoint', side_effect=ValueError('private-source-proof-value')), \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')), \
            patch('builtins.open', side_effect=AssertionError('Extra content opened')), \
            pytest.raises(activation.B5InputAdmissionExecutionFailed) as error:
        activation.read_approved_b5_input_admission_once(root, execute=True)
    outcome = json.loads(error.value.outcome_json)
    assert outcome['batch_attempts_spent'] == 1
    assert outcome['input_content_open_attempts'] == 0
    assert outcome['failure_stage'] == 'clean_activation_source_checkpoint_verification'
    assert outcome['packages_admitted'] is False
    assert 'private-source-proof-value' not in str(error.value)
    assert 'private-source-proof-value' not in error.value.outcome_json
    assert 'private-source-proof-value' not in ''.join(traceback.format_exception(error.value))


def test_successful_invocation_cannot_be_repeated_without_a_directory_ledger(generated_execution_root):
    root, approved = generated_execution_root
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', return_value={'generated_preflight': True}) as preflight, \
            patch.object(activation, 'verify_activation_source_checkpoint', return_value={'generated_source_proof': True}) as proof, \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', return_value=generated_result()) as read:
        activation.read_approved_b5_input_admission_once(root, execute=True)
        with pytest.raises(kernel.MatchedReferenceInputAttemptUnavailable):
            activation.read_approved_b5_input_admission_once(root, execute=True)
    preflight.assert_called_once()
    proof.assert_called_once()
    read.assert_called_once()
    assert not (root / pending.OUTPUT_DIRECTORY).exists()


def test_casing_alias_after_preflight_failure_cannot_reset_invoked_grant(generated_execution_root):
    root, approved = generated_execution_root
    alias = Path(str(root).swapcase())
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', side_effect=ValueError('Generated preflight failure')) as preflight, \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Kernel activated')) as read:
        with pytest.raises(activation.B5InputAdmissionExecutionFailed):
            activation.read_approved_b5_input_admission_once(root, execute=True)
        with pytest.raises(ValueError):
            activation.read_approved_b5_input_admission_once(alias, execute=True)
    preflight.assert_called_once()
    read.assert_not_called()


def test_concurrent_invocations_allow_one_preflight_proof_and_kernel(generated_execution_root):
    root, approved = generated_execution_root
    barrier = threading.Barrier(2)
    def call():
        barrier.wait(timeout=10)
        try:
            return activation.read_approved_b5_input_admission_once(root, execute=True)
        except kernel.MatchedReferenceInputAttemptUnavailable:
            return 'unavailable'
    with patch.object(activation, 'inspect_approved_b5_input_admission', return_value=approved), \
            patch.object(activation, 'inspect_b5_software_preflight', return_value={'generated_preflight': True}) as preflight, \
            patch.object(activation, 'verify_activation_source_checkpoint', return_value={'generated_source_proof': True}) as proof, \
            patch.object(activation, 'read_bound_matched_reference_inputs_once', return_value=generated_result()) as read, \
            ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: call(), range(2)))
    assert sum(type(result) is kernel.MatchedReferenceInputReadResult for result in results) == 1
    assert results.count('unavailable') == 1
    preflight.assert_called_once()
    proof.assert_called_once()
    read.assert_called_once()


def generated_cli_result():
    machine = {'records': [{'split_role': 'model_train_source_normal', 'section': '00',
        'condition_label': 'normal', 'parent_recording_lineage': 'unknown', 'exact_duplicate_group_id': 'none'}]}
    noise = {'records': [{'eligible_under_carried_forward_rule': True}, {'eligible_under_carried_forward_rule': False}]}
    audit = {'noise_projection': {'eligible_candidate_counts': {'generated_noise_role': 1}},
        'machine_package_path': 'generated-machine-package.json', 'noise_package_path': 'generated-noise-package.json',
        'machine_package_sha256': '1' * 64, 'noise_package_sha256': '2' * 64}
    outcome = {'status': 'COMPLETED', 'batch_attempts_spent': 1,
        'input_content_open_attempts': 2, 'input_indices_read_completed': [1, 2]}
    return kernel.MatchedReferenceInputReadResult(json.dumps(machine).encode(), json.dumps(noise).encode(),
                                                 json.dumps(audit), json.dumps(outcome))


def test_cli_success_delivers_returned_buffers_without_any_file_reread(monkeypatch, capsys):
    script = ROOT / 'scripts/read_b5_matched_reference_inputs.py'
    main = runpy.run_path(str(script))['main']
    monkeypatch.setattr(activation, 'PROJECT_ROOT', ROOT)
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', False)
    with patch.object(sys, 'argv', [str(script), '--execute']), \
            patch.object(activation, 'read_approved_b5_input_admission_once', return_value=generated_cli_result()) as read, \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('CLI reread bytes')), \
            patch.object(Path, 'open', side_effect=AssertionError('CLI opened content')), \
            patch('builtins.open', side_effect=AssertionError('CLI opened content')):
        assert main() == 0
    read.assert_called_once_with(ROOT, execute=True)
    summary = json.loads(capsys.readouterr().out)
    assert summary['machine_parent_count'] == 1
    assert summary['noise_parent_count'] == 2
    assert summary['noise_ineligible_count'] == 1
    assert summary['machine_unknown_declaration_counts'] == {
        'parent_recording_lineage': 1, 'exact_duplicate_group_id': 1}
    assert summary['initial_delivery_from_returned_buffers'] is True
    assert summary['output_rereads'] == 0
    assert summary['new_audio_or_training_access'] is False


@pytest.mark.parametrize('failure_kind', ['preflight', 'kernel', 'spent'])
def test_cli_failure_delivers_retained_safe_outcome_without_file_reread(monkeypatch, capsys, failure_kind):
    script = ROOT / 'scripts/read_b5_matched_reference_inputs.py'
    main = runpy.run_path(str(script))['main']
    monkeypatch.setattr(activation, 'PROJECT_ROOT', ROOT)
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', False)
    outcome = '{"status":"FAILED_ATTEMPT_SPENT","input_content_open_attempts":0,"generated":true}'
    error = {'preflight': activation.B5InputAdmissionExecutionFailed(outcome),
             'kernel': kernel.MatchedReferenceInputReadFailed(outcome),
             'spent': kernel.MatchedReferenceInputAttemptUnavailable('Generated spent attempt')}[failure_kind]
    with patch.object(sys, 'argv', [str(script), '--execute']), \
            patch.object(activation, 'read_approved_b5_input_admission_once', side_effect=error) as read, \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('CLI reread bytes')), \
            patch.object(Path, 'open', side_effect=AssertionError('CLI opened content')), \
            patch('builtins.open', side_effect=AssertionError('CLI opened content')):
        assert main() == 1
    read.assert_called_once_with(ROOT, execute=True)
    summary = json.loads(capsys.readouterr().out)
    if failure_kind == 'spent':
        assert summary['input_content_opens_by_this_invocation'] == 0
        assert summary['retry_permitted'] is False
    else:
        assert summary['initial_failure_delivery']['status'] == 'FAILED_ATTEMPT_SPENT'
        assert summary['new_audio_or_training_access'] is False


def test_copied_cli_refuses_before_approval_or_execution(monkeypatch, capsys):
    script = ROOT / 'scripts/read_b5_matched_reference_inputs.py'
    main = runpy.run_path(str(script))['main']
    monkeypatch.setattr(activation, 'PROJECT_ROOT', Path('D:/FYP/Argus'))
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', False)
    main.__globals__['ROOT'] = Path('D:/generated-copy')
    with patch.object(sys, 'argv', [str(script), '--execute']), \
            patch.object(activation, 'inspect_approved_b5_input_admission', side_effect=AssertionError('Copied CLI inspected approval')), \
            patch.object(activation, 'read_approved_b5_input_admission_once', side_effect=AssertionError('Copied CLI executed')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Copied CLI read bytes')), \
            patch('builtins.open', side_effect=AssertionError('Copied CLI opened content')), \
            pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'original root' in capsys.readouterr().err


def test_closed_cli_refuses_before_approval_or_execution(monkeypatch, capsys):
    script = ROOT / 'scripts/read_b5_matched_reference_inputs.py'
    main = runpy.run_path(str(script))['main']
    monkeypatch.setattr(activation, 'PROJECT_ROOT', ROOT)
    monkeypatch.setattr(activation, 'EXECUTION_CLOSED', True)
    with patch.object(sys, 'argv', [str(script), '--execute']), \
            patch.object(activation, 'inspect_approved_b5_input_admission', side_effect=AssertionError('Closed CLI inspected approval')), \
            patch.object(activation, 'read_approved_b5_input_admission_once', side_effect=AssertionError('Closed CLI executed')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Closed CLI read bytes')), \
            patch('builtins.open', side_effect=AssertionError('Closed CLI opened content')), \
            pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'unspent grant' in capsys.readouterr().err


def test_cli_default_inspects_source_scope_without_execution(monkeypatch, capsys):
    script = ROOT / 'scripts/read_b5_matched_reference_inputs.py'
    main = runpy.run_path(str(script))['main']
    with patch.object(sys, 'argv', [str(script)]), \
            patch.object(activation, 'inspect_approved_b5_input_admission', return_value={'generated_review': True,
                         'data_content_read_by_inspector': False, 'runtime_accounting_inspected': False}) as reviewed, \
            patch.object(activation, 'read_approved_b5_input_admission_once', side_effect=AssertionError('Default CLI executed')), \
            patch.object(Path, 'read_bytes', side_effect=AssertionError('Default CLI read content')), \
            patch('builtins.open', side_effect=AssertionError('Default CLI opened content')):
        assert main() == 0
    reviewed.assert_called_once_with(ROOT)
    summary = json.loads(capsys.readouterr().out)
    assert summary['data_content_read_by_inspector'] is False
    assert summary['runtime_accounting_inspected'] is False
