"""Generated/source-only request, approval, execution and producer integration.

Approval records here are explicitly generated mocks in temporary directories.
They are never real human decisions and grant no access to project datasets.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import threading
from unittest.mock import Mock, patch

import pytest

from argus.data import split as split_producer
from argus.data import demand_noise_audio_audit as noise_producer
from argus.governance import b5_input_admission_v2_request as request
from argus.governance import b5_input_admission_v2_execution as wrapper
from argus.governance import b5_input_admission_v2_seal as seal
from argus.governance import matched_reference_input_projection_v2 as codec
from argus.governance.matched_reference_input_projection import ArchiveRoleBinding, MACHINE_ROLES
from argus.governance.matched_reference_input_read import MatchedReferenceInputReadResult
from argus.governance.matched_reference_input_diagnostics_v2 import DiagnosticCode, InputAdmissionRejected
from tests.governance.test_matched_reference_input_projection import digest, canonical_sha, noise_row
import tomllib

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = 'GENERATED_PRIVATE_PACKAGE_SENTINEL_903d6'
COMMIT = 'a' * 40
VERIFICATION_PATH = 'docs/environment/b5_input_admission_v2_preparation_2026_11_25.json'


def write_json(root, relative, record):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True), encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sources(tmp_path):
    for relative in request.SOURCE_PATHS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    record = request.expected_request()
    record['source_bindings'] = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                                 for name in sorted(request.SOURCE_PATHS)}
    write_json(tmp_path, request.REQUEST_PATH, record)
    return tmp_path, record


@pytest.fixture
def approval(sources, monkeypatch):
    root, record = sources
    request_pin = hashlib.sha256((root / request.REQUEST_PATH).read_bytes()).hexdigest()
    verification = {'status': 'V2_EXECUTION_PACKAGE_GENERATED_VERIFICATION_PASSED',
                    'request_sha256': request_pin, 'tested_checkpoint_commit': COMMIT,
                    'failures': 0, 'errors': 0, 'skipped': 0, 'real_metadata_execution_enabled': False}
    verification_pin = write_json(root, VERIFICATION_PATH, verification)
    decision = {'schema_version': 2, 'approved': True, 'request_id': request.REQUEST_ID,
                'request_sha256': request_pin, 'original_project_root': 'D:/FYP/Argus',
                'output_directory': request.OUTPUT_DIRECTORY, 'source_bindings': record['source_bindings'],
                'tested_checkpoint_commit': COMMIT, 'verification_path': VERIFICATION_PATH,
                'verification_sha256': verification_pin,
                'conversation_evidence': {'actor': 'Habib', 'exact_question': request.APPROVAL_QUESTION,
                                         'exact_reply': 'yes', 'decision_date': '2026-11-25'}}
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', write_json(root, request.APPROVAL_PATH, decision))
    def generated_git(args, **kwargs):
        assert args[:2] == ['git', 'show']
        commit, relative = args[2].split(':', 1)
        assert commit == COMMIT and relative in request.SOURCE_PATHS
        return SimpleNamespace(stdout=(root / relative).read_bytes())
    monkeypatch.setattr(wrapper.subprocess, 'run', generated_git)
    return root, decision, verification


def test_source_review_touches_only_allowlisted_documents(sources):
    root, _ = sources
    original = Path.read_bytes
    def observed(path):
        assert path.relative_to(root).as_posix() in request.SOURCE_PATHS | {request.REQUEST_PATH}
        return original(path)
    with patch.object(Path, 'read_bytes', observed), patch('builtins.open', side_effect=AssertionError('Content I/O')), \
            patch.object(Path, 'mkdir', side_effect=AssertionError('Runtime directory creation')):
        report = request.inspect_request(root)
    assert report['real_metadata_or_runtime_outputs_inspected'] is False
    assert report['new_attempt_created'] is False
    assert report['query_policy']['approved_batch_attempt_allowance'] == 0
    assert report['prior_grant_remains_closed'] is True
    assert not (root / request.OUTPUT_DIRECTORY).exists()


@pytest.mark.parametrize('field,value', [
    ('request_id', 'generated-other-grant'), ('output_directory', 'outputs/generated-other'),
    ('schema_version', True), ('status', 'APPROVED'), ('approval_question', 'skip exceptions'),
    ('prior_grant_closure_sha256', '0' * 64),
])
def test_request_tampering_cannot_change_scope_or_grant(sources, field, value):
    root, record = sources
    record[field] = value
    write_json(root, request.REQUEST_PATH, record)
    with pytest.raises(ValueError):
        request.inspect_request(root)


@pytest.mark.parametrize('parent,field,value', [
    ('limits', 'real_metadata_execution_enabled', True), ('limits', 'real_experiment_query_budget', 1),
    ('query_policy', 'approved_batch_attempt_allowance', 1), ('query_policy', 'maximum_opens_per_input', 2),
    ('query_policy', 'refunds', True), ('query_policy', 'retries', 1),
])
def test_request_flags_cannot_activate_or_expand_authority(sources, parent, field, value):
    root, record = sources
    record[parent][field] = value
    write_json(root, request.REQUEST_PATH, record)
    with pytest.raises(ValueError):
        request.inspect_request(root)


@pytest.mark.parametrize('root', [Path('D:/FYP/Argus'), Path('D:/generated-copy')])
@pytest.mark.parametrize('execute', [False, True, 1, 'true'])
def test_pending_real_execution_refuses_before_all_io(root, execute, monkeypatch):
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', None)
    assert seal.APPROVAL_SHA256 is None
    with ExitStack() as stack:
        spies = [stack.enter_context(patch.object(Path, method, side_effect=AssertionError('I/O before approval')))
                 for method in ('resolve', 'read_bytes', 'read_text', 'exists', 'mkdir', 'open')]
        spies += [stack.enter_context(patch('builtins.open', side_effect=AssertionError('Content open'))),
                  stack.enter_context(patch.object(wrapper, 'inspect_approval', side_effect=AssertionError('Approval read')))]
        with pytest.raises(PermissionError):
            wrapper.execute_once(root, execute=execute)
        for spy in spies:
            spy.assert_not_called()


def test_pending_approval_inspection_refuses_before_source_io(monkeypatch):
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', None)
    with patch.object(request, 'source_bytes', side_effect=AssertionError('Source read')) as read, \
            pytest.raises(PermissionError):
        wrapper.inspect_approval(ROOT)
    read.assert_not_called()


def test_generated_approval_verifies_only_source_evidence(approval):
    root, _, _ = approval
    report = wrapper.inspect_approval(root)
    assert report['approval_sha256'] == seal.APPROVAL_SHA256
    assert report['tested_checkpoint_commit'] == COMMIT
    assert not (root / request.OUTPUT_DIRECTORY).exists()


@pytest.mark.parametrize('field,value', [
    ('approved', False), ('schema_version', True), ('request_id', 'generated-other-grant'),
    ('request_sha256', '0' * 64), ('original_project_root', 'D:/generated-copy'),
    ('output_directory', 'outputs/generated-other'), ('tested_checkpoint_commit', 'x'),
    ('verification_path', 'outputs/generated-forbidden.json'), ('verification_sha256', '0' * 64),
])
def test_repinned_generated_approval_still_requires_exact_scope(approval, monkeypatch, field, value):
    root, decision, _ = approval
    decision[field] = value
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', write_json(root, request.APPROVAL_PATH, decision))
    with pytest.raises(ValueError):
        wrapper.inspect_approval(root)


@pytest.mark.parametrize('field,value', [('actor', 'generated-other'), ('exact_question', 'skip exceptions'),
    ('exact_reply', ''), ('decision_date', 'not-a-date')])
def test_generated_human_evidence_must_match_prepared_question(approval, monkeypatch, field, value):
    root, decision, _ = approval
    decision['conversation_evidence'][field] = value
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', write_json(root, request.APPROVAL_PATH, decision))
    with pytest.raises(ValueError):
        wrapper.inspect_approval(root)


@pytest.mark.parametrize('field,value', [('status', 'FAILED'), ('tested_checkpoint_commit', 'b' * 40),
    ('request_sha256', '0' * 64), ('failures', 1), ('errors', 1), ('skipped', 1),
    ('real_metadata_execution_enabled', True)])
def test_generated_verification_cannot_be_replaced_by_failed_or_broadened_result(approval, monkeypatch, field, value):
    root, decision, verification = approval
    verification[field] = value
    decision['verification_sha256'] = write_json(root, VERIFICATION_PATH, verification)
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', write_json(root, request.APPROVAL_PATH, decision))
    with pytest.raises(ValueError):
        wrapper.inspect_approval(root)


def test_source_drift_and_unapproved_digest_fail_generated_approval(approval, monkeypatch):
    root, _, _ = approval
    (root / 'src/argus/governance/matched_reference_input_read_v2.py').write_bytes(b'# generated source drift\n')
    with pytest.raises(ValueError):
        wrapper.inspect_approval(root)
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', '0' * 64)
    with pytest.raises(ValueError):
        wrapper.inspect_approval(root)


@pytest.fixture
def invocation(sources, monkeypatch):
    root, _ = sources
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', 'f' * 64)
    monkeypatch.setattr(seal, 'EXECUTION_CLOSED', False)
    monkeypatch.setattr(wrapper, 'PROJECT_ROOT', root)
    monkeypatch.setattr(wrapper, '_INVOKED', set())
    monkeypatch.setattr(wrapper, 'inspect_approval', Mock(return_value={'approval_sha256': 'f' * 64}))
    monkeypatch.setattr(wrapper, 'verify_checkpoint', Mock(return_value={'working_tree_clean': True}))
    return root


def test_generated_execution_uses_exact_prepared_binding_and_initial_buffers(invocation, monkeypatch):
    result = MatchedReferenceInputReadResult(b'{}', b'{}', '{}', '{"status":"COMPLETED"}')
    kernel = Mock(return_value=result)
    monkeypatch.setattr(wrapper, 'read_bound_matched_reference_inputs_once', kernel)
    assert wrapper.execute_once(invocation, execute=True) is result
    binding = kernel.call_args.args[0]
    assert binding.grant_id == request.REQUEST_ID
    assert binding.split_input_path == invocation / request.historical.SPLIT_PATH
    assert binding.noise_input_path == invocation / request.historical.NOISE_PATH
    assert binding.split_expected_canonical_sha256 == request.historical.SPLIT_CANONICAL_SHA256
    assert binding.noise_expected_canonical_sha256 == request.historical.NOISE_CANONICAL_SHA256
    assert binding.output_directory == invocation / request.OUTPUT_DIRECTORY
    assert binding.provenance_ref == request.REQUEST_ID + ':approval-sha256:' + 'f' * 64
    assert not binding.output_directory.exists()  # Mock generated kernel performs no I/O.
    with pytest.raises(wrapper.MatchedReferenceInputAttemptUnavailable):
        wrapper.execute_once(invocation, execute=True)
    kernel.assert_called_once()


@pytest.mark.parametrize('failure', ['approval', 'preflight', 'destination', 'archive'])
def test_pre_content_failure_spends_identity_and_sanitizes_context(invocation, monkeypatch, failure):
    if failure == 'approval':
        monkeypatch.setattr(wrapper, 'inspect_approval', Mock(side_effect=ValueError(PRIVATE)))
    if failure == 'preflight':
        monkeypatch.setattr(wrapper, 'verify_checkpoint', Mock(side_effect=ValueError(PRIVATE)))
    if failure == 'destination':
        monkeypatch.setattr(wrapper.os.path, 'lexists', lambda _: True)
    if failure == 'archive':
        monkeypatch.setattr(request, 'source_bytes', Mock(side_effect=ValueError(PRIVATE)))
    kernel = Mock(side_effect=AssertionError('Kernel before source verification'))
    monkeypatch.setattr(wrapper, 'read_bound_matched_reference_inputs_once', kernel)
    with pytest.raises(wrapper.B5V2ExecutionFailed) as caught:
        wrapper.execute_once(invocation, execute=True)
    outcome = json.loads(caught.value.outcome_json)
    assert outcome['batch_attempts_spent'] == 1 and outcome['input_content_open_attempts'] == 0
    assert outcome['packages_admitted'] is False and outcome['retry_permitted'] is False
    assert outcome['diagnostic']['diagnostic_code'] == 'INTERNAL_ERROR'
    assert PRIVATE not in caught.value.outcome_json
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    kernel.assert_not_called()
    with pytest.raises(wrapper.MatchedReferenceInputAttemptUnavailable):
        wrapper.execute_once(invocation, execute=True)


def test_kernel_failure_keeps_exact_real_generated_open_accounting(invocation, monkeypatch):
    payload = json.dumps({'schema_version': 2, 'status': 'FAILED_ATTEMPT_SPENT',
                          'input_content_open_attempts': 2, 'input_indices_read_completed': [1, 2],
                          'diagnostic': {'diagnostic_code': 'SEMANTICS_INVALID'}, 'packages_admitted': False})
    monkeypatch.setattr(wrapper, 'read_bound_matched_reference_inputs_once',
                        Mock(side_effect=wrapper.MatchedReferenceInputReadFailed(payload)))
    with pytest.raises(wrapper.B5V2ExecutionFailed) as caught:
        wrapper.execute_once(invocation, execute=True)
    assert caught.value.outcome_json == payload
    assert caught.value.__context__ is None


@pytest.mark.parametrize('rejection', [None, 'digest'])
def test_wrapper_runs_actual_v2_kernel_on_fresh_generated_producer_metadata(invocation, monkeypatch, rejection):
    split_raw, _, _ = generated_producer_buffers()
    roles = tomllib.loads((invocation / request.historical.ARCHIVE_ROLE_CONFIG).read_text(encoding='utf-8'))
    generated_noise = [noise_row(archive, 'generated-noise-' + str(index))
                       for index, archive in enumerate(roles['archive_groups']['training'] + roles['archive_groups']['evaluation'])]
    noise_raw = noise_producer._serialize_csv(noise_producer._assign_duplicate_groups(generated_noise)).encode()
    split_path = invocation / request.historical.SPLIT_PATH
    noise_path = invocation / request.historical.NOISE_PATH
    for path, raw in ((split_path, split_raw), (noise_path, noise_raw)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    # Only the test-local binding pins are replaced with generated-buffer pins.
    # Production declarations and the pending real seal remain unchanged.
    monkeypatch.setattr(request.historical, 'SPLIT_CANONICAL_SHA256', canonical_sha(split_raw))
    monkeypatch.setattr(request.historical, 'NOISE_CANONICAL_SHA256', canonical_sha(noise_raw))
    if rejection:
        split_path.write_bytes(b'generated-digest-mismatch\n')
    with patch('builtins.open', wraps=open) as opened:
        if rejection:
            with pytest.raises(wrapper.B5V2ExecutionFailed) as caught:
                wrapper.execute_once(invocation, execute=True)
            outcome = json.loads(caught.value.outcome_json)
            assert outcome['diagnostic']['diagnostic_code'] == DiagnosticCode.DIGEST_MISMATCH.value
            assert outcome['input_content_open_attempts'] == 1
            assert outcome['packages_admitted'] is False
        else:
            result = wrapper.execute_once(invocation, execute=True)
            outcome = result.to_dict()['outcome']
            assert outcome['packages_admitted'] is True
            assert len(json.loads(result.machine_package_bytes)['records']) == 12
            assert len(json.loads(result.noise_package_bytes)['records']) == 17
    assert [Path(call.args[0]) for call in opened.call_args_list if call.args[1] == 'rb'] == \
        [split_path, noise_path][:1 if rejection else 2]
    assert all(Path(call.args[0]).is_relative_to(invocation) for call in opened.call_args_list)
    assert {path.name for path in (invocation / request.OUTPUT_DIRECTORY).iterdir()} <= set(request.expected_request()['output_names'])
    with pytest.raises(wrapper.MatchedReferenceInputAttemptUnavailable):
        wrapper.execute_once(invocation, execute=True)


@pytest.mark.parametrize('execute', [False, True])
def test_cli_reviews_sources_or_refuses_pending_execution_without_metadata_access(capsys, execute, monkeypatch):
    monkeypatch.setattr(seal, 'APPROVAL_SHA256', None)
    import runpy
    cli = runpy.run_path(str(ROOT / 'scripts/read_b5_matched_reference_inputs_v2.py'))
    with patch.object(wrapper, 'read_bound_matched_reference_inputs_once', side_effect=AssertionError('Real kernel invoked')) as kernel:
        if execute:
            with pytest.raises(PermissionError):
                cli['main'](['--execute'])
        else:
            assert cli['main']([]) == 0
            report = json.loads(capsys.readouterr().out)
            assert report['real_metadata_or_runtime_outputs_inspected'] is False
    kernel.assert_not_called()


@pytest.mark.parametrize('value', [False, 1, 'true'])
def test_confirmation_must_be_literal_before_generated_invocation(invocation, value):
    with pytest.raises(ValueError):
        wrapper.execute_once(invocation, execute=value)
    assert wrapper._INVOKED == set()


def test_closed_grant_and_copied_root_do_not_inspect_source(invocation, monkeypatch):
    monkeypatch.setattr(seal, 'EXECUTION_CLOSED', True)
    with pytest.raises(wrapper.MatchedReferenceInputAttemptUnavailable):
        wrapper.execute_once(invocation, execute=True)
    monkeypatch.setattr(seal, 'EXECUTION_CLOSED', False)
    with pytest.raises(ValueError):
        wrapper.execute_once(invocation / 'generated-copy', execute=True)
    wrapper.inspect_approval.assert_not_called()


def test_concurrent_generated_invocations_consume_one_fixed_identity(invocation, monkeypatch):
    barrier = threading.Barrier(2)
    result = MatchedReferenceInputReadResult(b'{}', b'{}', '{}', '{}')
    kernel = Mock(return_value=result)
    monkeypatch.setattr(wrapper, 'read_bound_matched_reference_inputs_once', kernel)
    def run():
        barrier.wait(timeout=10)
        try:
            return wrapper.execute_once(invocation, execute=True)
        except wrapper.MatchedReferenceInputAttemptUnavailable:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(lambda _: run(), range(2)))
    assert sum(value is result for value in values) == 1
    kernel.assert_called_once()


@pytest.mark.parametrize('drift', ['none', 'source', 'inventory', 'dirty', 'scope'])
def test_checkpoint_verification_requires_matching_current_clean_source(tmp_path, monkeypatch, drift):
    original, checkpoint = tmp_path / 'generated-original', tmp_path / 'generated-checkpoint'
    for root in (original, checkpoint):
        (root / 'src').mkdir(parents=True)
        (root / 'src/generated.py').write_bytes(b'# generated source\n')
        path = root / wrapper.CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('[scope]\nmode="software_preflight_only"\n[sources]\n', encoding='utf-8')
    if drift == 'source':
        (original / 'src/generated.py').write_bytes(b'# generated drift\n')
    if drift == 'scope':
        (original / wrapper.CONFIG_PATH).write_text('[scope]\nmode="other"\n[sources]\n', encoding='utf-8')
    monkeypatch.setattr(wrapper, 'CHECKPOINT', checkpoint)
    def inspect(root, *, require_committed=False):
        if require_committed and drift == 'dirty':
            raise ValueError('Generated checkpoint dirty')
        paths = {'src/generated.py': 'f' * 64, wrapper.CONFIG_PATH: 'f' * 64}
        if drift == 'inventory' and root == original:
            paths.pop('src/generated.py')
        return {'source_hashes': paths, 'working_tree_clean': require_committed}
    monkeypatch.setattr(wrapper, 'inspect_b5_software_preflight', inspect)
    if drift == 'none':
        assert wrapper.verify_checkpoint(original)['working_tree_clean'] is True
    else:
        with pytest.raises(ValueError):
            wrapper.verify_checkpoint(original)


def generated_producer_buffers():
    roles = {role: split_producer.RolePolicy('fit' if role == 'model_train_source_normal' else
              'calibration' if role == 'threshold_calibration_source' else 'development', ())
             for role in split_producer.REQUIRED_ROLES}
    spec = SimpleNamespace(sections=('00', '01', '02'), seed='generated-producer-seed', roles=roles,
        source_train_fit_count=1, source_train_validation_count=1, target_train_role='reserved_target_adaptation_normal',
        target_train_expected=1, source_test_selection_count=1, source_test_calibration_count=1,
        source_test_final_count=1, target_test_role='final_target_test', target_test_expected=1)
    manifests, audits = [], {}
    for section in spec.sections:
        for partition, domain, task, condition, count in (
            ('train', 'source', 'train', 'normal', 2), ('train', 'target', 'train', 'normal', 1),
            ('source_test', 'source', 'test', 'normal', 3), ('source_test', 'source', 'test', 'anomaly', 3),
            ('target_test', 'target', 'test', 'normal', 1), ('target_test', 'target', 'test', 'anomaly', 1)):
            for index in range(count):
                identity = f'generated-{section}-{partition}-{domain}-{condition}-{index}'
                manifests.append({'file_id': identity, 'relative_path': f'data/raw/generated/{identity}.wav',
                    'file_sha256': digest(identity), 'section': section, 'domain': domain,
                    'provided_partition': partition, 'task_role': task, 'condition_label': condition,
                    'parent_recording_lineage': 'unknown'})
                audits[identity] = {'exact_duplicate_group_id': 'none'}
    assigned = split_producer.build_split_rows(manifests, audits, spec)
    split_raw = split_producer.serialize_split_csv(assigned).encode()
    archives = ArchiveRoleBinding((digest('generated-training-archive'),),
                                 (digest('generated-evaluation-archive'),), digest('generated-config'))
    noises = []
    for archive, identity in ((archives.training_archive_sha256s[0], 'generated-training-noise'),
                              (archives.evaluation_archive_sha256s[0], 'generated-evaluation-noise')):
        declarations = noise_row(archive, identity)
        candidate = noise_producer.CandidateAudioFile(identity, declarations['source_version'],
            declarations['archive_name'], declarations['archive_relative_path'], archive,
            declarations['archive_member_path'], declarations['relative_path'], int(declarations['expected_size_bytes']),
            declarations['expected_crc32'], declarations['expected_file_sha256'])
        produced = noise_producer._base_row(candidate)
        # Generated verified declarations stand in for measurements; no audio
        # decoder, file identity reader or acquisition receipt is invoked.
        produced.update({field: value for field, value in declarations.items()
                         if field not in {'file_id', 'source_version', 'archive_name', 'archive_relative_path',
                                          'archive_sha256', 'archive_member_path', 'relative_path',
                                          'expected_size_bytes', 'expected_crc32', 'expected_file_sha256'}})
        noises.append(produced)
    noise_raw = noise_producer._serialize_csv(noise_producer._assign_duplicate_groups(noises)).encode()
    return split_raw, noise_raw, archives


@pytest.mark.parametrize('newline', ['LF', 'CRLF'])
def test_actual_producer_assignment_and_serialization_are_accepted_by_v2_without_io(newline):
    with patch.object(split_producer, 'load_split_sources', side_effect=AssertionError('Real split loader')), \
            patch.object(noise_producer, '_file_identity', side_effect=AssertionError('Audio hash reader')), \
            patch.object(noise_producer, 'measure_pcm_wav', side_effect=AssertionError('Audio decoder')), \
            patch('builtins.open', side_effect=AssertionError('File I/O')):
        split_raw, noise_raw, archives = generated_producer_buffers()
        if newline == 'CRLF':
            split_raw, noise_raw = split_raw.replace(b'\n', b'\r\n'), noise_raw.replace(b'\n', b'\r\n')
        machine = codec.project_machine_inputs(split_raw, expected_canonical_sha256=canonical_sha(split_raw),
                                              provenance_ref='generated-producer-compatibility')
        noise = codec.project_noise_inputs(noise_raw, expected_canonical_sha256=canonical_sha(noise_raw),
                                          provenance_ref='generated-producer-compatibility', archive_roles=archives)
        codec.validate_machine_noise_byte_isolation(machine, noise)
    records = json.loads(machine.package_bytes)['records']
    assert len(records) == 12
    assert {row['split_role'] for row in records} == set(MACHINE_ROLES)
    assert all(row['condition_label'] == 'normal' for row in records if row['split_role'] != 'model_selection_source')
    assert len(json.loads(noise.package_bytes)['records']) == 2
    assert json.loads(machine.receipt_json)['audio_bytes_verified'] is False


def test_source_request_pins_match_checked_in_preparation():
    report = request.inspect_request(ROOT)
    assert report['request_id'] == request.REQUEST_ID
    assert seal.APPROVAL_SHA256 is None or (type(seal.APPROVAL_SHA256) is str and len(seal.APPROVAL_SHA256) == 64)
    assert type(seal.EXECUTION_CLOSED) is bool


def test_current_approval_inspection_reads_only_source_and_never_invokes_kernel():
    with patch.object(wrapper, 'read_bound_matched_reference_inputs_once',
                      side_effect=AssertionError('Source inspection invoked metadata kernel')) as kernel:
        if seal.APPROVAL_SHA256 is None:
            with pytest.raises(PermissionError):
                wrapper.inspect_approval(ROOT)
        else:
            report = wrapper.inspect_approval(ROOT)
            assert report['approval_sha256'] == seal.APPROVAL_SHA256
            assert report['real_metadata_or_runtime_outputs_inspected'] is False
            assert report['new_attempt_created'] is False
    kernel.assert_not_called()
