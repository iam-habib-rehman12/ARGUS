"""Generated source mirrors for the clean activation-checkpoint binding."""

import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from argus.governance import b5_input_admission_activation as activation


_GENERATED_SOURCE_PATHS = {
    'src/generated_model.py': b'# Generated source fixture\nvalue = 1\n',
    'pyproject.toml': b'# Generated project fixture\n[project]\nname = "generated-fixture"\n',
    'src/argus/__init__.py': b'# Generated package fixture\n__version__ = "generated"\n',
}
_GENERATED_COMMIT = 'f' * 40


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _write(root, relative, raw):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def _configuration(root, *, scope_mode='software_preflight_only', query_budget=0,
                   runtime='generated-runtime'):
    sources = '\n'.join(f'"{relative}" = "{_digest((root / relative).read_bytes())}"'
                        for relative in sorted(_GENERATED_SOURCE_PATHS))
    return (f'schema_version = 1\npreflight_id = "generated-preflight"\n\n'
            f'[scope]\nmode = "{scope_mode}"\nreal_data_execution_enabled = false\n'
            f'real_data_query_budget = {query_budget}\n\n'
            f'[environment]\npython_version = "{runtime}"\n\n[sources]\n{sources}\n').encode()


def _hashes(root):
    return {relative: _digest((root / relative).read_bytes())
            for relative in (*_GENERATED_SOURCE_PATHS, activation.CONFIG_PATH)}


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    original, checkpoint = tmp_path / 'generated-original', tmp_path / 'generated-checkpoint'
    for root in (original, checkpoint):
        for relative, raw in _GENERATED_SOURCE_PATHS.items():
            _write(root, relative, raw)
        _write(root, activation.CONFIG_PATH, _configuration(root))
    monkeypatch.setattr(activation, 'SOURCE_CHECKPOINT', checkpoint)
    return original, checkpoint


def _mock_preflight(monkeypatch, checkpoint):
    snapshot = {'source_hashes': _hashes(checkpoint), 'producing_commit': _GENERATED_COMMIT,
                'working_tree_clean': True, 'all_sources_match_producing_commit': True}
    inspect = Mock(return_value=snapshot)
    monkeypatch.setattr(activation, 'inspect_b5_software_preflight', inspect)
    return inspect, snapshot


def _guard_generated_reads(monkeypatch, original, checkpoint):
    read_bytes, read_text = Path.read_bytes, Path.read_text
    def check(path):
        assert path.is_relative_to(original) or path.is_relative_to(checkpoint), 'Unexpected nonfixture read'
        relative = path.relative_to(original if path.is_relative_to(original) else checkpoint)
        assert relative.as_posix() in {*_GENERATED_SOURCE_PATHS, activation.CONFIG_PATH}
    def guarded_bytes(path, *args, **kwargs):
        check(path)
        return read_bytes(path, *args, **kwargs)
    def guarded_text(path, *args, **kwargs):
        check(path)
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_bytes', guarded_bytes)
    monkeypatch.setattr(Path, 'read_text', guarded_text)


def test_exact_source_mirror_requires_clean_committed_preflight_and_returns_observed_commit(mirror, monkeypatch):
    original, checkpoint = mirror
    preflight, snapshot = _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    result = activation.verify_activation_source_checkpoint(original, original_preflight)
    preflight.assert_called_once_with(checkpoint, require_committed=True)
    assert result == {'producing_commit': snapshot['producing_commit'], 'working_tree_clean': True,
                      'all_sources_match_producing_commit': True, 'source_binding_count': 4}


@pytest.mark.parametrize('changed_side,operation', [
    ('original', 'add'), ('original', 'remove'), ('checkpoint', 'add'), ('checkpoint', 'remove')])
def test_source_inventory_mismatch_stops_before_reading_mirror_content(mirror, monkeypatch, changed_side, operation):
    original, checkpoint = mirror
    preflight, snapshot = _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    changed = original_preflight['source_hashes'] if changed_side == 'original' else snapshot['source_hashes']
    if operation == 'add':
        changed['src/generated-extra.py'] = '0' * 64
    else:
        changed.pop('src/generated_model.py')
    monkeypatch.setattr(Path, 'read_bytes', Mock(side_effect=AssertionError('Content read after inventory mismatch')))
    monkeypatch.setattr(Path, 'read_text', Mock(side_effect=AssertionError('Config read after inventory mismatch')))
    with pytest.raises(ValueError, match='inventories differ'):
        activation.verify_activation_source_checkpoint(original, original_preflight)
    preflight.assert_called_once_with(checkpoint, require_committed=True)


@pytest.mark.parametrize('changed_side', ['original', 'checkpoint'])
def test_source_byte_drift_cannot_be_attributed_to_the_clean_source_mirror(mirror, monkeypatch, changed_side):
    original, checkpoint = mirror
    changed = original if changed_side == 'original' else checkpoint
    _write(changed, 'src/generated_model.py', b'# Generated drift\nvalue = 2\n')
    preflight, _ = _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    with pytest.raises(ValueError, match='Execution bytes differ'):
        activation.verify_activation_source_checkpoint(original, original_preflight)
    preflight.assert_called_once_with(checkpoint, require_committed=True)


@pytest.mark.parametrize('relative', ['pyproject.toml', 'src/argus/__init__.py'])
def test_only_the_two_existing_original_checkout_crlf_differences_are_normalized(mirror, monkeypatch, relative):
    original, checkpoint = mirror
    _write(original, relative, _GENERATED_SOURCE_PATHS[relative].replace(b'\n', b'\r\n'))
    # Pin each fixture's actual raw bytes, as the real relaxed/strict preflights do.
    _write(original, activation.CONFIG_PATH, _configuration(original))
    preflight, _ = _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    result = activation.verify_activation_source_checkpoint(original, original_preflight)
    assert result['source_binding_count'] == 4
    preflight.assert_called_once_with(checkpoint, require_committed=True)


def test_other_source_paths_do_not_receive_the_newline_exception(mirror, monkeypatch):
    original, checkpoint = mirror
    relative = 'src/generated_model.py'
    _write(original, relative, _GENERATED_SOURCE_PATHS[relative].replace(b'\n', b'\r\n'))
    _write(original, activation.CONFIG_PATH, _configuration(original))
    _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    with pytest.raises(ValueError, match='Execution bytes differ'):
        activation.verify_activation_source_checkpoint(original, original_preflight)


def test_allowed_config_sources_table_differences_preserve_the_same_scope_and_environment(mirror, monkeypatch):
    original, checkpoint = mirror
    for relative in ('pyproject.toml', 'src/argus/__init__.py'):
        _write(original, relative, _GENERATED_SOURCE_PATHS[relative].replace(b'\n', b'\r\n'))
    _write(original, activation.CONFIG_PATH, _configuration(original))
    assert (original / activation.CONFIG_PATH).read_bytes() != (checkpoint / activation.CONFIG_PATH).read_bytes()
    _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    assert activation.verify_activation_source_checkpoint(original, original_preflight)['working_tree_clean'] is True


@pytest.mark.parametrize('configuration_change', [
    {'scope_mode': 'generated_changed_scope'}, {'query_budget': 1}, {'runtime': 'generated-changed-runtime'}])
def test_non_sources_configuration_changes_cannot_use_the_sources_table_exception(mirror, monkeypatch, configuration_change):
    original, checkpoint = mirror
    _write(original, activation.CONFIG_PATH, _configuration(original, **configuration_change))
    _mock_preflight(monkeypatch, checkpoint)
    original_preflight = {'source_hashes': _hashes(original)}
    _guard_generated_reads(monkeypatch, original, checkpoint)
    with pytest.raises(ValueError, match='configuration scope differs'):
        activation.verify_activation_source_checkpoint(original, original_preflight)


@pytest.mark.parametrize('failure', [
    'Preflight requires clean committed source/configuration inputs',
    'Preflight producing commit mismatch'])
def test_strict_checkpoint_preflight_failure_prevents_any_source_mirror_read(mirror, monkeypatch, failure):
    original, checkpoint = mirror
    original_preflight = {'source_hashes': _hashes(original)}
    preflight = Mock(side_effect=ValueError(failure))
    monkeypatch.setattr(activation, 'inspect_b5_software_preflight', preflight)
    monkeypatch.setattr(Path, 'read_bytes', Mock(side_effect=AssertionError('Source read after failed strict preflight')))
    monkeypatch.setattr(Path, 'read_text', Mock(side_effect=AssertionError('Config read after failed strict preflight')))
    with pytest.raises(ValueError, match=failure):
        activation.verify_activation_source_checkpoint(original, original_preflight)
    preflight.assert_called_once_with(checkpoint, require_committed=True)
