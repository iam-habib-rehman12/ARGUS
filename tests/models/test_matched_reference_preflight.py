"""Preflight rejection tests using generated source files and a temporary Git repo."""

import hashlib
from importlib import metadata
import platform
import subprocess
from pathlib import Path
import tomllib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from argus.models.matched_reference_preflight import (
    CONFIG_PATH, inspect_b5_software_preflight, verify_source_environment_commit,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fixture_repo(tmp_path):
    source = tmp_path / "synthetic.py"
    source.write_text("# Generated source fixture\nvalue = 1\n", encoding="utf-8")
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init")
    git("add", "synthetic.py")
    git("-c", "user.name=Argus Synthetic Test", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-m", "test: generated preflight fixture")
    hashes = {"synthetic.py": hashlib.sha256(source.read_bytes()).hexdigest()}
    return tmp_path, source, hashes


def verify(root, hashes, **kwargs):
    return verify_source_environment_commit(root, hashes, {"pytest": metadata.version("pytest")},
                                             platform.python_version(), **kwargs)


def test_clean_committed_fixture_passes_with_full_observed_commit(fixture_repo):
    root, _, hashes = fixture_repo
    result = verify(root, hashes, require_committed=True)
    assert result["working_tree_clean"] is True
    assert result["all_sources_match_producing_commit"] is True
    assert len(result["producing_commit"]) == 40


def test_rebinding_changed_source_cannot_attribute_it_to_old_commit(fixture_repo):
    root, source, hashes = fixture_repo
    source.write_text("# Generated replacement source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(root, hashes)
    hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = verify(root, hashes)
    assert result["all_sources_match_producing_commit"] is False
    assert result["unmatched_commit_paths"] == [source.name]
    with pytest.raises(ValueError, match="clean committed"):
        verify(root, hashes, require_committed=True)


def test_untracked_source_and_unrelated_dirty_files_block_strict_preflight(fixture_repo):
    root, _, hashes = fixture_repo
    path = root / "untracked.py"
    path.write_text("# Generated untracked fixture\n", encoding="utf-8")
    assert verify(root, hashes)["working_tree_clean"] is False
    with pytest.raises(ValueError, match="clean committed"):
        verify(root, hashes, require_committed=True)
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify(root, hashes)["unmatched_commit_paths"] == [path.name]


def test_environment_and_commit_mismatches_fail_before_execution(fixture_repo):
    root, _, hashes = fixture_repo
    with pytest.raises(ValueError, match="producing commit"):
        verify(root, hashes, expected_commit="a" * 40)
    with patch("argus.models.matched_reference_preflight.platform.python_version", return_value="0.0.0"), \
            pytest.raises(ValueError, match="Python"):
        verify_source_environment_commit(root, hashes, {}, "3.12.10")
    with patch("argus.models.matched_reference_preflight.metadata.version", return_value="0"), \
            pytest.raises(ValueError, match="environment"):
        verify_source_environment_commit(root, hashes, {"pytest": "8.4.2"}, platform.python_version())


@pytest.mark.parametrize("relative", ["data/protected.fixture", "results/scores.json", "../outside.py"])
def test_unsafe_paths_are_rejected_before_content_access(fixture_repo, relative):
    root, _, _ = fixture_repo
    with patch.object(Path, "read_bytes", side_effect=AssertionError("Forbidden content access")), \
            pytest.raises(ValueError, match="Unsafe"):
        verify(root, {relative: "a" * 64})


def test_repository_preflight_reads_only_source_and_git_and_cannot_grant_research_access():
    package_names = tomllib.loads((ROOT / CONFIG_PATH).read_text(encoding="utf-8"))["environment"]["packages"]
    # Runtime distributions may live outside a source-only checkpoint. Observe
    # their real versions before restricting the spy to repository reads.
    installed_versions = {package: metadata.version(package) for package in package_names}
    original_bytes, original_text = Path.read_bytes, Path.read_text
    def check_path(path):
        assert path.relative_to(ROOT).parts[0] not in {"data", "results", "outputs"}
    def read_bytes(path, *args, **kwargs):
        check_path(path)
        return original_bytes(path, *args, **kwargs)
    def read_text(path, *args, **kwargs):
        check_path(path)
        return original_text(path, *args, **kwargs)
    with patch("argus.models.matched_reference_preflight.metadata.version", side_effect=installed_versions.__getitem__), \
            patch.object(Path, "read_bytes", read_bytes), patch.object(Path, "read_text", read_text):
        receipt = inspect_b5_software_preflight(ROOT)
    assert receipt["installed_packages"] == installed_versions
    assert receipt["scope"]["real_data_execution_enabled"] is False
    assert receipt["scope"]["real_data_query_budget"] == 0
    assert receipt["research_execution_authorised"] is False
    assert receipt["dataset_lineage_verified"] is False
    assert receipt["gate0_passed"] is False


def test_bridge_stops_at_failed_preflight_before_generating_or_training():
    from argus.models import matched_reference_augmentation as bridge
    spec = SimpleNamespace(comparison=SimpleNamespace(contract=SimpleNamespace(
        leakage=SimpleNamespace(repository_root=ROOT))))
    with patch("argus.models.matched_reference_preflight.inspect_b5_software_preflight",
               side_effect=ValueError("synthetic preflight failure")), \
            patch.object(bridge, "generate_waveform_fixtures", side_effect=AssertionError("Fixtures generated too early")) as generate, \
            pytest.raises(ValueError, match="preflight failure"):
        bridge.run_augmentation_bridge_smoke(spec)
    generate.assert_not_called()
