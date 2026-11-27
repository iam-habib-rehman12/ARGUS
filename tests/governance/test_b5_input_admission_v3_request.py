"""Review the v3 scope and invocation with source and generated inputs only."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from argus.governance import b5_input_admission_v3_request as v3
from argus.governance import b5_input_admission_v3_execution as execution


ROOT = Path(__file__).resolve().parents[2]


def test_v3_review_never_inspects_data_or_runtime_paths(monkeypatch):
    expected = v3.expected_request()
    original_stat = Path.stat
    original_read = Path.read_bytes
    read_paths = set()
    runtime_roots = [ROOT / prefix for prefix in ("data", "outputs", "results")]

    def check_path(path):
        assert not any(path.is_relative_to(base) for base in runtime_roots)

    def checked_stat(path, *args, **kwargs):
        check_path(path)
        return original_stat(path, *args, **kwargs)

    def checked_read(path):
        check_path(path)
        read_paths.add(path.relative_to(ROOT).as_posix())
        return original_read(path)

    monkeypatch.setattr(Path, "stat", checked_stat)
    monkeypatch.setattr(Path, "read_bytes", checked_read)

    report = v3.inspect_request(ROOT)

    assert report["status"] == "SOURCE_READY_REAL_METADATA_NO_GO"
    assert report["inputs"] == expected["inputs"]
    assert report["prior_v2_grant_closed"] is True
    assert report["machine_path_binding"]["raw_root_relative_path"] == "data/raw/mimii_due/pump"
    assert report["query_policy"]["approved_batch_attempt_allowance"] == 0
    assert report["limits"]["real_metadata_execution_enabled"] is False
    assert report["limits"]["real_experiment_query_budget"] == 0
    assert v3.SOURCE_PATHS | {v3.REQUEST_PATH} <= read_paths


@pytest.mark.parametrize("mutation", [
    lambda request: request["inputs"][0].update(path="data/other.csv"),
    lambda request: request["inputs"][0]["export_roles"].append("final_target_test"),
    lambda request: request["query_policy"].update(approved_batch_attempt_allowance=1),
    lambda request: request["limits"].update(real_metadata_execution_enabled=True),
    lambda request: request.update(output_directory="outputs/another-destination"),
])
def test_v3_request_rejects_scope_changes_before_reading_bound_sources(tmp_path, mutation):
    request = json.loads((ROOT / v3.REQUEST_PATH).read_bytes())
    mutation(request)
    path = tmp_path / v3.REQUEST_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(request), encoding="utf-8")

    with pytest.raises(ValueError, match="proposed fixed scope"):
        v3.inspect_request(tmp_path)


def test_v3_request_rejects_unallowlisted_source_before_any_new_read(tmp_path):
    request = json.loads((ROOT / v3.REQUEST_PATH).read_bytes())
    request["source_bindings"]["data/unapproved.csv"] = "0" * 64
    path = tmp_path / v3.REQUEST_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(request), encoding="utf-8")

    with pytest.raises(ValueError, match="source inventory differs"):
        v3.inspect_request(tmp_path)


def test_v3_request_rejects_changed_reader_bytes(monkeypatch):
    original_source_bytes = v3._source_bytes
    reader = "src/argus/governance/matched_reference_input_read_v3.py"

    def changed_source_bytes(root, relative):
        raw = original_source_bytes(root, relative)
        return raw + b"\n# generated mutation\n" if relative == reader else raw

    monkeypatch.setattr(v3, "_source_bytes", changed_source_bytes)
    with pytest.raises(ValueError, match=f"V3 source SHA-256 mismatch: {reader}"):
        v3.inspect_request(ROOT)


def test_v3_execution_cli_refuses_pending_approval():
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/review_b5_input_admission_v3.py"), "--execute"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert not result.stdout
    assert "requires approval of the exact metadata exceptions" in result.stderr


def test_pending_execution_refuses_before_inspecting_any_path(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Pending execution inspected a path")

    monkeypatch.setattr(execution, "_unredirected", unexpected)
    monkeypatch.setattr(v3, "inspect_request", unexpected)
    with pytest.raises(PermissionError, match="exact metadata exceptions"):
        execution.execute_once(ROOT)


@pytest.mark.parametrize("changed", [
    None, "decision_request", "committed_request",
])
def test_approval_binds_request_digest_and_reviewed_commit(tmp_path, monkeypatch, changed):
    config = (ROOT / v3.REQUEST_PATH).read_bytes()
    config_pin = hashlib.sha256(config).hexdigest()
    decision = {
        "schema_version": 3,
        "request_id": v3.REQUEST_ID,
        "request_sha256": "0" * 64 if changed == "decision_request" else config_pin,
        "reviewed_commit": "1" * 40,
        "scope_approved": True,
        "reviewer": "generated reviewer",
        "decision_date": "2026-11-27",
        "exact_decision": "Generated approval fixture",
    }
    path = tmp_path / v3.APPROVAL_PATH
    path.parent.mkdir(parents=True)
    approval = json.dumps(decision).encode()
    path.write_bytes(approval)
    pin = hashlib.sha256(approval).hexdigest()

    def git_show(command, *, cwd):
        assert cwd == tmp_path.resolve()
        assert command == ["git", "show", decision["reviewed_commit"] + ":" + v3.REQUEST_PATH]
        return b"generated divergent commit" if changed == "committed_request" else config

    monkeypatch.setattr(execution.subprocess, "check_output", git_show)
    if changed is None:
        execution._check_approval(tmp_path.resolve(), pin, {"request_sha256": config_pin})
    else:
        with pytest.raises(ValueError, match="exact reviewed scope|approved reviewed commit"):
            execution._check_approval(tmp_path.resolve(), pin, {"request_sha256": config_pin})


def test_invocation_receipt_precedes_kernel_and_spends_failed_attempt(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "outputs").mkdir()
    pin = "1" * 64
    paths = v3.inspect_machine_path_binding(ROOT)
    invoke_path = root / v3.INVOCATION_PATH
    monkeypatch.setattr(execution, "PROJECT_ROOT", root)
    monkeypatch.setattr(execution.seal, "APPROVAL_SHA256", pin)
    monkeypatch.setattr(execution, "_check_approval", lambda *_: None)
    monkeypatch.setattr(v3, "_source_bytes", lambda _, path: (ROOT / path).read_bytes())
    kernel_calls = []

    def review(root_argument, *, require_committed):
        assert root_argument == root and require_committed is True
        return {"request_sha256": "2" * 64, "producing_commit": "3" * 40,
                "machine_path_binding": asdict(paths)}

    def fail_kernel(binding):
        record = json.loads(invoke_path.read_bytes())
        assert record["status"] == "INVOKED_BEFORE_KERNEL_RESERVATION"
        assert record["approval_sha256"] == pin
        assert binding.metadata.split_input_path == root / execution.SPLIT_PATH
        assert binding.metadata.noise_input_path == root / execution.NOISE_PATH
        assert binding.metadata.output_directory == root / v3.OUTPUT_DIRECTORY
        assert binding.machine_paths == paths
        kernel_calls.append(binding)
        raise OSError("Generated pre-reservation failure")

    monkeypatch.setattr(v3, "inspect_request", review)
    monkeypatch.setattr(execution, "read_bound_matched_reference_inputs_once", fail_kernel)

    with pytest.raises(execution.MatchedReferenceInputReadFailed) as failure:
        execution.execute_once(root)
    outcome = json.loads(failure.value.outcome_json)
    assert outcome["status"] == "FAILED_ATTEMPT_SPENT_BEFORE_METADATA_CONTENT_OPEN"
    assert outcome["input_content_open_attempts"] == 0
    assert failure.value.__context__ is None
    with pytest.raises(execution.MatchedReferenceInputAttemptUnavailable, match="already spent"):
        execution.execute_once(root)
    assert len(kernel_calls) == 1
