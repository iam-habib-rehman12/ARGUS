"""Exercise the exact post-admission path with generated files only."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import wave

import pytest

from argus.governance import b5_waveform_verification as verification
from tests.governance.test_matched_reference_admitted_packages import (
    generated_batch, paths, producer, repin_generated_batch,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def batch_files(tmp_path, generated_batch):
    root = tmp_path.resolve()
    binding, buffers = generated_batch
    waves = []

    def install_waves(package):
        for index, row in enumerate(package["records"], 1):
            waveform = BytesIO()
            with wave.open(waveform, "wb") as stream:
                stream.setparams((1, 2, 16_000, 160_000, "NONE", "not compressed"))
                stream.writeframes(struct.pack("<h", index) * 160_000)
            payload = waveform.getvalue()
            path = root / row["repository_relative_path"]
            path.write_bytes(payload)
            row["file_sha256"] = hashlib.sha256(payload).hexdigest()
            waves.append(path)

    binding = repin_generated_batch(binding, buffers, "machine", install_waves)
    outcome = json.loads(buffers["outcome_bytes"])
    artifacts = verification._artifacts(binding, outcome)
    output = root / verification.DESTINATION
    for item in artifacts:
        path = root / item.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffers[item.buffer_key])
    return root, binding, artifacts, output, waves


def test_full_batch_opens_only_admitted_files_once(batch_files, monkeypatch):
    root, binding, artifacts, output, waves = batch_files
    opened = []
    original = Path.open

    def observed(path, mode="r", *args, **kwargs):
        if mode == "rb":
            assert (output / "debit.json").is_file()
            opened.append(path)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observed)
    report = verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert opened == [root / item.relative_path for item in artifacts] + waves
    assert report["status"] == "COMPLETED"
    assert report["opened"] == {"admitted_artifacts": 4, "machine_waveforms": 12}
    assert report["verified_machine_parents_by_role"] == {
        "model_train_source_normal": 3, "threshold_calibration_source": 3,
        "model_selection_source": 6,
    }
    assert report["verified_windows"] == 60
    assert (output / "result.json").samefile(output / "result.prepared.json")
    with original(output / "result.json", "rb") as stream:
        data = stream.read()
    assert hashlib.sha256(data).hexdigest() == report["result_sha256"]
    lineage = json.loads(data)["lineage"]
    assert len(lineage) == 12
    assert lineage[0]["windows"][-1]["end_sample"] == 160_000
    with pytest.raises(FileExistsError):
        verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert len(opened) == 16


@pytest.mark.parametrize("target,stage,expected_opens", [
    ("outcome", "admitted_artifacts", {"admitted_artifacts": 1}),
    ("audit", "admitted_artifacts", {"admitted_artifacts": 2}),
    ("machine", "admitted_artifacts", {"admitted_artifacts": 3}),
    ("noise", "admitted_artifacts", {"admitted_artifacts": 4}),
    ("waveform", "machine_waveforms", {"admitted_artifacts": 4, "machine_waveforms": 1}),
])
def test_tampering_stops_at_first_affected_input(batch_files, target, stage, expected_opens):
    root, binding, artifacts, output, waves = batch_files
    path = (waves[0] if target == "waveform" else
            root / next(item.relative_path for item in artifacts if item.buffer_key == f"{target}_bytes"))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(verification.WaveformVerificationFailed) as failure:
        verification._verify_batch(root, binding, artifacts, output, "scope", "commit")
    assert failure.value.report["failure_stage"] == stage
    assert failure.value.report["opened"] == expected_opens
    assert failure.value.report["verified_machine_parents_by_role"] == {}
    assert failure.value.__context__ is None
    assert not (output / "result.json").exists()
    assert (output / "failure.json").is_file()


def test_pending_seal_refuses_before_path_inspection(monkeypatch):
    monkeypatch.setattr(verification.seal, "APPROVAL_SHA256", None)

    def unexpected(*args, **kwargs):
        pytest.fail("Pending execution inspected a path")

    monkeypatch.setattr(verification, "_unredirected", unexpected)
    monkeypatch.setattr(verification, "inspect_scope", unexpected)
    with pytest.raises(PermissionError, match="requires approval"):
        verification.execute_approved(ROOT)


def test_scope_review_does_not_inspect_runtime_paths(monkeypatch):
    original = Path.stat
    forbidden = tuple(ROOT / name for name in ("data", "outputs", "results"))

    def checked_stat(path, *args, **kwargs):
        assert not any(path.is_relative_to(base) for base in forbidden)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", checked_stat)
    result = verification.inspect_scope(ROOT)
    scope = result["scope"]
    assert scope["noise_audio_open_budget"] == scope["experiment_query_budget"] == 0
    assert scope["maximum_attempts"] == 1
    assert len(scope["artifacts_in_read_order"]) == 4
    assert scope["admission_closure_sha256"] == verification.CLOSURE_SHA256


@pytest.mark.parametrize("scope_match", [True, False])
def test_approval_pins_scope_and_reviewed_commit(tmp_path, monkeypatch, scope_match):
    raw_scope = (ROOT / verification.SCOPE_PATH).read_bytes()
    scope_pin = hashlib.sha256(raw_scope).hexdigest()
    commit = "0" * 40
    approval = {
        "scope_id": verification.SCOPE_ID, "scope_sha256": scope_pin,
        "reviewed_commit": commit, "approved_by": "Generated fixture",
        "decision_date": "2026-11-27", "exact_decision": "Generated approval",
    }
    path = tmp_path / verification.APPROVAL_PATH
    path.parent.mkdir(parents=True)
    raw_approval = json.dumps(approval).encode()
    path.write_bytes(raw_approval)

    def git_show(command, *, cwd):
        assert cwd == tmp_path
        assert command == ["git", "show", f"{commit}:{verification.SCOPE_PATH}"]
        return raw_scope if scope_match else raw_scope + b"\n"

    monkeypatch.setattr(verification.subprocess, "check_output", git_show)
    if scope_match:
        verification._verify_approval(tmp_path, hashlib.sha256(raw_approval).hexdigest(),
                                      {"scope_sha256": scope_pin})
    else:
        with pytest.raises(ValueError, match="committed waveform scope"):
            verification._verify_approval(tmp_path, hashlib.sha256(raw_approval).hexdigest(),
                                          {"scope_sha256": scope_pin})
