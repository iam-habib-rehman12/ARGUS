"""Exercise the post-admission boundary with generated producer outputs."""

from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import wave

import pytest

from argus.audio.matched_reference_waveform_buffers import verify_machine_waveform_buffer
from argus.governance import matched_reference_admitted_packages as consumer
from argus.governance.b5_input_admission import _canonical
from argus.governance.matched_reference_input_read_v3 import read_bound_matched_reference_inputs_once
from tests.governance.test_matched_reference_machine_paths_v3 import (
    generated_reader_binding, paths, producer,
)


ROOT = Path(__file__).resolve().parents[2]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def generated_batch(tmp_path, paths, producer):
    split, _, _ = producer
    bindings = generated_reader_binding(tmp_path, split, paths)
    result = read_bound_matched_reference_inputs_once(bindings)
    metadata = bindings.metadata
    buffers = {
        "outcome_bytes": result.outcome_json.encode(),
        "audit_bytes": result.audit_json.encode(),
        "machine_bytes": result.machine_package_bytes,
        "noise_bytes": result.noise_package_bytes,
    }
    admission = consumer.ClosedAdmission(
        metadata.grant_id, digest(buffers["outcome_bytes"]), metadata.provenance_ref,
        metadata.split_expected_canonical_sha256, metadata.noise_expected_canonical_sha256,
        paths, metadata.archive_roles,
    )
    return admission, buffers


def repin_generated_batch(admission, buffers, package_name, change):
    package_key = f"{package_name}_bytes"
    package = json.loads(buffers[package_key])
    change(package)
    buffers[package_key] = _canonical(package).encode()
    package_pin = digest(buffers[package_key])
    audit = json.loads(buffers["audit_bytes"])
    audit[f"{package_name}_package_sha256"] = package_pin
    audit[f"{package_name}_projection"].update(package_sha256=package_pin,
                                               package_byte_count=len(buffers[package_key]))
    buffers["audit_bytes"] = _canonical(audit).encode()
    outcome = json.loads(buffers["outcome_bytes"])
    outcome[f"{package_name}_package_sha256"] = package_pin
    outcome["audit_sha256"] = digest(buffers["audit_bytes"])
    buffers["outcome_bytes"] = _canonical(outcome).encode()
    return replace(admission, outcome_sha256=digest(buffers["outcome_bytes"]))


def test_source_binding_never_reads_runtime_packages(monkeypatch):
    original_read = Path.read_bytes

    def checked_read(path):
        assert path.relative_to(ROOT).parts[0] in {"docs", "src", "configs"}
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    binding = consumer.inspect_closed_admission(ROOT)
    assert binding.grant_id == consumer.REQUEST_ID
    assert len(binding.outcome_sha256) == 64


def test_admitted_buffers_round_trip_without_file_reads(generated_batch, monkeypatch):
    admission, buffers = generated_batch

    def reject_open(*args, **kwargs):
        pytest.fail("Package consumer attempted a file read")

    monkeypatch.setattr(Path, "open", reject_open)
    monkeypatch.setattr("builtins.open", reject_open)
    package = consumer.load_admitted_packages(admission, **buffers)
    assert len(package.machine_parents) == 12
    assert {item.pool_role for item in package.noise_parents} == {
        consumer.TRAIN_NOISE_ROLE, consumer.EVAL_NOISE_ROLE,
    }
    selection = next(item for item in package.machine_parents
                     if item.identity.split_role == "model_selection_source")
    assert package.machine_for(selection.identity.file_id, operation="model_comparison") == selection
    with pytest.raises(ValueError, match="forbidden for model_fitting"):
        package.machine_for(selection.identity.file_id, operation="model_fitting")


@pytest.mark.parametrize("key,label", [
    ("outcome_bytes", "Outcome"), ("audit_bytes", "Audit"),
    ("machine_bytes", "Machine package"), ("noise_bytes", "Noise package"),
])
def test_any_changed_buffer_fails_its_exact_digest(generated_batch, key, label):
    admission, buffers = generated_batch
    buffers[key] += b"\n"
    with pytest.raises(ValueError, match=label + " SHA-256"):
        consumer.load_admitted_packages(admission, **buffers)


@pytest.mark.parametrize("name,field,value,message", [
    ("machine", "split_role", "final_target_test", "outside the admitted source roles"),
    ("machine", "access_class", "unrestricted", "routing differs"),
    ("machine", "repository_relative_path", "data/raw/wrong.wav", "path mapping differs"),
    ("noise", "pool_role", "unknown", "outside its assigned pool"),
])
def test_even_rehashed_generated_packages_reject_out_of_scope_declarations(
    generated_batch, name, field, value, message,
):
    admission, buffers = generated_batch
    updated = repin_generated_batch(
        admission, buffers, name, lambda package: package["records"][0].update({field: value}),
    )
    with pytest.raises(ValueError, match=message):
        consumer.load_admitted_packages(updated, **buffers)


def wav_buffer(sample_count=160_000, sample_rate=16_000):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, sample_rate, sample_count, "NONE", "not compressed"))
        stream.writeframes(b"\x01\x00" * sample_count)
    return buffer.getvalue()


@pytest.mark.parametrize("frames,rate,adjustment,expected_error", [
    (160_000, 16_000, None, None),
    (159_999, 16_000, None, "sample count"),
    (160_000, 8_000, None, "format"),
    (160_000, 16_000, "truncate", "truncated"),
    (160_000, 16_000, "partial_frame", "beyond its declared frame count"),
])
def test_supplied_waveform_hash_and_bounds(generated_batch, frames, rate, adjustment, expected_error):
    admission, buffers = generated_batch
    payload = wav_buffer(frames, rate)
    if adjustment == "truncate":
        payload = payload[:-2]
    if adjustment == "partial_frame":
        extended = bytearray(payload + b"\x01\x00")
        struct.pack_into("<I", extended, 4, len(extended) - 8)
        struct.pack_into("<I", extended, 40, frames * 2 + 1)
        payload = bytes(extended)

    def bind_generated_waveform(package):
        row = next(row for row in package["records"] if row["split_role"] == "model_train_source_normal")
        row["file_sha256"] = digest(payload)

    updated = repin_generated_batch(admission, buffers, "machine", bind_generated_waveform)
    package = consumer.load_admitted_packages(updated, **buffers)
    parent = next(item for item in package.machine_parents if item.identity.file_sha256 == digest(payload))
    args = {"file_id": parent.identity.file_id, "operation": "model_fitting"}
    with pytest.raises(ValueError, match="SHA-256"):
        verify_machine_waveform_buffer(package, **args, wav_bytes=payload + b"x")
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            verify_machine_waveform_buffer(package, **args, wav_bytes=payload)
    else:
        checked = verify_machine_waveform_buffer(package, **args, wav_bytes=payload)
        assert checked.parent == parent and checked.sample_count == 160_000
        assert [(w.start_sample, w.end_sample) for w in checked.windows] == [
            (i * 32_000, (i + 1) * 32_000) for i in range(5)
        ]


def test_buffer_verifier_checks_operation_before_buffer_identity(generated_batch, monkeypatch):
    admission, buffers = generated_batch
    package = consumer.load_admitted_packages(admission, **buffers)
    selection = next(item for item in package.machine_parents
                     if item.identity.split_role == "model_selection_source")

    def reject_decode(*args, **kwargs):
        pytest.fail("The verifier tried to decode a forbidden waveform")

    monkeypatch.setattr(wave, "open", reject_decode)
    with pytest.raises(ValueError, match="forbidden for model_fitting"):
        verify_machine_waveform_buffer(
            package, file_id=selection.identity.file_id, operation="model_fitting", wav_bytes=b"wrong hash",
        )
