"""Generated-only fault/order/accounting checks for the two-input kernel."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import traceback
from unittest.mock import patch

import pytest

from argus.governance import matched_reference_input_read as reader
from argus.governance.matched_reference_input_projection import (
    ArchiveRoleBinding, MatchedReferenceInputProjection,
)

SPLIT_BYTES = b"generated split metadata fixture\n"
NOISE_BYTES = b"generated noise metadata fixture\n"


@pytest.fixture
def binding(tmp_path):
    split, noise = tmp_path / "generated_split.csv", tmp_path / "generated_noise.csv"
    split.write_bytes(SPLIT_BYTES)
    noise.write_bytes(NOISE_BYTES)
    return reader.MatchedReferenceInputReadBinding(
        "generated-batch-v1", split, hashlib.sha256(SPLIT_BYTES).hexdigest(),
        noise, hashlib.sha256(NOISE_BYTES).hexdigest(), "generated-provenance-only",
        tmp_path / "generated-immutable-output",
        ArchiveRoleBinding(("1" * 64,), ("2" * 64,), "3" * 64),
    )


def projection(raw, kind):
    package = json.dumps({"generated_package": kind}, sort_keys=True).encode()
    return MatchedReferenceInputProjection(package, json.dumps({
        "generated_projection": True, "source_raw_sha256": hashlib.sha256(raw).hexdigest(),
        "source_canonical_lf_sha256": hashlib.sha256(raw).hexdigest(),
        "source_byte_count": len(raw), "package_sha256": hashlib.sha256(package).hexdigest(),
        "package_byte_count": len(package),
    }, sort_keys=True))


@pytest.fixture
def codecs(monkeypatch):
    calls = []
    def machine(raw, **kwargs):
        assert raw == SPLIT_BYTES
        calls.append(("machine", kwargs))
        return projection(raw, "machine")
    def noise(raw, **kwargs):
        assert raw == NOISE_BYTES
        calls.append(("noise", kwargs))
        return projection(raw, "noise")
    monkeypatch.setattr(reader, "project_machine_inputs", machine)
    monkeypatch.setattr(reader, "project_noise_inputs", noise)
    monkeypatch.setattr(reader, "validate_machine_noise_byte_isolation", lambda *_: None)
    return calls


def assert_retry_refused(binding):
    with patch("builtins.open", side_effect=AssertionError("retry opened content")), \
            pytest.raises(reader.MatchedReferenceInputAttemptUnavailable):
        reader.read_bound_matched_reference_inputs_once(binding)


def test_debit_and_input_journals_precede_exact_two_opens_and_delivery_has_no_reread(binding, codecs):
    original_open, events = open, []
    def observed(path, mode="r", *args, **kwargs):
        path = Path(path)
        events.append((path, mode))
        if mode == "rb":
            index = 1 if path == binding.split_input_path else 2
            assert binding.debit_path.is_file()
            assert binding.input_attempt_path(index).is_file()
            if index == 2:
                assert binding.input_completion_path(1).is_file()
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", observed):
        result = reader.read_bound_matched_reference_inputs_once(binding)
    assert [(path, mode) for path, mode in events if mode == "rb"] == [
        (binding.split_input_path, "rb"), (binding.noise_input_path, "rb")]
    assert events[0] == (binding.debit_path, "xb")
    assert events[-1] == (binding.outcome_prepared_path, "xb")
    assert binding.outcome_path.samefile(binding.outcome_prepared_path)
    assert [kind for kind, _ in codecs] == ["machine", "noise"]
    assert codecs[0][1]["expected_canonical_sha256"] == binding.split_expected_canonical_sha256
    assert codecs[1][1]["archive_roles"] is binding.archive_roles
    with patch("builtins.open", side_effect=AssertionError("delivery reopened an artifact")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("delivery reread bytes")):
        delivered = result.to_dict()
    outcome = delivered["outcome"]
    assert outcome["input_open_attempts_debited"] == 2
    assert outcome["input_indices_content_open_attempted"] == [1, 2]
    assert outcome["input_content_open_attempts"] == 2
    assert outcome["input_indices_read_completed"] == [1, 2]
    assert outcome["input_indices_projected"] == [1, 2]
    assert outcome["packages_admitted"] is True
    assert delivered["audit"]["authority_authenticated_by_kernel"] is False
    assert_retry_refused(binding)
    with pytest.raises(FrozenInstanceError):
        result.outcome_json = "changed"


@pytest.mark.parametrize("input_index", [1, 2])
def test_failed_open_spends_reserved_attempt_and_stops_later_input(binding, codecs, input_index):
    missing = binding.split_input_path if input_index == 1 else binding.noise_input_path
    missing.unlink()
    with pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_open_attempts_debited"] == input_index
    assert outcome["input_content_open_attempts"] == input_index
    assert outcome["input_indices_read_completed"] == list(range(1, input_index))
    assert outcome["input_indices_projected"] == list(range(1, input_index))
    assert outcome["failure_stage"] == f"input_{input_index:02d}_content_open_and_read"
    assert [kind for kind, _ in codecs] == (["machine"] if input_index == 2 else [])
    assert outcome["packages_admitted"] is False
    assert not binding.machine_package_path.exists()
    assert_retry_refused(binding)


def test_path_redirection_after_reservation_distinguishes_debit_from_open_attempt(binding, codecs):
    original, split_checks = reader._unredirected, []
    def redirected_later(path):
        if path == binding.split_input_path:
            split_checks.append(path)
            if len(split_checks) == 2:
                raise ValueError("generated later link redirection")
        return original(path)
    with patch.object(reader, "_unredirected", redirected_later), \
            patch("builtins.open", wraps=open) as opened, \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_indices_attempted"] == [1]
    assert outcome["input_indices_content_open_attempted"] == []
    assert outcome["input_open_attempts_debited"] == 1
    assert outcome["input_content_open_attempts"] == 0
    assert all(call.args[1] != "rb" for call in opened.call_args_list)
    assert codecs == []
    assert_retry_refused(binding)


def test_unwritable_output_reservation_never_opens_content_or_leaks_os_error(binding):
    with patch.object(Path, "mkdir", side_effect=PermissionError("private-value-from-os")), \
            patch("builtins.open", side_effect=AssertionError("unreserved batch opened content")), \
            pytest.raises(ValueError, match="reservation could not be established") as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert "private-value" not in str(error.value)
    assert not binding.output_directory.exists()


@pytest.mark.parametrize("input_index", [1, 2])
def test_projection_rejection_never_leaks_error_values_and_stops_later_input(binding, codecs, input_index):
    target = "project_machine_inputs" if input_index == 1 else "project_noise_inputs"
    secret = "protected-row-secret-do-not-export"
    with patch.object(reader, target, side_effect=ValueError(secret)), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_indices_read_completed"] == list(range(1, input_index + 1))
    assert outcome["input_indices_projected"] == list(range(1, input_index))
    assert outcome["failure_stage"] == f"input_{input_index:02d}_hash_validation_and_projection"
    assert secret not in str(error.value)
    assert secret not in error.value.outcome_json
    assert secret not in "".join(traceback.format_exception(error.value))
    assert secret not in binding.outcome_path.read_text(encoding="utf-8")
    assert not binding.machine_package_path.exists()
    assert_retry_refused(binding)


def test_read_error_counts_attempt_without_completed_read_and_sanitizes_os_error(binding, codecs):
    original_open, opened = open, []
    class BrokenStream(io.BytesIO):
        def read(self, *_):
            raise OSError("protected-value-from-read-error")
    def fail_read(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(Path(path))
            return BrokenStream()
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", fail_read), pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert opened == [binding.split_input_path]
    assert outcome["input_indices_attempted"] == [1]
    assert outcome["input_indices_read_completed"] == []
    assert "protected-value" not in error.value.outcome_json
    assert codecs == []
    assert_retry_refused(binding)


@pytest.mark.parametrize("input_index", [1, 2])
def test_software_capacity_stops_before_projection_and_later_content(binding, codecs, monkeypatch, input_index):
    name = "MAX_MACHINE_INPUT_BYTES" if input_index == 1 else "MAX_NOISE_INPUT_BYTES"
    monkeypatch.setattr(reader, name, 2)
    with pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_open_attempts_debited"] == input_index
    assert outcome["input_indices_projected"] == list(range(1, input_index))
    assert outcome["packages_admitted"] is False
    assert [kind for kind, _ in codecs] == (["machine"] if input_index == 2 else [])


def test_each_source_has_one_bounded_read_call(binding, codecs):
    original_open, limits = open, []
    class ObservedStream(io.BytesIO):
        def read(self, size=-1):
            limits.append(size)
            return super().read(size)
    def observed(path, mode="r", *args, **kwargs):
        if mode == "rb":
            return ObservedStream(SPLIT_BYTES if Path(path) == binding.split_input_path else NOISE_BYTES)
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", observed):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert limits == [reader.MAX_MACHINE_INPUT_BYTES + 1, reader.MAX_NOISE_INPUT_BYTES + 1]


@pytest.mark.parametrize("failed_stage,attempted", [
    ("batch_debit_write", 0), ("input_01_attempt_journal_write", 0),
    ("input_01_completion_journal_write", 1), ("input_02_attempt_journal_write", 1),
    ("input_02_completion_journal_write", 2), ("machine_package_write", 2),
    ("noise_package_write", 2), ("audit_write", 2), ("completed_outcome_write", 2),
])
def test_each_write_failure_keeps_reservation_and_exact_exposure_accounting(binding, codecs, failed_stage, attempted):
    paths = {"batch_debit_write": binding.debit_path,
        "input_01_attempt_journal_write": binding.input_attempt_path(1),
        "input_01_completion_journal_write": binding.input_completion_path(1),
        "input_02_attempt_journal_write": binding.input_attempt_path(2),
        "input_02_completion_journal_write": binding.input_completion_path(2),
        "machine_package_write": binding.machine_package_path, "noise_package_write": binding.noise_package_path,
        "audit_write": binding.audit_path, "completed_outcome_write": binding.outcome_prepared_path}
    writer = reader._write_exclusive
    def fail(path, payload):
        if path == paths[failed_stage]:
            raise OSError("private-metadata-from-writer")
        return writer(path, payload)
    with patch.object(reader, "_write_exclusive", fail), pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["failure_stage"] == failed_stage
    assert outcome["input_open_attempts_debited"] == attempted
    assert outcome["batch_attempts_spent"] == 1
    assert outcome["packages_admitted"] is False
    assert binding.output_directory.is_dir()
    assert "private-metadata" not in error.value.outcome_json
    assert_retry_refused(binding)


@pytest.mark.parametrize("target_name", ["debit", "attempt", "outcome"])
def test_partial_receipt_is_never_replaced_and_blocks_retry(binding, codecs, target_name):
    path = {"debit": binding.debit_path, "attempt": binding.input_attempt_path(1),
            "outcome": binding.outcome_prepared_path}[target_name]
    writer = reader._write_exclusive
    partial = b'{"generated_partial":'
    def partial_write(target, payload):
        if target == path:
            with open(target, "xb") as stream:
                stream.write(partial)
                stream.flush()
                os.fsync(stream.fileno())
            raise OSError("generated write interrupted")
        return writer(target, payload)
    with patch.object(reader, "_write_exclusive", partial_write), pytest.raises(reader.MatchedReferenceInputReadFailed):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert path.read_bytes() == partial
    assert_retry_refused(binding)


def test_fsync_failure_on_debit_prevents_all_input_opens(binding, codecs):
    fsync, calls = os.fsync, []
    def fail_first(fd):
        calls.append(fd)
        if len(calls) == 1:
            raise OSError("generated durable-write failure")
        return fsync(fd)
    with patch.object(os, "fsync", fail_first), pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert json.loads(error.value.outcome_json)["input_indices_attempted"] == []
    assert binding.debit_path.is_file()
    assert codecs == []
    assert_retry_refused(binding)


def test_complete_payload_fsync_failure_cannot_publish_completed_acceptance(binding, codecs):
    writer, fsync, active_path = reader._write_exclusive, os.fsync, []
    def writing(path, payload):
        active_path[:] = [path]
        return writer(path, payload)
    def fail_prepared(fd):
        if active_path == [binding.outcome_prepared_path]:
            raise OSError("generated fsync failure after complete payload write")
        return fsync(fd)
    with patch.object(reader, "_write_exclusive", writing), patch.object(os, "fsync", fail_prepared), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert json.loads(binding.outcome_prepared_path.read_bytes())["status"] == "COMPLETED"
    assert json.loads(binding.outcome_path.read_bytes())["status"] == "FAILED_ATTEMPT_SPENT"
    assert json.loads(error.value.outcome_json)["packages_admitted"] is False
    assert_retry_refused(binding)


def test_publication_failure_preserves_prepared_payload_and_records_failed_final_outcome(binding, codecs):
    with patch.object(os, "link", side_effect=OSError("generated publication failure")), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["failure_stage"] == "completed_outcome_publish"
    assert json.loads(binding.outcome_prepared_path.read_bytes())["status"] == "COMPLETED"
    assert json.loads(binding.outcome_path.read_bytes())["status"] == "FAILED_ATTEMPT_SPENT"
    assert_retry_refused(binding)


def test_publication_never_replaces_an_existing_outcome(binding, codecs):
    original_link, sentinel = os.link, b"generated existing final outcome"
    def competing_publication(source, target):
        with open(target, "xb") as stream:
            stream.write(sentinel)
        return original_link(source, target)
    with patch.object(os, "link", competing_publication), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert binding.outcome_path.read_bytes() == sentinel
    assert json.loads(error.value.outcome_json)["packages_admitted"] is False
    assert_retry_refused(binding)


def generated_projection_binding(tmp_path):
    # These helpers construct only generated CSV rows from source schemas.
    from tests.governance import test_matched_reference_input_projection as generated
    roles = ArchiveRoleBinding((generated.digest("generated-train-archive"),),
                               (generated.digest("generated-eval-archive"),),
                               generated.digest("generated-role-config"))
    machine_rows = generated.machine_rows()
    protected = dict.fromkeys(generated.SPLIT_COLUMNS, "GENERATED_PROTECTED_SENTINEL")
    protected["split_role"] = "final_target_test"
    machine_rows.append(protected)
    split_raw = generated.csv_bytes(generated.SPLIT_COLUMNS, machine_rows, "\r\n")
    noise_raw = generated.csv_bytes(generated.projection.DEMAND_AUDIT_COLUMNS, generated.noise_rows(roles))
    split, noise = tmp_path / "generated_schema_split.csv", tmp_path / "generated_schema_noise.csv"
    split.write_bytes(split_raw)
    noise.write_bytes(noise_raw)
    return reader.MatchedReferenceInputReadBinding(
        "generated-schema-batch-v1", split, generated.canonical_sha(split_raw),
        noise, generated.canonical_sha(noise_raw), "generated-schema-provenance",
        tmp_path / "generated-schema-output", roles)


def test_generated_schema_composition_returns_filtered_packages_with_exact_two_opens(tmp_path):
    binding = generated_projection_binding(tmp_path)
    original_open, opened = open, []
    def observed(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(Path(path))
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", observed):
        result = reader.read_bound_matched_reference_inputs_once(binding)
    assert opened == [binding.split_input_path, binding.noise_input_path]
    machine, noise = json.loads(result.machine_package_bytes), json.loads(result.noise_package_bytes)
    assert len(machine["records"]) == 12
    assert len(noise["records"]) == 4
    assert "GENERATED_PROTECTED_SENTINEL" not in result.machine_package_bytes.decode()
    assert "GENERATED_PROTECTED_SENTINEL" not in result.audit_json
    assert json.loads(result.outcome_json)["packages_admitted"] is True


def test_generated_real_codec_hash_rejection_stops_before_noise_open(tmp_path):
    binding = replace(generated_projection_binding(tmp_path), split_expected_canonical_sha256="f" * 64)
    original_open, opened = open, []
    def observed(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(Path(path))
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", observed), pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert opened == [binding.split_input_path]
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_content_open_attempts"] == 1
    assert outcome["input_indices_read_completed"] == [1]
    assert outcome["input_indices_projected"] == []
    assert outcome["packages_admitted"] is False


def test_declared_cross_dataset_byte_collision_prevents_all_package_writes(binding, codecs):
    with patch.object(reader, "validate_machine_noise_byte_isolation", side_effect=ValueError("generated overlap")), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as error:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = json.loads(error.value.outcome_json)
    assert outcome["input_indices_projected"] == [1, 2]
    assert outcome["failure_stage"] == "declared_cross_dataset_byte_isolation_validation"
    assert not binding.machine_package_path.exists()
    assert not binding.noise_package_path.exists()
    assert_retry_refused(binding)


@pytest.mark.parametrize("changes", [
    {"grant_id": "../other"}, {"provenance_ref": "bad\ncontrol"},
    {"split_expected_canonical_sha256": "invalid"}, {"noise_expected_canonical_sha256": "0" * 63},
    {"split_input_path": Path("relative.csv")}, {"output_directory": Path("relative-output")},
    {"archive_roles": ArchiveRoleBinding(("1" * 64,), ("1" * 64,), "3" * 64)},
])
def test_invalid_bindings_reject_before_reservation_or_content(binding, changes):
    with patch("builtins.open", side_effect=AssertionError("invalid binding opened content")), \
            pytest.raises(ValueError):
        reader.read_bound_matched_reference_inputs_once(replace(binding, **changes))
    assert not binding.output_directory.exists()


def test_same_input_path_and_hard_link_aliases_reject_before_reservation(binding):
    with pytest.raises(ValueError, match="alias"):
        reader.read_bound_matched_reference_inputs_once(replace(binding, noise_input_path=binding.split_input_path))
    binding.noise_input_path.unlink()
    os.link(binding.split_input_path, binding.noise_input_path)
    with pytest.raises(ValueError, match="hard-link"):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert not binding.output_directory.exists()


def test_input_inside_output_directory_rejects_before_writes(binding):
    with patch("builtins.open", side_effect=AssertionError("aliased output opened content")), \
            pytest.raises(ValueError, match="alias"):
        reader.read_bound_matched_reference_inputs_once(
            replace(binding, output_directory=binding.split_input_path.parent))


def test_existing_input_directory_is_rejected_before_batch_reservation(binding):
    binding.split_input_path.unlink()
    binding.split_input_path.mkdir()
    with patch("builtins.open", side_effect=AssertionError("non-regular input opened")), \
            pytest.raises(ValueError, match="regular files"):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert not binding.output_directory.exists()


@pytest.mark.parametrize("path_kind", ["split", "noise", "output", "output_parent"])
def test_redirected_path_rejects_before_content_or_reservation(binding, path_kind):
    target = {"split": binding.split_input_path, "noise": binding.noise_input_path,
              "output": binding.output_directory, "output_parent": binding.output_directory.parent}[path_kind]
    is_symlink = Path.is_symlink
    with patch.object(Path, "is_symlink", lambda path: path == target or is_symlink(path)), \
            patch("builtins.open", side_effect=AssertionError("linked input opened content")), \
            pytest.raises(ValueError, match="links"):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert not binding.output_directory.exists()


def test_existing_empty_or_partial_destination_never_gets_reused(binding):
    binding.output_directory.mkdir()
    assert_retry_refused(binding)
    binding.debit_path.write_bytes(b"generated partial prior reservation")
    assert_retry_refused(binding)
    assert binding.debit_path.read_bytes() == b"generated partial prior reservation"


def test_concurrent_calls_allow_one_batch_and_exact_two_total_input_opens(binding, codecs):
    original_open, opened, start = open, [], threading.Barrier(2)
    def observed(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(Path(path))
        return original_open(path, mode, *args, **kwargs)
    def call():
        start.wait(timeout=10)
        try:
            return reader.read_bound_matched_reference_inputs_once(binding)
        except reader.MatchedReferenceInputAttemptUnavailable:
            return "unavailable"
    with patch("builtins.open", observed), ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: call(), range(2)))
    assert sum(type(result) is reader.MatchedReferenceInputReadResult for result in results) == 1
    assert results.count("unavailable") == 1
    assert opened == [binding.split_input_path, binding.noise_input_path]
    assert_retry_refused(binding)
