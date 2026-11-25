"""Generated-file verification of the v2 kernel; no real metadata or grants."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import threading
import traceback
from unittest.mock import patch

import pytest

from argus.governance import matched_reference_input_read as v1_reader
from argus.governance import matched_reference_input_read_v2 as reader
from argus.governance import matched_reference_input_projection as v1
from argus.governance.matched_reference_input_diagnostics_v2 import (
    DiagnosticCode, InputAdmissionRejected, diagnostic_failure_record,
)
from tests.governance.test_matched_reference_input_projection import (
    canonical_sha, csv_bytes, digest, machine_rows, noise_rows,
)

PRIVATE = "GENERATED_PRIVATE_READER_SENTINEL_70e4c"


def test_source_contract_fixes_failure_fields_and_leaves_frozen_grants_unchanged(binding):
    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/evaluation/b5_input_admission_reader_v2.json").read_text(encoding="utf-8"))
    frozen = json.loads((root / "configs/evaluation/b5_input_admission_diagnostics_v2.json").read_text(encoding="utf-8"))
    assert contract["contract_id"] == reader.CONTRACT_ID
    authority = contract["authority"]
    assert authority["real_metadata_query_budget"] == authority["real_experiment_query_budget"] == 0
    for field in ("new_real_activation_or_cli", "real_metadata_execution_enabled", "prior_grants_renewed",
                  "audio_features_scores_or_training_access", "gate0_passed", "prior_real_failure_cause_established"):
        assert authority[field] is False
    for relative, pin in frozen["frozen_source_sha256"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == pin
    with patch.object(reader, "project_machine_inputs", side_effect=InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID)), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = assert_failure(caught.value, DiagnosticCode.SEMANTICS_INVALID)
    assert set(outcome) == set(contract["failure"]["outer_failure_fields"])
    assert set(outcome["diagnostic"]) == set(contract["failure"]["diagnostic_fields"])
    assert_spent(binding)


def generated_binding(root, *, newline="\n", reject=None):
    root.mkdir(parents=True)
    roles = v1.ArchiveRoleBinding((digest("generated-train-archive"),),
                                (digest("generated-eval-archive"),), digest("generated-role-config"))
    machines, noises = machine_rows(), noise_rows(roles)
    protected = dict.fromkeys(v1.SPLIT_COLUMNS, PRIVATE)
    protected["split_role"] = "final_target_test"
    machines.append(protected)
    if reject == "machine":
        machines[0]["condition_label"] = PRIVATE
    if reject == "noise":
        noises[0]["integrity_status"] = PRIVATE
    if reject == "isolation":
        noises[0]["expected_file_sha256"] = machines[0]["file_sha256"]
        noises[0]["observed_file_sha256"] = machines[0]["file_sha256"]
    split = csv_bytes(v1.SPLIT_COLUMNS, machines, newline)
    noise = csv_bytes(v1.DEMAND_AUDIT_COLUMNS, noises, newline)
    split_path, noise_path = root / "generated_split.csv", root / "generated_noise.csv"
    split_path.write_bytes(split)
    noise_path.write_bytes(noise)
    return reader.MatchedReferenceInputReadBinding(
        "generated-reader-v2", split_path, canonical_sha(split), noise_path, canonical_sha(noise),
        "generated-provenance-only", root / "generated-exclusive-output", roles,
    ), split, noise


@pytest.fixture
def binding(tmp_path):
    return generated_binding(tmp_path / "generated-fixtures")[0]


def assert_spent(binding):
    with patch("builtins.open", side_effect=AssertionError("Attempt reopened generated content")) as opened, \
            pytest.raises(reader.MatchedReferenceInputAttemptUnavailable) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    opened.assert_not_called()
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def assert_failure(error, code):
    outcome = json.loads(error.outcome_json)
    assert outcome["schema_version"] == 2 and outcome["contract_id"] == reader.CONTRACT_ID
    assert outcome["diagnostic"] == diagnostic_failure_record(InputAdmissionRejected(code))
    assert outcome["status"] == "FAILED_ATTEMPT_SPENT"
    assert outcome["packages_admitted"] is False
    assert outcome["batch_attempts_spent"] == 1
    assert outcome["refund"] is False and outcome["retry_permitted"] is False
    assert outcome["authority_authenticated_by_kernel"] is False
    assert error.__cause__ is None and error.__context__ is None
    public = str(error) + repr(error) + error.outcome_json + "".join(traceback.format_exception(error))
    assert PRIVATE not in public
    return outcome


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_generated_success_has_same_packages_and_receipts_as_frozen_v1(tmp_path, newline):
    binding, split, noise = generated_binding(tmp_path / "generated-fixtures", newline=newline)
    expected_machine = v1.project_machine_inputs(split,
        expected_canonical_sha256=canonical_sha(split), provenance_ref=binding.provenance_ref)
    expected_noise = v1.project_noise_inputs(noise,
        expected_canonical_sha256=canonical_sha(noise), provenance_ref=binding.provenance_ref,
        archive_roles=binding.archive_roles)
    original_open, writer, fsync = open, reader._write_exclusive, os.fsync
    opened, durable, synced = [], [], []
    def observed_sync(fd):
        fsync(fd)
        synced.append(fd)
    def observed_write(path, raw):
        before = len(synced)
        writer(path, raw)
        assert len(synced) == before + 1
        durable.append(path)
    def observed_open(path, mode="r", *args, **kwargs):
        path = Path(path)
        if mode == "rb":
            index = 1 if path == binding.split_input_path else 2
            assert path in (binding.split_input_path, binding.noise_input_path)
            assert binding.debit_path in durable
            assert binding.input_attempt_path(index) in durable
            if index == 2:
                assert binding.input_completion_path(1) in durable
            opened.append(path)
        else:
            assert mode == "xb" and path.parent == binding.output_directory
        return original_open(path, mode, *args, **kwargs)
    with patch("builtins.open", observed_open), patch.object(reader, "_write_exclusive", observed_write), \
            patch.object(os, "fsync", observed_sync):
        result = reader.read_bound_matched_reference_inputs_once(binding)
    assert opened == [binding.split_input_path, binding.noise_input_path]
    assert type(result) is v1_reader.MatchedReferenceInputReadResult
    assert result.machine_package_bytes == expected_machine.package_bytes
    assert result.noise_package_bytes == expected_noise.package_bytes
    with patch("builtins.open", side_effect=AssertionError("Delivery reread generated output")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("Delivery reread generated output")):
        delivered = result.to_dict()
    audit, outcome = delivered["audit"], delivered["outcome"]
    assert audit["machine_projection"] == json.loads(expected_machine.receipt_json)
    assert audit["noise_projection"] == json.loads(expected_noise.receipt_json)
    assert audit["output_rereads"] == 0
    assert outcome["schema_version"] == 2 and outcome["contract_id"] == reader.CONTRACT_ID
    assert "diagnostic" not in outcome
    assert outcome["status"] == "COMPLETED" and outcome["packages_admitted"] is True
    assert outcome["input_content_open_attempts"] == outcome["input_open_attempts_debited"] == 2
    assert outcome["input_indices_projected"] == [1, 2]
    assert outcome["machine_package_sha256"] == expected_machine.package_sha256
    assert outcome["noise_package_sha256"] == expected_noise.package_sha256
    assert outcome["audit_sha256"] == hashlib.sha256(result.audit_json.encode()).hexdigest()
    assert binding.outcome_path.samefile(binding.outcome_prepared_path)
    assert binding.outcome_path.read_text(encoding="utf-8") == result.outcome_json
    assert PRIVATE not in result.machine_package_bytes.decode() + result.audit_json + result.outcome_json
    assert_spent(binding)


@pytest.mark.parametrize("reject,attempts,projected,code", [
    ("machine", 1, [], DiagnosticCode.SEMANTICS_INVALID),
    ("noise", 2, [1], DiagnosticCode.SEMANTICS_INVALID),
    ("isolation", 2, [1, 2], DiagnosticCode.CROSS_DATASET_CONFLICT),
])
def test_actual_v2_codecs_keep_fixed_failure_code_and_sequential_stop(tmp_path, reject, attempts, projected, code):
    binding, _, _ = generated_binding(tmp_path / "generated-fixtures", reject=reject)
    with patch("builtins.open", wraps=open) as opened, pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = assert_failure(caught.value, code)
    assert [Path(call.args[0]) for call in opened.call_args_list if call.args[1] == "rb"] == \
        [binding.split_input_path, binding.noise_input_path][:attempts]
    assert outcome["input_open_attempts_debited"] == outcome["input_content_open_attempts"] == attempts
    assert outcome["input_indices_read_completed"] == list(range(1, attempts + 1))
    assert outcome["input_indices_projected"] == projected
    assert outcome["artifacts_written_before_failure"] == []
    assert not binding.machine_package_path.exists() and not binding.noise_package_path.exists()
    assert binding.outcome_path.read_text(encoding="utf-8") == caught.value.outcome_json
    if attempts == 1:
        assert not binding.input_attempt_path(2).exists()
    assert_spent(binding)


@pytest.mark.parametrize("input_index", [1, 2])
@pytest.mark.parametrize("code", tuple(DiagnosticCode))
def test_every_typed_code_survives_each_projection_boundary(binding, input_index, code):
    function = "project_machine_inputs" if input_index == 1 else "project_noise_inputs"
    with patch.object(reader, function, side_effect=InputAdmissionRejected(code)), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = assert_failure(caught.value, code)
    assert outcome["failure_stage"] == f"input_{input_index:02d}_hash_validation_and_projection"
    assert outcome["input_content_open_attempts"] == input_index
    assert outcome["input_indices_projected"] == list(range(1, input_index))
    assert_spent(binding)


@pytest.mark.parametrize("failure", ["hash", "utf8", "capacity", "missing", "unexpected"])
@pytest.mark.parametrize("input_index", [1, 2])
def test_content_failures_report_only_trusted_codes(binding, failure, input_index):
    path = binding.split_input_path if input_index == 1 else binding.noise_input_path
    code = {"hash": DiagnosticCode.DIGEST_MISMATCH, "utf8": DiagnosticCode.UTF8_INVALID,
            "capacity": DiagnosticCode.BUFFER_INVALID}.get(failure, DiagnosticCode.INTERNAL_ERROR)
    function = "project_machine_inputs" if input_index == 1 else "project_noise_inputs"
    with patch.object(reader, function, wraps=getattr(reader, function)) as codec:
        if failure == "hash":
            path.write_bytes(b"generated wrong digest\n")
        if failure == "utf8":
            path.write_bytes(b"\xff")
        if failure == "missing":
            path.unlink()
        if failure == "unexpected":
            codec.side_effect = ValueError("DIGEST_MISMATCH " + PRIVATE)
        capacity = "MAX_MACHINE_INPUT_BYTES" if input_index == 1 else "MAX_NOISE_INPUT_BYTES"
        with patch.object(reader, capacity, 1 if failure == "capacity" else getattr(reader, capacity)), \
                pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
            reader.read_bound_matched_reference_inputs_once(binding)
        outcome = assert_failure(caught.value, code)
        assert outcome["input_content_open_attempts"] == input_index
        assert outcome["input_indices_projected"] == list(range(1, input_index))
        assert outcome["input_indices_read_completed"] == list(range(1, input_index + (failure != "missing")))
        if failure in {"capacity", "missing"}:
            codec.assert_not_called()
    assert_spent(binding)


@pytest.mark.parametrize("target,attempts", [
    ("debit", 0), ("attempt1", 0), ("complete1", 1), ("attempt2", 1), ("complete2", 2),
    ("machine", 2), ("noise", 2), ("audit", 2), ("prepared", 2),
])
@pytest.mark.parametrize("partial", [False, True])
def test_write_failure_never_refunds_or_admits_partial_packages(binding, target, attempts, partial):
    path = {"debit": binding.debit_path, "attempt1": binding.input_attempt_path(1),
            "complete1": binding.input_completion_path(1), "attempt2": binding.input_attempt_path(2),
            "complete2": binding.input_completion_path(2), "machine": binding.machine_package_path,
            "noise": binding.noise_package_path, "audit": binding.audit_path,
            "prepared": binding.outcome_prepared_path}[target]
    writer = reader._write_exclusive
    def fail_write(candidate, raw):
        if candidate == path:
            if partial:
                writer(candidate, b'{"generated_partial":')
            raise OSError(PRIVATE)
        return writer(candidate, raw)
    with patch.object(reader, "_write_exclusive", fail_write), pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    outcome = assert_failure(caught.value, DiagnosticCode.INTERNAL_ERROR)
    assert outcome["input_open_attempts_debited"] == outcome["input_content_open_attempts"] == attempts
    if partial:
        assert path.read_bytes() == b'{"generated_partial":'
    assert_spent(binding)


@pytest.mark.parametrize("target", ["debit", "prepared", "failed_outcome"])
def test_fsync_failures_keep_reservation_and_do_not_publish_success(binding, target):
    writer, fsync, active = reader._write_exclusive, os.fsync, []
    failing_path = {"debit": binding.debit_path, "prepared": binding.outcome_prepared_path,
                    "failed_outcome": binding.outcome_path}[target]
    def writing(path, payload):
        active[:] = [path]
        return writer(path, payload)
    def syncing(fd):
        if active == [failing_path]:
            raise OSError(PRIVATE)
        return fsync(fd)
    with patch.object(reader, "_write_exclusive", writing), patch.object(os, "fsync", syncing), \
            patch.object(reader, "project_machine_inputs", side_effect=InputAdmissionRejected(DiagnosticCode.SCHEMA_MISMATCH)
                         if target == "failed_outcome" else None, wraps=reader.project_machine_inputs), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    code = DiagnosticCode.SCHEMA_MISMATCH if target == "failed_outcome" else DiagnosticCode.INTERNAL_ERROR
    outcome = assert_failure(caught.value, code)
    assert outcome["input_content_open_attempts"] == {"debit": 0, "prepared": 2, "failed_outcome": 1}[target]
    if target == "prepared":
        assert json.loads(binding.outcome_prepared_path.read_bytes())["status"] == "COMPLETED"
    if binding.outcome_path.exists():
        assert json.loads(binding.outcome_path.read_bytes())["status"] == "FAILED_ATTEMPT_SPENT"
    assert_spent(binding)


@pytest.mark.parametrize("competing", [False, True])
def test_failed_publication_cannot_replace_existing_outcome(binding, competing):
    link = os.link
    def publish(source, destination):
        if competing:
            Path(destination).write_bytes(b"generated-existing-outcome")
            return link(source, destination)
        raise OSError(PRIVATE)
    with patch.object(os, "link", publish), pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert_failure(caught.value, DiagnosticCode.INTERNAL_ERROR)
    assert json.loads(binding.outcome_prepared_path.read_bytes())["status"] == "COMPLETED"
    if competing:
        assert binding.outcome_path.read_bytes() == b"generated-existing-outcome"
    else:
        assert binding.outcome_path.read_text(encoding="utf-8") == caught.value.outcome_json
    assert_spent(binding)


def test_concurrent_generated_calls_allow_exactly_one_batch(binding):
    barrier = threading.Barrier(2)
    def run():
        barrier.wait(timeout=10)
        try:
            return reader.read_bound_matched_reference_inputs_once(binding)
        except reader.MatchedReferenceInputAttemptUnavailable:
            return None
    with patch("builtins.open", wraps=open) as opened, ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert sum(result is not None for result in results) == 1
    assert len([call for call in opened.call_args_list if call.args[1] == "rb"]) == 2
    assert_spent(binding)


def test_each_input_has_one_bounded_read_from_its_sole_open(binding):
    original_open, reads = open, []
    class ObservedStream:
        def __init__(self, stream, path):
            self.stream, self.path = stream, path
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def read(self, limit):
            reads.append((self.path, limit))
            return self.stream.read(limit)
    def observed(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        return ObservedStream(stream, Path(path)) if mode == "rb" else stream
    with patch("builtins.open", observed):
        reader.read_bound_matched_reference_inputs_once(binding)
    assert reads == [(binding.split_input_path, reader.MAX_MACHINE_INPUT_BYTES + 1),
                     (binding.noise_input_path, reader.MAX_NOISE_INPUT_BYTES + 1)]
    assert_spent(binding)


def test_invalid_binding_discards_internal_context_before_all_io(binding):
    invalid = replace(binding, split_expected_canonical_sha256=PRIVATE)
    with patch("builtins.open", side_effect=AssertionError("Preflight opened content")) as opened, \
            patch.object(Path, "mkdir", side_effect=AssertionError("Preflight reserved output")) as mkdir, \
            pytest.raises(InputAdmissionRejected) as caught:
        reader.read_bound_matched_reference_inputs_once(invalid)
    assert caught.value.code is DiagnosticCode.INTERNAL_ERROR
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    opened.assert_not_called()
    mkdir.assert_not_called()


def test_unwritable_reservation_has_no_content_open_or_private_context(binding):
    with patch.object(Path, "mkdir", side_effect=PermissionError(PRIVATE)), \
            patch("builtins.open", side_effect=AssertionError("Unreserved batch opened content")) as opened, \
            pytest.raises(InputAdmissionRejected) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert caught.value.code is DiagnosticCode.INTERNAL_ERROR
    assert caught.value.__context__ is None
    opened.assert_not_called()
    assert not binding.output_directory.exists()


def test_real_entry_point_refuses_without_inspecting_bindings_or_any_io(binding):
    with patch.object(reader, "_read_once", side_effect=AssertionError("Real kernel invoked")) as kernel, \
            patch.object(reader, "_validate_binding", side_effect=AssertionError("Real binding inspected")) as validate, \
            patch("builtins.open", side_effect=AssertionError("Real file opened")) as opened, \
            patch.object(Path, "mkdir", side_effect=AssertionError("Real output reserved")) as mkdir, \
            pytest.raises(PermissionError, match="no real metadata execution authority"):
        reader.read_real_matched_reference_inputs_once(binding, execution_enabled=True, query_budget=1)
    for spy in (kernel, validate, opened, mkdir):
        spy.assert_not_called()
