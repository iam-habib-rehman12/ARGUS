"""Generated-only diagnostics, simulated batches and frozen-kernel accounting.

Fixtures are declared in memory or created afresh under pytest's tmp_path.
The only persistent input read outside tmp_path is the contract and its exact
eight frozen source files. No real metadata, activation or spent ledger is used.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import pytest

from argus.governance import matched_reference_input_projection as v1
from argus.governance import matched_reference_input_projection_v2 as v2
from argus.governance import matched_reference_input_read as reader
from argus.governance.matched_reference_input_diagnostics_v2 import (
    DiagnosticCode, InputAdmissionRejected, diagnostic_code,
    diagnostic_failure_record, sanitize_rejections,
)
from tests.governance.test_matched_reference_input_projection import (
    canonical_sha, csv_bytes, digest, machine_rows, noise_rows,
)

_PRIVATE = "PRIVATE_GENERATED_DIAGNOSTIC_SENTINEL_2ae59061"
_PROVENANCE = "generated-fixture-evidence"
_CODES = (
    "BUFFER_INVALID", "PIN_INVALID", "PROVENANCE_INVALID", "UTF8_INVALID",
    "DIGEST_MISMATCH", "SCHEMA_MISMATCH", "CSV_MALFORMED", "ROUTING_INVALID",
    "SEMANTICS_INVALID", "IDENTITY_CONFLICT", "MISSING_REQUIRED_CELL",
    "ARCHIVE_BINDING_INVALID", "CROSS_DATASET_CONFLICT", "INTERNAL_ERROR",
)
_FAILURE_FIELDS = (
    "schema_version", "contract_id", "status", "diagnostic_code",
    "source_values_or_exception_text_included", "access_permission_granted",
)
_FROZEN_SOURCE_FILES = (
    "configs/evaluation/b5_matched_reference_input_admission_v1.json",
    "docs/audits/b5_input_admission_activation_2026_11_19_v1/approval.json",
    "docs/audits/b5_input_admission_activation_2026_11_19_v1/closure.json",
    "docs/b5_matched_reference_input_admission.md",
    "src/argus/governance/b5_input_admission_activation.py",
    "src/argus/governance/matched_reference_input_projection.py",
    "src/argus/governance/matched_reference_input_read.py",
    "src/argus/governance/selection_metadata_read.py",
)


def _failure(code):
    return {
        "schema_version": 2, "contract_id": "b5-input-admission-diagnostics-v2",
        "status": "REJECTED", "diagnostic_code": code.value,
        "source_values_or_exception_text_included": False,
        "access_permission_granted": False,
    }


def _assert_public_error(error, code):
    assert type(error) is InputAdmissionRejected
    assert diagnostic_code(error) is code
    assert str(error) == code.value
    assert repr(error) == f"InputAdmissionRejected({code.value})"
    report = diagnostic_failure_record(error)
    assert report == _failure(code)
    serialized = json.dumps(report, sort_keys=True)
    assert json.loads(serialized) == report
    assert _PRIVATE not in str(error) + repr(error) + serialized
    return serialized


def test_contract_pins_fixed_codes_fields_and_zero_real_authority_to_frozen_source():
    checkpoint = Path(__file__).resolve().parents[2]
    contract = json.loads((checkpoint / "configs/evaluation/b5_input_admission_diagnostics_v2.json")
                          .read_text(encoding="utf-8"))
    assert tuple(DiagnosticCode.__members__) == _CODES
    assert tuple(code.value for code in DiagnosticCode) == _CODES
    assert tuple(contract["diagnostic_codes"]) == _CODES
    assert tuple(contract["classification"]["public_failure_fields"]) == _FAILURE_FIELDS
    assert contract["classification"]["exception_text_matching"] is False
    assert contract["classification"]["unexpected_errors"] == "INTERNAL_ERROR"
    assert contract["mode"] == "pure_codec_and_generated_verification_only"
    authority = contract["authority"]
    for field in (
        "new_real_reader_or_activation", "real_metadata_execution_enabled",
        "prior_grants_renewed", "real_packages_admitted_by_diagnostics",
        "audio_features_scores_or_training_access", "gate0_passed",
    ):
        assert authority[field] is False
    assert authority["real_metadata_query_budget"] == 0
    assert authority["real_experiment_query_budget"] == 0
    pins = contract["frozen_source_sha256"]
    assert tuple(pins) == _FROZEN_SOURCE_FILES
    for relative in _FROZEN_SOURCE_FILES:
        assert hashlib.sha256((checkpoint / relative).read_bytes()).hexdigest() == pins[relative]


@pytest.mark.parametrize("code", tuple(DiagnosticCode))
def test_fixed_typed_code_and_failure_record_round_trip(code):
    error = InputAdmissionRejected(code)
    assert error.code is code
    assert error.args == (code.value,)
    _assert_public_error(error, code)


@pytest.mark.parametrize("field", ["code", "_code", "args", "__notes__"])
@pytest.mark.parametrize("operation", ["assign", "delete"])
def test_public_rejection_code_and_args_are_immutable(field, operation):
    error = InputAdmissionRejected(DiagnosticCode.UTF8_INVALID)
    with pytest.raises(AttributeError):
        if operation == "assign":
            setattr(error, field, _PRIVATE)
        else:
            delattr(error, field)
    assert error.code is DiagnosticCode.UTF8_INVALID
    assert error.args == ("UTF8_INVALID",)
    _assert_public_error(error, DiagnosticCode.UTF8_INVALID)


def test_public_rejection_refuses_caller_notes_without_echoing_the_payload():
    error = InputAdmissionRejected(DiagnosticCode.UTF8_INVALID)
    with pytest.raises(AttributeError) as caught:
        error.add_note(_PRIVATE)
    assert _PRIVATE not in str(caught.value) + repr(caught.value)
    assert not getattr(error, "__notes__", ())
    _assert_public_error(error, DiagnosticCode.UTF8_INVALID)


@pytest.mark.parametrize("value", [None, _PRIVATE, "UTF8_INVALID", 1, b"UTF8_INVALID"])
def test_constructor_requires_exact_enum_without_echoing_caller_value(value):
    with pytest.raises(TypeError) as caught:
        InputAdmissionRejected(value)
    assert str(caught.value) == "A fixed DiagnosticCode is required"
    assert _PRIVATE not in str(caught.value) + repr(caught.value)


@pytest.mark.parametrize("code_text", _CODES)
def test_exception_text_resembling_a_code_is_always_generic(code_text):
    error = ValueError(f"{code_text}: {_PRIVATE}")
    assert diagnostic_code(error) is DiagnosticCode.INTERNAL_ERROR
    assert diagnostic_failure_record(error) == _failure(DiagnosticCode.INTERNAL_ERROR)
    assert _PRIVATE not in json.dumps(diagnostic_failure_record(error))


def test_classifier_does_not_inspect_fake_code_text_or_subclass_properties():
    class FakeRejection(InputAdmissionRejected):
        @property
        def code(self):
            raise AssertionError("untrusted subclass property inspected")

        def __str__(self):
            raise AssertionError("untrusted text inspected")

    class TextTrap(ValueError):
        @property
        def code(self):
            raise AssertionError("untrusted code property inspected")

        def __str__(self):
            raise AssertionError("untrusted text inspected")

        def __repr__(self):
            raise AssertionError("untrusted representation inspected")

    for error in (FakeRejection(DiagnosticCode.DIGEST_MISMATCH), TextTrap(_PRIVATE)):
        assert diagnostic_code(error) is DiagnosticCode.INTERNAL_ERROR
        assert diagnostic_failure_record(error) == _failure(DiagnosticCode.INTERNAL_ERROR)


@pytest.mark.parametrize("malformation", ["uninitialized", "deleted_code", "forged_code"])
def test_malformed_exact_typed_errors_fall_back_without_source_payload(malformation):
    if malformation == "uninitialized":
        error = InputAdmissionRejected.__new__(InputAdmissionRejected)
    else:
        error = InputAdmissionRejected(DiagnosticCode.SCHEMA_MISMATCH)
        if malformation == "deleted_code":
            object.__delattr__(error, "_code")
        else:
            object.__setattr__(error, "_code", _PRIVATE)
    _assert_public_error(error, DiagnosticCode.INTERNAL_ERROR)


@pytest.mark.parametrize("code", tuple(DiagnosticCode))
def test_sanitizer_discards_internal_cause_context_notes_and_traceback_payload(code):
    def private_validator():
        try:
            raise ValueError(_PRIVATE)
        except ValueError as cause:
            error = InputAdmissionRejected(code)
            object.__setattr__(error, "__notes__", [_PRIVATE])
            raise error from cause

    guarded = sanitize_rejections(private_validator)
    with pytest.raises(InputAdmissionRejected) as caught:
        guarded()
    error = caught.value
    assert error.__cause__ is None
    assert error.__context__ is None
    assert error.__suppress_context__ is True
    assert not getattr(error, "__notes__", ())
    assert error.args == (code.value,)
    public = _assert_public_error(error, code)
    assert _PRIVATE not in public + "".join(traceback.format_exception(error))


def test_sanitizer_uses_generic_code_for_unknown_error_and_preserves_success():
    def unknown_validator():
        error = ValueError(f"DIGEST_MISMATCH: {_PRIVATE}")
        error.add_note(_PRIVATE)
        raise error

    with pytest.raises(InputAdmissionRejected) as caught:
        sanitize_rejections(unknown_validator)()
    error = caught.value
    assert error.__context__ is None and error.__cause__ is None
    assert not getattr(error, "__notes__", ())
    _assert_public_error(error, DiagnosticCode.INTERNAL_ERROR)
    assert _PRIVATE not in "".join(traceback.format_exception(error))
    result = object()

    def accepted(value):
        """Generated successful validator."""
        return value

    guarded = sanitize_rejections(accepted)
    assert guarded(result) is result
    assert guarded.__name__ == accepted.__name__
    assert guarded.__doc__ == accepted.__doc__


@pytest.fixture
def roles():
    return v1.ArchiveRoleBinding((digest("generated-train-archive"),),
                                 (digest("generated-eval-archive"),), digest("generated-role-config"))


def _buffers(roles, rejection=None, newline="\n"):
    machine, noise = machine_rows(), noise_rows(roles)
    if rejection == "machine":
        machine[0]["domain"] = _PRIVATE
    elif rejection == "noise":
        noise[0]["rms"] = _PRIVATE
    elif rejection == "isolation":
        noise[0]["expected_file_sha256"] = noise[0]["observed_file_sha256"] = machine[0]["file_sha256"]
    return (csv_bytes(v1.SPLIT_COLUMNS, machine, newline),
            csv_bytes(v1.DEMAND_AUDIT_COLUMNS, noise, newline))


def _simulated_lazy_batch(suppliers, projectors, isolation):
    """Test support only: no real reader, reservation or admission authority."""
    report = {
        "simulation_only": True, "simulated_batch_reservations": 1,
        "simulated_input_reservations": 0, "simulated_load_calls": 0,
        "simulated_projection_calls": 0, "simulated_projections_completed": 0,
        "simulated_isolation_calls": 0, "simulated_indices_loaded": [],
        "simulated_indices_projected": [], "real_admission": False,
        "packages_admitted": False,
    }
    prepared = []
    try:
        for index, (supplier, projector) in enumerate(zip(suppliers, projectors, strict=True), 1):
            report["simulated_input_reservations"] += 1
            report["simulated_load_calls"] += 1
            raw = supplier()
            report["simulated_indices_loaded"].append(index)
            report["simulated_projection_calls"] += 1
            prepared.append(projector(raw))
            report["simulated_projections_completed"] += 1
            report["simulated_indices_projected"].append(index)
        report["simulated_isolation_calls"] += 1
        isolation(*prepared)
    except Exception as error:
        report.update(status="SIMULATED_REJECTED", failure=diagnostic_failure_record(error))
    else:
        report.update(status="SIMULATED_COMPLETED", failure=None)
    return report


@pytest.mark.parametrize("rejection,loaded,projected", [
    ("machine", 1, 0), ("noise", 2, 1), (None, 2, 2),
])
def test_lazy_generated_batch_has_explicit_simulated_counters_and_no_real_admission(
        roles, rejection, loaded, projected):
    split_raw, noise_raw = _buffers(roles, rejection)
    supplied = []

    def split_supplier():
        supplied.append(1)
        return split_raw

    def noise_supplier():
        if rejection == "machine":
            raise AssertionError("second lazy supplier called after first rejection")
        supplied.append(2)
        return noise_raw

    projectors = (
        lambda raw: v2.project_machine_inputs(raw, expected_canonical_sha256=canonical_sha(split_raw),
                                             provenance_ref=_PROVENANCE),
        lambda raw: v2.project_noise_inputs(raw, expected_canonical_sha256=canonical_sha(noise_raw),
                                           provenance_ref=_PROVENANCE, archive_roles=roles),
    )
    with patch("builtins.open", side_effect=AssertionError("simulation performed file I/O")), \
            patch.object(Path, "open", side_effect=AssertionError("simulation performed file I/O")):
        report = _simulated_lazy_batch((split_supplier, noise_supplier), projectors,
                                      v2.validate_machine_noise_byte_isolation)
    assert supplied == list(range(1, loaded + 1))
    assert report["simulation_only"] is True
    assert report["simulated_batch_reservations"] == 1
    assert report["simulated_input_reservations"] == loaded
    assert report["simulated_load_calls"] == loaded
    assert report["simulated_projection_calls"] == loaded
    assert report["simulated_projections_completed"] == projected
    assert report["simulated_indices_loaded"] == supplied
    assert report["simulated_indices_projected"] == list(range(1, projected + 1))
    assert report["simulated_isolation_calls"] == int(rejection is None)
    assert report["real_admission"] is False
    assert report["packages_admitted"] is False
    if rejection is None:
        assert report["status"] == "SIMULATED_COMPLETED"
        assert report["failure"] is None
    else:
        assert report["status"] == "SIMULATED_REJECTED"
        assert report["failure"] == _failure(DiagnosticCode.SEMANTICS_INVALID)
    assert _PRIVATE not in json.dumps(report, sort_keys=True)


def _generated_binding(tmp_path, roles, rejection=None, newline="\n"):
    split_raw, noise_raw = _buffers(roles, rejection, newline)
    split_path, noise_path = tmp_path / "generated_split.csv", tmp_path / "generated_noise.csv"
    split_path.write_bytes(split_raw)
    noise_path.write_bytes(noise_raw)
    binding = reader.MatchedReferenceInputReadBinding(
        "generated-diagnostics-v2", split_path, canonical_sha(split_raw),
        noise_path, canonical_sha(noise_raw), _PROVENANCE,
        tmp_path / "generated-exclusive-output", roles,
    )
    return binding, split_raw, noise_raw


def _install_generated_v2_adapters(monkeypatch):
    """Substitute only in memory; retain only trusted enum failures for tests."""
    calls, codes = [], []

    def adapter(kind, function):
        def invoke(*args, **kwargs):
            calls.append(kind)
            try:
                return function(*args, **kwargs)
            except InputAdmissionRejected as error:
                codes.append(diagnostic_code(error))
                raise
        return invoke

    monkeypatch.setattr(reader, "project_machine_inputs", adapter("machine", v2.project_machine_inputs))
    monkeypatch.setattr(reader, "project_noise_inputs", adapter("noise", v2.project_noise_inputs))
    monkeypatch.setattr(reader, "validate_archive_role_binding",
                        adapter("archive_binding", v2.validate_archive_role_binding))
    monkeypatch.setattr(reader, "validate_machine_noise_byte_isolation",
                        adapter("isolation", v2.validate_machine_noise_byte_isolation))
    return calls, codes


@contextmanager
def _observe_durable_generated_opens(binding):
    original_open, original_write, original_fsync = open, reader._write_exclusive, reader.os.fsync
    opened, durable_writes, fsync_calls = [], [], []

    def observed_fsync(descriptor):
        original_fsync(descriptor)
        fsync_calls.append(descriptor)

    def observed_write(path, payload):
        before = len(fsync_calls)
        original_write(path, payload)
        assert len(fsync_calls) == before + 1
        durable_writes.append(Path(path))

    def observed_open(path, mode="r", *args, **kwargs):
        path = Path(path)
        if mode == "rb":
            assert path in (binding.split_input_path, binding.noise_input_path)
            index = 1 if path == binding.split_input_path else 2
            assert binding.debit_path in durable_writes
            assert binding.input_attempt_path(index) in durable_writes
            if index == 2:
                assert binding.input_completion_path(1) in durable_writes
            opened.append(path)
        else:
            assert mode == "xb" and path.parent == binding.output_directory
        return original_open(path, mode, *args, **kwargs)

    with patch("builtins.open", observed_open), patch.object(reader, "_write_exclusive", observed_write), \
            patch.object(reader.os, "fsync", observed_fsync):
        yield opened, durable_writes


def _assert_kernel_attempt_spent(binding):
    with patch("builtins.open", side_effect=AssertionError("spent generated attempt reopened content")), \
            pytest.raises(reader.MatchedReferenceInputAttemptUnavailable):
        reader.read_bound_matched_reference_inputs_once(binding)


@pytest.mark.parametrize("rejection,attempts,projected,stage,code", [
    ("machine", 1, [], "input_01_hash_validation_and_projection", DiagnosticCode.SEMANTICS_INVALID),
    ("noise", 2, [1], "input_02_hash_validation_and_projection", DiagnosticCode.SEMANTICS_INVALID),
    ("isolation", 2, [1, 2], "declared_cross_dataset_byte_isolation_validation",
     DiagnosticCode.CROSS_DATASET_CONFLICT),
])
def test_generated_kernel_rejections_keep_durable_debit_open_counters_and_stop_policy(
        tmp_path, roles, monkeypatch, rejection, attempts, projected, stage, code):
    binding, _, _ = _generated_binding(tmp_path, roles, rejection)
    calls, codes = _install_generated_v2_adapters(monkeypatch)
    with _observe_durable_generated_opens(binding) as (opened, durable_writes), \
            pytest.raises(reader.MatchedReferenceInputReadFailed) as caught:
        reader.read_bound_matched_reference_inputs_once(binding)
    assert opened == [binding.split_input_path, binding.noise_input_path][:attempts]
    assert codes == [code] and all(type(item) is DiagnosticCode for item in codes)
    assert calls == ["archive_binding", "machine"] + (["noise"] if attempts == 2 else []) \
        + (["isolation"] if rejection == "isolation" else [])
    outcome = json.loads(caught.value.outcome_json)
    assert outcome["status"] == "FAILED_ATTEMPT_SPENT"
    assert outcome["batch_attempts_spent"] == 1
    assert outcome["maximum_input_open_attempts"] == 2
    assert outcome["input_open_attempts_debited"] == attempts
    assert outcome["input_content_open_attempts"] == attempts
    assert outcome["input_indices_attempted"] == list(range(1, attempts + 1))
    assert outcome["input_indices_content_open_attempted"] == list(range(1, attempts + 1))
    assert outcome["input_indices_read_completed"] == list(range(1, attempts + 1))
    assert outcome["input_indices_projected"] == projected
    assert outcome["failure_stage"] == stage
    assert outcome["packages_admitted"] is False
    assert outcome["refund"] is False and outcome["retry_permitted"] is False
    assert outcome["authority_authenticated_by_kernel"] is False
    assert "diagnostic_code" not in outcome  # The frozen kernel remains stage-only.
    assert outcome["artifacts_written_before_failure"] == []
    assert binding.debit_path in durable_writes
    assert binding.outcome_path in durable_writes
    debit = json.loads(binding.debit_path.read_text(encoding="utf-8"))
    assert debit["status"] == "DEBITED_BEFORE_ANY_CONTENT_OPEN"
    assert debit["batch_attempts_spent"] == 1
    assert debit["refund"] is False and debit["retry_permitted"] is False
    assert binding.outcome_path.read_text(encoding="utf-8") == caught.value.outcome_json
    assert not binding.machine_package_path.exists() and not binding.noise_package_path.exists()
    assert not binding.audit_path.exists() and not binding.outcome_prepared_path.exists()
    if attempts == 1:
        assert not binding.input_attempt_path(2).exists()
        assert not binding.input_completion_path(2).exists()
    public = str(caught.value) + repr(caught.value) + caught.value.outcome_json
    public += "".join(traceback.format_exception(caught.value))
    assert _PRIVATE not in public
    _assert_kernel_attempt_spent(binding)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_generated_kernel_success_preserves_v1_package_receipt_bytes_and_actual_accounting(
        tmp_path, roles, monkeypatch, newline):
    binding, split_raw, noise_raw = _generated_binding(tmp_path, roles, newline=newline)
    expected_machine = v1.project_machine_inputs(split_raw,
                                                 expected_canonical_sha256=canonical_sha(split_raw),
                                                 provenance_ref=_PROVENANCE)
    expected_noise = v1.project_noise_inputs(noise_raw, expected_canonical_sha256=canonical_sha(noise_raw),
                                             provenance_ref=_PROVENANCE, archive_roles=roles)
    calls, codes = _install_generated_v2_adapters(monkeypatch)
    with _observe_durable_generated_opens(binding) as (opened, durable_writes):
        result = reader.read_bound_matched_reference_inputs_once(binding)
    assert type(result) is reader.MatchedReferenceInputReadResult
    assert opened == [binding.split_input_path, binding.noise_input_path]
    assert calls == ["archive_binding", "machine", "noise", "isolation"]
    assert codes == []
    assert result.machine_package_bytes == expected_machine.package_bytes
    assert result.noise_package_bytes == expected_noise.package_bytes
    with patch("builtins.open", side_effect=AssertionError("delivery performed a reread")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("delivery performed a reread")):
        delivered = result.to_dict()
    audit, outcome = delivered["audit"], delivered["outcome"]
    assert audit["machine_projection"] == json.loads(expected_machine.receipt_json)
    assert audit["noise_projection"] == json.loads(expected_noise.receipt_json)
    assert audit["output_rereads"] == 0 and audit["authority_authenticated_by_kernel"] is False
    assert outcome["status"] == "COMPLETED" and outcome["packages_admitted"] is True
    assert outcome["batch_attempts_spent"] == 1
    assert outcome["input_open_attempts_debited"] == outcome["input_content_open_attempts"] == 2
    for field in ("input_indices_attempted", "input_indices_content_open_attempted",
                  "input_indices_read_completed", "input_indices_projected"):
        assert outcome[field] == [1, 2]
    assert outcome["refund"] is False and outcome["retry_permitted"] is False
    assert outcome["authority_authenticated_by_kernel"] is False
    assert binding.outcome_prepared_path in durable_writes
    assert binding.outcome_path.samefile(binding.outcome_prepared_path)
    assert binding.machine_package_path.read_bytes() == expected_machine.package_bytes
    assert binding.noise_package_path.read_bytes() == expected_noise.package_bytes
    assert binding.outcome_path.read_text(encoding="utf-8") == result.outcome_json
    _assert_kernel_attempt_spent(binding)
