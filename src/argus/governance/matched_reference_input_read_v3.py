"""Versioned two-input kernel with typed failures; no real access activation.

This v3 fork preserves the frozen v2 reservation, debit, stop and publication
algorithm. Only fresh generated fixtures may exercise it under the present
source-only contract. Binding construction authenticates no authority; any
future real caller needs a separately adopted scope and execution wrapper.
"""

from dataclasses import dataclass
import hashlib
import json
import os

from argus.governance.matched_reference_input_read import (
    MatchedReferenceInputReadBinding, MatchedReferenceInputReadResult,
    MatchedReferenceInputAttemptUnavailable, MatchedReferenceInputReadFailed,
    _canonical, _unredirected, _regular_source_if_present, _validate_binding,
)
from argus.governance.matched_reference_input_projection import (
    MAX_MACHINE_INPUT_BYTES, MAX_NOISE_INPUT_BYTES, MatchedReferenceInputProjection,
)
from argus.governance.matched_reference_input_projection_v2 import (
    project_noise_inputs,
)
from argus.governance.matched_reference_input_diagnostics_v2 import (
    DiagnosticCode, InputAdmissionRejected, diagnostic_code, diagnostic_failure_record,
)
from argus.governance.selection_metadata_read import _write_exclusive

from argus.governance.matched_reference_machine_paths_v3 import (
    MachinePathBinding, validate_machine_path_binding,
    project_machine_inputs, validate_machine_noise_byte_isolation,
)

CONTRACT_ID = "b5-input-admission-reader-v3"


@dataclass(frozen=True)
class MatchedReferenceInputReadBindingV3:
    metadata: MatchedReferenceInputReadBinding
    machine_paths: MachinePathBinding


def read_real_matched_reference_inputs_once(*args, **kwargs):
    """Refuse real execution before inspecting bindings or performing any I/O."""
    raise PermissionError("B5 reader v3 has no real metadata execution authority")


def read_bound_matched_reference_inputs_once(
    binding: MatchedReferenceInputReadBindingV3,
) -> MatchedReferenceInputReadResult:
    """Exercise the versioned kernel under an externally established scope.

    The current contract permits generated fixtures only. No real admission
    boundary or CLI calls this function. Public failures retain initial outcome
    bytes only, never the original exception, cause, context or source buffer.
    Pre-reservation failures have no durable batch outcome; they cannot claim a
    refund or renew an invoked human allowance.
    """
    try:
        return _read_once(binding)
    except MatchedReferenceInputReadFailed as error:
        outcome_json = error.outcome_json
        failure_kind = "batch"
    except MatchedReferenceInputAttemptUnavailable:
        failure_kind = "unavailable"
    except Exception as error:
        code = diagnostic_code(error)
        failure_kind = "preflight"
    # Raising after the handler prevents exception-context disclosure.
    if failure_kind == "batch":
        raise MatchedReferenceInputReadFailed(outcome_json) from None
    if failure_kind == "unavailable":
        raise MatchedReferenceInputAttemptUnavailable(
            "Administrative metadata destination already reserved; no retry or replacement permitted"
        ) from None
    raise InputAdmissionRejected(code) from None


def _read_once(
    binding: MatchedReferenceInputReadBindingV3,
) -> MatchedReferenceInputReadResult:
    """Reserve/debit one batch before at most two sequential bounded opens.

    The directory reservation and durable debit are created before input I/O.
    Each per-file reservation is durable before its open attempt; successful
    reads/projections have separate completion journals. A failed first input
    prevents the second open. The journals distinguish planned capacity,
    reserved attempts, successful buffer reads and validated projections.
    No existing report, journal, ledger or source buffer is reopened.
    """
    if type(binding) is not MatchedReferenceInputReadBindingV3:
        raise InputAdmissionRejected(DiagnosticCode.PROVENANCE_INVALID) from None
    machine_paths = binding.machine_paths
    validate_machine_path_binding(machine_paths)
    binding = binding.metadata
    _validate_binding(binding)
    # Exclusive mkdir closes the race and preserves refusal even when creating
    # the debit file fails before any bytes can be written. Never reuse an empty
    # directory or infer a refund from missing/partial files within it.
    try:
        binding.output_directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise MatchedReferenceInputAttemptUnavailable(
            "Administrative metadata destination already reserved; no retry or replacement permitted"
        ) from None
    except OSError:
        # If no reservation can be persisted, no content open may begin. The
        # authorized execution wrapper must account for the invoked batch;
        # this kernel cannot manufacture a durable receipt on unwritable media.
        raise ValueError("Administrative output reservation could not be established; no content open attempted") from None

    stage = "batch_debit_write"
    attempted: list[int] = []
    content_open_attempted: list[int] = []
    read_completed: list[int] = []
    projected: list[int] = []
    artifacts_written: list[str] = []
    try:
        _unredirected(binding.output_directory)
        debit = {"schema_version": 1, "record_kind": "matched_reference_metadata_batch_debit",
                 "grant_id": binding.grant_id, "batch_attempts_spent": 1,
                 "maximum_input_open_attempts": 2, "refund": False, "retry_permitted": False,
                 "input_paths": [str(binding.split_input_path), str(binding.noise_input_path)],
                 "expected_canonical_sha256s": [binding.split_expected_canonical_sha256,
                                                binding.noise_expected_canonical_sha256],
                 "provenance_ref": binding.provenance_ref,
                 "status": "DEBITED_BEFORE_ANY_CONTENT_OPEN",
                 "authority_authenticated_by_kernel": False}
        _write_exclusive(binding.debit_path, _canonical(debit).encode())

        prepared: list[MatchedReferenceInputProjection] = []
        specs = ((binding.split_input_path, MAX_MACHINE_INPUT_BYTES,
                  binding.split_expected_canonical_sha256, "machine"),
                 (binding.noise_input_path, MAX_NOISE_INPUT_BYTES,
                  binding.noise_expected_canonical_sha256, "noise"))
        for index, (path, capacity, expected, kind) in enumerate(specs, 1):
            stage = f"input_{index:02d}_attempt_journal_write"
            reservation = {"schema_version": 1, "grant_id": binding.grant_id,
                           "record_kind": "administrative_input_open_attempt_reservation",
                           "input_index": index, "input_kind": kind, "input_path": str(path),
                           "open_attempts_debited": 1, "successful_read_claimed": False,
                           "software_byte_capacity": capacity,
                           "expected_canonical_sha256": expected,
                           "status": "RESERVED_BEFORE_CONTENT_OPEN", "refund": False}
            _write_exclusive(binding.input_attempt_path(index), _canonical(reservation).encode())
            attempted.append(index)
            stage = f"input_{index:02d}_content_open_and_read"
            _unredirected(path)
            _regular_source_if_present(path)
            content_open_attempted.append(index)
            with open(path, "rb") as stream:
                raw = stream.read(capacity + 1)
            read_completed.append(index)
            if len(raw) > capacity:
                raise InputAdmissionRejected(DiagnosticCode.BUFFER_INVALID) from None
            stage = f"input_{index:02d}_hash_validation_and_projection"
            if index == 1:
                projection = project_machine_inputs(raw, expected_canonical_sha256=expected,
                                                    provenance_ref=binding.provenance_ref,
                                                    machine_paths=machine_paths)
            else:
                projection = project_noise_inputs(raw, expected_canonical_sha256=expected,
                                                  provenance_ref=binding.provenance_ref,
                                                  archive_roles=binding.archive_roles)
            if type(projection) is not MatchedReferenceInputProjection:
                raise ValueError("Administrative projection returned an invalid result")
            prepared.append(projection)
            projected.append(index)
            stage = f"input_{index:02d}_completion_journal_write"
            completion = {"schema_version": 1, "grant_id": binding.grant_id,
                          "record_kind": "administrative_input_read_projection_completion",
                          "input_index": index, "input_kind": kind,
                          "status": "CONTENT_READ_AND_PROJECTED", "content_open_attempts": 1,
                          "source_buffer_sha256": json.loads(projection.receipt_json)["source_raw_sha256"],
                          "projected_package_sha256": projection.package_sha256,
                          "package_admitted_by_this_journal": False}
            _write_exclusive(binding.input_completion_path(index), _canonical(completion).encode())

        stage = "declared_cross_dataset_byte_isolation_validation"
        machine, noise = prepared
        validate_machine_noise_byte_isolation(machine, noise)
        stage = "machine_package_write"
        _write_exclusive(binding.machine_package_path, machine.package_bytes)
        artifacts_written.append("machine_inputs.json")
        stage = "noise_package_write"
        _write_exclusive(binding.noise_package_path, noise.package_bytes)
        artifacts_written.append("noise_inputs.json")
        audit = {"schema_version": 1, "record_kind": "matched_reference_input_admission_audit",
                 "grant_id": binding.grant_id, "status": "PROJECTED_PACKAGES_WRITTEN",
                 "machine_projection": json.loads(machine.receipt_json),
                 "noise_projection": json.loads(noise.receipt_json),
                 "machine_package_path": str(binding.machine_package_path),
                 "noise_package_path": str(binding.noise_package_path),
                 "machine_package_sha256": machine.package_sha256,
                 "noise_package_sha256": noise.package_sha256,
                 "acceptance_rule": "COMPLETED_outcome_required_with_matching_package_and_audit_hashes",
                 "independence_or_semantic_cross_dataset_overlap_verified": False,
                 "authority_authenticated_by_kernel": False,
                 "output_rereads": 0, "audio_features_model_scores_or_benchmark_metrics_accessed": False}
        audit_json = _canonical(audit)
        stage = "audit_write"
        _write_exclusive(binding.audit_path, audit_json.encode())
        artifacts_written.append("audit")
        outcome = {"schema_version": 3, "contract_id": CONTRACT_ID,
                   "record_kind": "matched_reference_metadata_batch_outcome",
                   "grant_id": binding.grant_id, "status": "COMPLETED", "batch_attempts_spent": 1,
                   "maximum_input_open_attempts": 2, "input_open_attempts_debited": len(attempted),
                   "input_indices_attempted": attempted,
                   "input_content_open_attempts": len(content_open_attempted),
                   "input_indices_content_open_attempted": content_open_attempted,
                   "input_indices_read_completed": read_completed,
                   "input_indices_projected": projected, "refund": False, "retry_permitted": False,
                   "machine_package_sha256": machine.package_sha256,
                   "noise_package_sha256": noise.package_sha256,
                   "audit_sha256": hashlib.sha256(audit_json.encode()).hexdigest(),
                   "packages_admitted": True, "authority_authenticated_by_kernel": False}
        outcome_json = _canonical(outcome)
        result = MatchedReferenceInputReadResult(machine.package_bytes, noise.package_bytes,
                                                audit_json, outcome_json)
        stage = "completed_outcome_write"
        # Do not write COMPLETED directly to the final acceptance path: a
        # failed fsync could leave valid COMPLETED bytes from a failed call.
        # Prepare/fsync first, then publish by atomic no-replace hard link.
        # Keep the prepared file as immutable evidence rather than deleting it.
        _write_exclusive(binding.outcome_prepared_path, outcome_json.encode())
        stage = "completed_outcome_publish"
        _unredirected(binding.output_directory)
        os.link(binding.outcome_prepared_path, binding.outcome_path)
        # Only the already-constructed result return follows publication.
        return result
    except Exception as error:
        # Do not interpolate a codec/read error: it could contain protected
        # metadata. Fixed stage names plus counters disclose exposure safely.
        failure = {"schema_version": 3, "contract_id": CONTRACT_ID,
                   "record_kind": "matched_reference_metadata_batch_outcome",
                   "grant_id": binding.grant_id, "status": "FAILED_ATTEMPT_SPENT",
                   "batch_attempts_spent": 1, "maximum_input_open_attempts": 2,
                   "input_open_attempts_debited": len(attempted), "input_indices_attempted": attempted,
                   "input_content_open_attempts": len(content_open_attempted),
                   "input_indices_content_open_attempted": content_open_attempted,
                   "input_indices_read_completed": read_completed, "input_indices_projected": projected,
                   "failure_stage": stage, "diagnostic": diagnostic_failure_record(error),
                   "artifacts_written_before_failure": artifacts_written,
                   "refund": False, "retry_permitted": False, "packages_admitted": False,
                   "authority_authenticated_by_kernel": False}
        failure_json = _canonical(failure)
        try:
            _write_exclusive(binding.outcome_path, failure_json.encode())
        except Exception:
            # No replacing a partial outcome. The directory reservation and
            # any flushed journals remain; absence never permits a retry.
            pass
    # Raise outside the handler: retain neither private cause nor context.
    raise MatchedReferenceInputReadFailed(failure_json) from None
