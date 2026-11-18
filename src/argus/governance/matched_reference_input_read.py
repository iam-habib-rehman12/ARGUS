"""One-attempt, two-file administrative metadata kernel, not access authority.

The source admission boundary must authorize and fix every binding before
calling this kernel. Constructing a binding does not grant a query. The new
output directory is an exclusive reservation that also prevents retry after
a failed debit write. Only a final COMPLETED outcome accepts the two packages;
partial artifacts remain evidence and must never be consumed as admitted data.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from argus.governance.matched_reference_input_projection import (
    ArchiveRoleBinding, MAX_MACHINE_INPUT_BYTES, MAX_NOISE_INPUT_BYTES,
    MatchedReferenceInputProjection, project_machine_inputs, project_noise_inputs,
    validate_archive_role_binding, validate_machine_noise_byte_isolation,
)
from argus.governance.selection_metadata_read import _write_exclusive

_GRANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class MatchedReferenceInputReadBinding:
    """Complete exact source/output binding; no approval is implied."""

    grant_id: str
    split_input_path: Path
    split_expected_canonical_sha256: str
    noise_input_path: Path
    noise_expected_canonical_sha256: str
    provenance_ref: str
    output_directory: Path
    archive_roles: ArchiveRoleBinding

    @property
    def debit_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.debit.json"

    @property
    def machine_package_path(self) -> Path:
        return self.output_directory / "machine_inputs.json"

    @property
    def noise_package_path(self) -> Path:
        return self.output_directory / "noise_inputs.json"

    @property
    def audit_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.audit.json"

    @property
    def outcome_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.outcome.json"

    @property
    def outcome_prepared_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.outcome.prepared.json"

    def input_attempt_path(self, index: int) -> Path:
        if index not in (1, 2):
            raise ValueError("Only the two bound metadata inputs have journals")
        return self.output_directory / f"{self.grant_id}.input_{index:02d}.attempt.json"

    def input_completion_path(self, index: int) -> Path:
        if index not in (1, 2):
            raise ValueError("Only the two bound metadata inputs have journals")
        return self.output_directory / f"{self.grant_id}.input_{index:02d}.complete.json"


@dataclass(frozen=True)
class MatchedReferenceInputReadResult:
    """Initial delivered result, retained in memory without output rereads."""

    machine_package_bytes: bytes
    noise_package_bytes: bytes
    audit_json: str
    outcome_json: str

    def to_dict(self) -> dict[str, object]:
        return {"audit": json.loads(self.audit_json), "outcome": json.loads(self.outcome_json)}


class MatchedReferenceInputAttemptUnavailable(ValueError):
    """The immutable destination is already reserved; no input open follows."""


class MatchedReferenceInputReadFailed(ValueError):
    """Sanitized failure with retained outcome for initial delivery only."""

    def __init__(self, outcome_json: str):
        self.outcome_json = outcome_json
        super().__init__("Administrative metadata batch failed; attempt spent, no retry permitted")


def _unredirected(path: Path) -> None:
    # Filesystem identity inspection only; never hash or open existing content.
    try:
        redirected = path.resolve() != path or any(
            candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction())
            for candidate in (path, *path.parents)
        )
    except (OSError, RuntimeError):
        raise ValueError("Administrative metadata path identity cannot be established") from None
    if redirected:
        raise ValueError("Administrative metadata paths cannot be redirected through links")


def _validate_binding(binding) -> None:
    if (type(binding) is not MatchedReferenceInputReadBinding
            or type(binding.grant_id) is not str or not _GRANT.fullmatch(binding.grant_id)
            or type(binding.provenance_ref) is not str or not binding.provenance_ref.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in binding.provenance_ref)
            or any(type(digest) is not str or not _SHA256.fullmatch(digest) for digest in (
                binding.split_expected_canonical_sha256, binding.noise_expected_canonical_sha256))):
        raise ValueError("Administrative input read requires complete exact bindings")
    paths = (binding.split_input_path, binding.noise_input_path, binding.output_directory)
    for path in paths:
        if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts:
            raise ValueError("Administrative input and output paths must be absolute and exact")
        _unredirected(path)
    for path in paths[:2]:
        _regular_source_if_present(path)
    if (binding.split_input_path == binding.noise_input_path
            or any(path.is_relative_to(binding.output_directory) for path in paths[:2])):
        raise ValueError("Administrative metadata sources cannot alias each other or the output directory")
    try:
        if binding.split_input_path.samefile(binding.noise_input_path):
            raise ValueError("Administrative metadata sources cannot be hard-link aliases")
    except FileNotFoundError:
        # A missing declared input still spends its later open attempt.
        pass
    except OSError:
        raise ValueError("Administrative metadata source identity cannot be established") from None
    validate_archive_role_binding(binding.archive_roles)


def _regular_source_if_present(path: Path) -> None:
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return  # Preserve failure debit for the later missing-file open.
    except OSError:
        raise ValueError("Administrative metadata source file kind cannot be established") from None
    if not stat.S_ISREG(mode):
        raise ValueError("Administrative metadata inputs must be regular files")


def read_bound_matched_reference_inputs_once(
    binding: MatchedReferenceInputReadBinding,
) -> MatchedReferenceInputReadResult:
    """Reserve/debit one batch before at most two sequential bounded opens.

    The directory reservation and durable debit are created before input I/O.
    Each per-file reservation is durable before its open attempt; successful
    reads/projections have separate completion journals. A failed first input
    prevents the second open. The journals distinguish planned capacity,
    reserved attempts, successful buffer reads and validated projections.
    No existing report, journal, ledger or source buffer is reopened.
    """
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
                raise ValueError("Administrative metadata exceeds the software byte capacity")
            stage = f"input_{index:02d}_hash_validation_and_projection"
            if index == 1:
                projection = project_machine_inputs(raw, expected_canonical_sha256=expected,
                                                    provenance_ref=binding.provenance_ref)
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
        outcome = {"schema_version": 1, "record_kind": "matched_reference_metadata_batch_outcome",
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
    except Exception:
        # Do not interpolate a codec/read error: it could contain protected
        # metadata. Fixed stage names plus counters disclose exposure safely.
        failure = {"schema_version": 1, "record_kind": "matched_reference_metadata_batch_outcome",
                   "grant_id": binding.grant_id, "status": "FAILED_ATTEMPT_SPENT",
                   "batch_attempts_spent": 1, "maximum_input_open_attempts": 2,
                   "input_open_attempts_debited": len(attempted), "input_indices_attempted": attempted,
                   "input_content_open_attempts": len(content_open_attempted),
                   "input_indices_content_open_attempted": content_open_attempted,
                   "input_indices_read_completed": read_completed, "input_indices_projected": projected,
                   "failure_stage": stage, "artifacts_written_before_failure": artifacts_written,
                   "refund": False, "retry_permitted": False, "packages_admitted": False,
                   "authority_authenticated_by_kernel": False}
        failure_json = _canonical(failure)
        try:
            _write_exclusive(binding.outcome_path, failure_json.encode())
        except Exception:
            # No replacing a partial outcome. The directory reservation and
            # any flushed journals remain; absence never permits a retry.
            pass
        raise MatchedReferenceInputReadFailed(failure_json) from None
