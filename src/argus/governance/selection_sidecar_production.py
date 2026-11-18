"""One-file administrative export under the separately recorded human grant."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from argus.governance.selection_metadata_read import _write_exclusive
from argus.governance.selection_sidecar_export import (
    MAX_SPLIT_BYTES, SelectionSidecarExport, prepare_selection_sidecar_export,
)
from argus.models.matched_reference_preflight import inspect_b5_software_preflight

PROPOSAL_PATH = "configs/evaluation/b5_selection_sidecar_export_v1.json"
SPLIT_PATH = "data/splits/mimii_due_pump_primary_v1.csv"
OUTPUT_DIRECTORY = "outputs/b5_selection_sidecar_producer_v1"
EXPECTED_CANONICAL_SHA256 = "80325ac404ba4989bb526a8e48ccd172e175f2a867cbca44566a95aa2db2bb8e"
APPROVAL_PATH = "docs/audits/b5_sidecar_export_2026_11_18_v1/approval.json"
APPROVAL_SHA256 = "96b97df79fb2fcb5db12d1352c50173f28913070962d9f09dd3516a7d6c83a2a"
EXECUTION_RECEIPT_PATH = "docs/audits/b5_sidecar_export_2026_11_18_v1/execution.json"
GRANT_ID = "b5-administrative-selection-sidecar-export-01"
APPROVAL_SOURCE_PATHS = {"AGENTS.md", PROPOSAL_PATH, "docs/b5_selection_sidecar_export.md"}
PROJECT_ROOT = Path(__file__).resolve().parents[3]
APPROVAL_QUESTION = (
    "May I read the existing split table once to create the smaller selection-only metadata file? "
    "The table includes metadata for protected roles—normal validation, target adaptation and final tests—"
    "so this explicitly permits a one-file administrative exception to your current read/filter rules. "
    "I would export only selection records, open no audio, noise or scores, and keep your previous "
    "sidecar-read attempt unused. The [tested exporter plan](D:/FYP/Argus/docs/b5_selection_sidecar_export.md) "
    "defines the exact file and limits."
)
SOURCE_PATHS = {"AGENTS.md", "docs/day6_review.md", "configs/splits/mimii_due_pump_primary_v1.toml",
                "docs/audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json"}


def _unique_keys(pairs):
    payload = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError("Duplicate administrative proposal key")
        payload[key] = value
    return payload


def _reject_constant(_value):
    raise ValueError("Non-finite administrative proposal value")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite administrative proposal value")
    return result


@dataclass(frozen=True)
class AdministrativeExportBinding:
    """Exact low-level binding; constructing it does not authorize data reads."""

    input_path: Path
    expected_canonical_sha256: str
    provenance_ref: str
    output_directory: Path
    grant_id: str


class AdministrativeAttemptUnavailable(ValueError):
    """An existing debit/output rejects this caller before input access."""


def export_bound_split_once(binding: AdministrativeExportBinding):
    """Read one bound shared CSV, with a debit before I/O and no retry.

    This kernel needs an independently approved administrative metadata
    exception and fixed binding. It is tested on generated files only. It
    necessarily reads shared metadata bytes, including protected-role entries
    when present; subsequent projection does not erase that exposure.
    """
    if (type(binding) is not AdministrativeExportBinding or not isinstance(binding.input_path, Path)
            or not binding.input_path.is_absolute() or ".." in binding.input_path.parts
            or not isinstance(binding.output_directory, Path) or not binding.output_directory.is_absolute()
            or ".." in binding.output_directory.parts or type(binding.provenance_ref) is not str
            or not binding.provenance_ref.strip() or type(binding.grant_id) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", binding.grant_id)
            or type(binding.expected_canonical_sha256) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", binding.expected_canonical_sha256)):
        raise ValueError("Administrative export needs complete exact input/provenance/output/grant bindings")
    debit_path = binding.output_directory / (binding.grant_id + ".debit.json")
    sidecar_path = binding.output_directory / "selection_metadata.json"
    receipt_path = binding.output_directory / "producer_receipt.json"
    outcome_path = binding.output_directory / (binding.grant_id + ".outcome.json")
    if binding.input_path.resolve() in {path.resolve() for path in (debit_path, sidecar_path, receipt_path, outcome_path)}:
        raise ValueError("Administrative source cannot alias an output")
    binding.output_directory.mkdir(parents=True, exist_ok=True)
    if any(path.exists() or path.is_symlink() for path in (debit_path, sidecar_path, receipt_path, outcome_path)):
        raise AdministrativeAttemptUnavailable("Administrative attempt/output already exists; no retry or replacement permitted")
    debit = {"grant_id": binding.grant_id, "query_unit": "one_administrative_shared_split_content_open_attempt",
             "attempts_spent": 1, "refund": False, "input_path": str(binding.input_path),
             "expected_canonical_sha256": binding.expected_canonical_sha256,
             "authority_authenticated_by_kernel": False}
    try:
        _write_exclusive(debit_path, json.dumps(debit, sort_keys=True).encode("utf-8"))
    except FileExistsError as error:
        raise AdministrativeAttemptUnavailable("Administrative attempt already spent; no retry permitted") from error
    stage = "shared_metadata_open_and_read"
    try:
        with open(binding.input_path, "rb") as stream:
            raw = stream.read(MAX_SPLIT_BYTES + 1)
        stage = "hash_validation_and_selection_projection"
        prepared = prepare_selection_sidecar_export(raw, binding.expected_canonical_sha256, binding.provenance_ref)
        stage = "sidecar_and_receipt_write"
        _write_exclusive(sidecar_path, prepared.sidecar_bytes)
        _write_exclusive(receipt_path, prepared.producer_receipt_json.encode("utf-8"))
        outcome = {"grant_id": binding.grant_id, "status": "EXPORTED_SELECTION_ONLY_SIDECAR",
                   "administrative_attempts_spent": 1, "shared_table_content_opens": 1,
                   "shared_metadata_bytes_read": True, "sidecar_path": str(sidecar_path),
                   "sidecar_sha256": hashlib.sha256(prepared.sidecar_bytes).hexdigest(),
                   "approved_sidecar_read_attempt_spent": False, "refund": False,
                   "authority_authenticated_by_kernel": False}
        _write_exclusive(outcome_path, json.dumps(outcome, sort_keys=True).encode("utf-8"))
        return prepared
    except Exception as error:
        failure = {"grant_id": binding.grant_id, "status": "FAILED_ADMINISTRATIVE_ATTEMPT_SPENT",
                   "administrative_attempts_spent": 1, "failure_stage": stage,
                   "failure_type": type(error).__name__, "refund": False,
                   "approved_sidecar_read_attempt_spent": False}
        try:
            _write_exclusive(outcome_path, json.dumps(failure, sort_keys=True).encode("utf-8"))
        except Exception:
            pass
        raise


def inspect_administrative_export_proposal(root: Path):
    """Read fixed proposal/source documents; never inspect shared-table content."""
    raw = (root / PROPOSAL_PATH).read_bytes()
    proposal = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant, parse_float=_finite_float)
    expected = {
        "schema_version": 1, "proposal_id": "b5-selection-sidecar-administrative-export-v1",
        "prepared_date": "2026-11-18", "status": "PROPOSED_EXCEPTION_NOT_AUTHORISED",
        "administrative_metadata_access_authorised": False, "administrative_attempt_allowance": 0,
        "proposed_administrative_attempts": 1, "input_path": SPLIT_PATH,
        "input_existence_checked_without_content_access": True,
        "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256,
        "digest_status": "historical_source_declaration_not_currently_verified",
        "output_directory": OUTPUT_DIRECTORY,
        "shared_input_scope": "whole_shared_split_metadata_including_protected_role_entries_before_selection_filtering",
        "exception_requested": "One-file one-attempt administrative metadata exception to the current protected-role read and mixed-role filtering restriction",
        "projection": "only_existing_model_selection_source_source_rows_no_role_reassignment",
        "no_audio_noise_scores_fitting_or_inference": True,
        "no_protected_rows_values_or_role_summaries_in_outputs": True,
        "unknown_recording_session_machine_unit_identity": "preserve_as_null_do_not_infer",
        "query_policy": {"debit_before_content_open": True, "failures_spend_attempt": True,
                         "retries": 0, "other_input_reads": 0, "same_buffer_hash_and_projection": True,
                         "existing_approved_sidecar_read_attempt": "retained_unused"},
        "no_global_gate_pass_or_institutional_approval": True,
    }
    if (type(proposal) is not dict or set(proposal) != set(expected) | {"source_bindings"}
            or json.dumps({key: value for key, value in proposal.items() if key != "source_bindings"}, sort_keys=True)
            != json.dumps(expected, sort_keys=True)):
        raise ValueError("Administrative proposal cannot become authority by editing flags/bindings")
    if type(proposal["source_bindings"]) is not dict or set(proposal["source_bindings"]) != SOURCE_PATHS:
        raise ValueError("Administrative proposal needs its complete exact source bindings")
    for relative, expected in proposal["source_bindings"].items():
        if type(expected) is not str or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Administrative proposal needs byte SHA-256 source bindings")
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Administrative proposal source SHA-256 mismatch: " + relative)
    return {"status": "ADMINISTRATIVE_EXCEPTION_DECISION_REQUIRED",
            "administrative_metadata_access_authorised": False, "administrative_attempts_approved": 0,
            "administrative_attempts_spent": 0, "proposed_attempts": 1,
            "input_path": SPLIT_PATH, "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256,
            "output_directory": OUTPUT_DIRECTORY, "protected_role_metadata_would_be_read": True,
            "existing_sidecar_read_approval_retained": True, "existing_sidecar_read_attempts_spent": 0,
            "proposal_sha256": hashlib.sha256(raw).hexdigest()}


def inspect_administrative_export_approval(root: Path) -> dict[str, object]:
    """Verify the exact captured decision and source documents; no data I/O.

    The byte pin preserves the human decision supplied in this conversation.
    It authenticates neither institutional authority nor a global gate pass.
    The dormant proposal remains historical evidence, never the grant itself.
    """
    proposal = inspect_administrative_export_proposal(root)
    raw = (root / APPROVAL_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != APPROVAL_SHA256:
        raise ValueError("Administrative approval SHA-256 mismatch; edited records cannot grant access")
    approval = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant, parse_float=_finite_float)
    expected = {
        "schema_version": 1, "approval_id": GRANT_ID,
        "status": "APPROVED_ONE_ADMINISTRATIVE_METADATA_EXPORT",
        "authority": "Current human user approving as project owner (Habib)",
        "local_date": "2026-11-18", "question": APPROVAL_QUESTION,
        "exact_reply": "Allow one metadata-only export (Recommended)",
        "administrative_attempts_approved": 1, "input_path": SPLIT_PATH,
        "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256,
        "output_directory": OUTPUT_DIRECTORY, "projection_role": "model_selection_source",
        "projection_domain": "source",
        "protected_role_metadata_read_exception": ["normal_validation_source", "reserved_target_adaptation_normal",
                                                    "final_source_test", "final_target_test"],
        "query_policy": {"debit_before_open": True, "failures_spend_attempt": True, "refunds": False},
        "retries": 0, "scope_limits": {
            "audio_noise_or_scores_access": False, "existing_sidecar_read_attempt_must_remain_unused": True,
            "other_input_reads": 0, "protected_rows_or_summaries_in_outputs": False,
            "split_reassignment": False, "training_calibration_or_inference": False,
        }, "gate0_passed": False, "institutional_authority_authenticated": False,
    }
    if (type(approval) is not dict or set(approval) != set(expected) | {"source_bindings", "captured_utc"}
            or json.dumps({key: approval[key] for key in expected}, sort_keys=True) != json.dumps(expected, sort_keys=True)):
        raise ValueError("Administrative approval scope or exact human decision differs")
    captured = datetime.fromisoformat(approval["captured_utc"])
    if captured.utcoffset() is None or captured.utcoffset().total_seconds() != 0:
        raise ValueError("Administrative approval requires a UTC capture time")
    if type(approval["source_bindings"]) is not dict or set(approval["source_bindings"]) != APPROVAL_SOURCE_PATHS:
        raise ValueError("Administrative approval source inventory differs")
    for relative, digest in approval["source_bindings"].items():
        if (type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest):
            raise ValueError("Administrative approval source SHA-256 mismatch: " + relative)
    return {"approval_id": GRANT_ID, "approval_sha256": APPROVAL_SHA256,
            "approval_path": APPROVAL_PATH, "administrative_attempts_approved": 1,
            "input_path": SPLIT_PATH, "expected_canonical_sha256": EXPECTED_CANONICAL_SHA256,
            "output_directory": OUTPUT_DIRECTORY, "retries": 0,
            "source_bindings": dict(approval["source_bindings"]),
            "proposal_sha256": proposal["proposal_sha256"],
            "protected_role_metadata_read_exception": True,
            "existing_sidecar_read_attempt_must_remain_unused": True,
            "gate0_passed": False, "institutional_authority_authenticated": False}


@dataclass(frozen=True)
class ApprovedAdministrativeExportResult:
    """Return the export and audit bytes without reopening either output."""

    prepared: SelectionSidecarExport
    execution_receipt_json: str


def export_approved_shared_split_once(root: Path, *, execute: bool = False) -> ApprovedAdministrativeExportResult:
    """Verify the fixed grant/source/environment, then spend its sole attempt.

    Default calls cannot execute. Real execution is bound to this checkout,
    fixed paths and the captured grant; callers cannot redirect its ledger.
    This is administrative metadata processing from a working-copy snapshot,
    not committed gate verification or research execution.
    """
    if type(execute) is not bool:
        raise ValueError("Explicit execution requires a boolean intent")
    if not execute:
        raise ValueError("Explicit execution is required; no shared-table content-open or debit performed")
    root = root.resolve()
    if root != PROJECT_ROOT:
        raise ValueError("Administrative execution cannot redirect the fixed project root or grant ledger")
    approval = inspect_administrative_export_approval(root)
    preflight = inspect_b5_software_preflight(root)
    input_path, output_directory = root / SPLIT_PATH, root / OUTPUT_DIRECTORY
    receipt_path = root / EXECUTION_RECEIPT_PATH
    if any(path.resolve() != path for path in (input_path, output_directory, receipt_path)):
        raise ValueError("Administrative input/output/receipt paths cannot be redirected through links")
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("Administrative execution receipt already exists; no retry or replacement permitted")
    provenance = f"{GRANT_ID}:approval-sha256:{APPROVAL_SHA256}"
    binding = AdministrativeExportBinding(input_path, EXPECTED_CANONICAL_SHA256, provenance, output_directory, GRANT_ID)
    audit = {
        "schema_version": 1, "record_kind": "approved_administrative_selection_sidecar_export",
        "approval": approval, "source_environment": preflight,
        "execution_context": "working_copy_administrative_metadata_exception_not_gate_verification",
        "input_path": str(input_path), "output_directory": str(output_directory),
        "producer_identity": "Argus fixed-source administrative selection-sidecar exporter v1",
        "producer_provenance_ref": provenance, "approved_sidecar_read_attempts_spent": 0,
        "audio_noise_features_or_scores_read": False, "training_calibration_or_inference_performed": False,
        "split_reassigned": False, "gate0_passed": False, "institutional_authority_authenticated": False,
    }
    try:
        prepared = export_bound_split_once(binding)
    except AdministrativeAttemptUnavailable:
        # A concurrent/repeated caller does not own the existing debit or audit.
        raise
    except Exception as error:
        # Inspect existence only. Never reopen an input, debit, output or outcome.
        debit_path = output_directory / (GRANT_ID + ".debit.json")
        spent = debit_path.exists() or debit_path.is_symlink()
        failure = {**audit, "status": "FAILED_ADMINISTRATIVE_EXPORT_NO_RETRY",
                   "administrative_attempts_spent": int(spent), "failure_type": type(error).__name__,
                   "protected_role_metadata_access": "not_reverified_after_failure",
                   "completed_utc": datetime.now(timezone.utc).isoformat(), "refund": False, "retries": 0}
        _write_exclusive(receipt_path, json.dumps(failure, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
        raise
    producer = json.loads(prepared.producer_receipt_json)
    receipt = {**audit, "status": "EXPORTED_SELECTION_ONLY_SIDECAR",
               "administrative_attempts_spent": 1, "shared_table_content_opens": 1,
               "protected_role_metadata_read_and_administratively_processed": True,
               "protected_rows_values_or_summaries_forwarded": False,
               "source_and_output_hashes_from_same_in_memory_buffers": True,
               "sidecar_output_content_reopened": False, "producer_receipt": producer,
               "sidecar_path": str(output_directory / "selection_metadata.json"),
               "completed_utc": datetime.now(timezone.utc).isoformat(), "refund": False, "retries": 0}
    receipt_json = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False)
    _write_exclusive(receipt_path, receipt_json.encode("utf-8"))
    return ApprovedAdministrativeExportResult(prepared, receipt_json)
