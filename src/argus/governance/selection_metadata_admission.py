"""Bind the completed producer to the existing one-attempt metadata scope."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from argus.governance.b5_metadata_access import (
    APPROVAL_PATH, DECISION_ID, REQUEST_PATH, REQUEST_DOC,
    _canonical, _unique_keys, _reject_constant, _finite_float, inspect_approved_metadata_scope,
)
from argus.governance.selection_metadata_read import (
    SelectionMetadataReadBinding, SelectionMetadataReadResult, SelectionMetadataAttemptUnavailable,
    _write_exclusive, read_bound_selection_metadata_once,
)
from argus.models.matched_reference_preflight import inspect_b5_software_preflight

INPUT_BINDING_PATH = "docs/audits/b5_selection_readiness_2026_11_18_v1/input_binding.json"
INPUT_BINDING_SHA256 = "acb29bbfdc6033ba1f3c1b431ca530b5a8832ba0c02510e4621299913f9db9b5"
SIDECAR_PATH = "outputs/b5_selection_sidecar_producer_v1/selection_metadata.json"
EXPECTED_INPUT_SHA256 = "c1b1e11aa893c59471809965b7473c08c1963d4288e520f6d79ed7adc0daf9ba"
DECLARED_INPUT_BYTE_COUNT = 61673
OUTPUT_DIRECTORY = "outputs/b5_selection_metadata_stage_01_v1"
GRANT_ID = DECISION_ID
PRODUCER_IDENTITY = "Argus fixed-source administrative selection-sidecar exporter v1"
PRODUCER_APPROVAL_PATH = "docs/audits/b5_sidecar_export_2026_11_18_v1/approval.json"
PRODUCER_APPROVAL_SHA256 = "96b97df79fb2fcb5db12d1352c50173f28913070962d9f09dd3516a7d6c83a2a"
READ_APPROVAL_SHA256 = "5c796ca7aa0ad33c50c52ad1549e1fb1f2450ad52cce979f64e0faf23b30cbac"
PRODUCER_PROVENANCE_REF = f"b5-administrative-selection-sidecar-export-01:approval-sha256:{PRODUCER_APPROVAL_SHA256}"
PRODUCER_SNAPSHOT_PATH = "docs/environment/b5_selection_sidecar_activation_v1_verification_2026_11_18.json"
PRODUCER_SOURCE_PATHS = {
    "src/argus/governance/selection_sidecar_export.py",
    "src/argus/governance/selection_sidecar_production.py",
    "src/argus/governance/selection_metadata.py",
}
REQUIRED_BINDING_SOURCES = {
    "AGENTS.md", APPROVAL_PATH, REQUEST_PATH, REQUEST_DOC, PRODUCER_APPROVAL_PATH,
    "docs/b5_selection_sidecar_export_result.md", PRODUCER_SNAPSHOT_PATH, *PRODUCER_SOURCE_PATHS,
}
EXECUTION_RECEIPT_PATH = f"{OUTPUT_DIRECTORY}/{GRANT_ID}.admission_execution.json"
# The human grant names this original workspace. Copying code/evidence into a
# new checkout must not create a second ledger for the same approved attempt.
PROJECT_ROOT = Path("D:/FYP/Argus")


def inspect_selection_metadata_admission(root: Path) -> dict[str, object]:
    """Read only pinned source evidence, never sidecar or runtime receipts.

    Producer provenance comes from the trusted successful export in this
    conversation and the immutable result/source snapshot. It establishes
    metadata projection only, not recording identity or independent units.
    Historical zero counters remain approval-time facts, not live accounting.
    """
    raw = (root / INPUT_BINDING_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_BINDING_SHA256:
        raise ValueError("Metadata input binding SHA-256 mismatch; edited bindings cannot grant access")
    record = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant, parse_float=_finite_float)
    expected = {
        "schema_version": 1, "binding_id": "b5-selection-metadata-stage-01-input-v1",
        "status": "BOUND_TO_EXISTING_ONE_ATTEMPT_METADATA_SCOPE", "prepared_date": "2026-11-18",
        "decision_id": DECISION_ID, "grant_id": GRANT_ID, "input_path": SIDECAR_PATH,
        "expected_input_sha256": EXPECTED_INPUT_SHA256, "declared_input_byte_count": DECLARED_INPUT_BYTE_COUNT,
        "producer_identity": PRODUCER_IDENTITY, "producer_provenance_ref": PRODUCER_PROVENANCE_REF,
        "producer_result_evidence": "Trusted completed-export tool outcome in this conversation on 2026-11-18, documented in the byte-bound result report",
        "output_directory": OUTPUT_DIRECTORY, "approved_attempt_allowance": 1, "new_attempt_allowance_created": False,
        "scope": {"role": "model_selection_source", "domain": "source",
                  "purpose": "selection_source_structural_metadata_report_before_uncertainty_adoption",
                  "audio_noise_or_scores_access": False, "shared_split_or_manifest_read": False,
                  "follow_evidence_references": False, "model_or_threshold_fitting": False,
                  "real_feasibility_or_inference": False, "groups_inferred": False,
                  "gate0_passed": False, "institutional_authority_authenticated": False},
        "query_policy": {"debit_before_content_open": True, "failures_spend_attempt": True,
                         "retries": 0, "refunds": False, "additional_content_opens": 0,
                         "expected_hash_checked_in_single_buffer_before_parse": True,
                         "initial_report_delivery_and_review": "same_buffer_included_in_approved_attempt",
                         "later_reinspection_or_reanalysis": "requires_separate_scope_and_accounting"},
    }
    if (type(record) is not dict or set(record) != set(expected) | {"source_bindings", "captured_utc"}
            or _canonical({key: record[key] for key in expected}) != _canonical(expected)):
        raise ValueError("Metadata input binding scope or fixed grant/input/output differs")
    captured = datetime.fromisoformat(record["captured_utc"])
    if (captured.utcoffset() is None or captured.utcoffset().total_seconds() != 0
            or captured.date().isoformat() != record["prepared_date"]):
        raise ValueError("Metadata input binding needs the exact UTC preparation date")
    hashes = record["source_bindings"]
    if type(hashes) is not dict or set(hashes) != REQUIRED_BINDING_SOURCES:
        raise ValueError("Metadata input binding source inventory differs")
    source_bytes = {}
    for relative, expected_digest in hashes.items():
        source_bytes[relative] = (root / relative).read_bytes()
        if type(expected_digest) is not str or hashlib.sha256(source_bytes[relative]).hexdigest() != expected_digest:
            raise ValueError("Metadata input binding source SHA-256 mismatch: " + relative)
    if (hashes[APPROVAL_PATH] != READ_APPROVAL_SHA256
            or hashes[PRODUCER_APPROVAL_PATH] != PRODUCER_APPROVAL_SHA256):
        raise ValueError("Metadata scope or producer approval differs from the human decision")
    approved = inspect_approved_metadata_scope(root)
    if (approved["approved_attempts"] != 1 or approved["decision_id"] != GRANT_ID
            or approved["approved_scope"]["report_destination"].rstrip("/") != OUTPUT_DIRECTORY):
        raise ValueError("Metadata admission cannot create a new grant or redirect the approved destination")
    snapshot = json.loads(source_bytes[PRODUCER_SNAPSHOT_PATH])
    if (snapshot["administrative_approval"]["approval_sha256"] != PRODUCER_APPROVAL_SHA256
            or snapshot["boundaries_at_verification_time"]["administrative_metadata_exception_approved"] is not True
            or any(snapshot["software_preflight"]["source_hashes"][path] != hashes[path]
                   for path in PRODUCER_SOURCE_PATHS)):
        raise ValueError("Metadata producer evidence does not match its approved source snapshot")
    return {"schema_version": 1, "status": "READ_SCOPE_AND_PRODUCER_BINDINGS_VERIFIED",
            "input_binding_path": INPUT_BINDING_PATH, "input_binding_sha256": INPUT_BINDING_SHA256,
            "read_approval_sha256": READ_APPROVAL_SHA256, "grant_id": GRANT_ID,
            "approved_attempt_allowance": 1, "new_attempt_allowance_created": False,
            "input_path": SIDECAR_PATH, "expected_input_sha256": EXPECTED_INPUT_SHA256,
            "declared_input_byte_count": DECLARED_INPUT_BYTE_COUNT,
            "producer_identity": PRODUCER_IDENTITY, "producer_provenance_ref": PRODUCER_PROVENANCE_REF,
            "output_directory": OUTPUT_DIRECTORY, "source_bindings": dict(hashes),
            "live_execution_accounting_inspected": False, "data_content_read_by_inspector": False,
            "producer_evidence_scope": "attributable_metadata_projection_not_audio_identity_or_independence",
            "gate0_passed": False, "research_execution_authorised": False,
            "institutional_authority_authenticated": False}


def summarize_selection_metadata_report(report) -> dict[str, object]:
    """Initial review from the returned report buffer; no file reinspection."""
    payload = report.to_dict()
    field_counts = Counter(field for fields in payload["unknowns_by_parent"].values() for field in fields)
    return {"status": payload["status"], "parent_count": payload["parent_count"],
            "sidecar_sha256": payload["sidecar_sha256"], "sidecar_byte_count": payload["sidecar_byte_count"],
            "required_cell_counts": payload["required_cell_counts"], "original_missing_cells": payload["original_missing_cells"],
            "proposed_unit_count": payload["proposed_unit_count"],
            "unassigned_proposed_unit_parent_count": payload["unassigned_proposed_unit_parent_count"],
            "unknown_parent_count": len(payload["unknowns_by_parent"]), "unknown_field_counts": dict(sorted(field_counts.items())),
            "contradiction_count": len(payload["contradictions"]),
            "real_unit_independence_verified": payload["real_unit_independence_verified"],
            "relationship_completeness_verified": payload["relationship_completeness_verified"],
            "audio_byte_hashes_verified": payload["audio_byte_hashes_verified"],
            "scientific_acceptance_evaluated": payload["scientific_acceptance_evaluated"]}


@dataclass(frozen=True)
class AdmittedSelectionMetadataReadResult:
    read_result: SelectionMetadataReadResult
    execution_receipt_json: str


def read_admitted_selection_metadata_once(root: Path, *, execute: bool = False) -> AdmittedSelectionMetadataReadResult:
    """Use the original grant once after exact source/environment admission."""
    if type(execute) is not bool or execute is not True:
        raise ValueError("Explicit execution is required; no metadata read or debit performed")
    root = root.resolve()
    if root != PROJECT_ROOT:
        raise ValueError("Metadata admission cannot redirect the fixed project root or grant ledger")
    admission = inspect_selection_metadata_admission(root)
    preflight = inspect_b5_software_preflight(root)
    input_path, output_directory, audit_path = root / SIDECAR_PATH, root / OUTPUT_DIRECTORY, root / EXECUTION_RECEIPT_PATH
    if any(path.resolve() != path for path in (input_path, output_directory, audit_path)):
        raise ValueError("Metadata input/output/audit paths cannot be redirected through links")
    if os.path.lexists(audit_path):
        raise SelectionMetadataAttemptUnavailable("Metadata execution audit already exists; no retry or replacement permitted")
    binding = SelectionMetadataReadBinding(GRANT_ID, input_path, PRODUCER_IDENTITY,
                                          PRODUCER_PROVENANCE_REF, output_directory, EXPECTED_INPUT_SHA256)
    audit = {"schema_version": 1, "record_kind": "admitted_selection_metadata_read_execution",
             "admission": admission, "source_environment": preflight,
             "execution_context": "working_copy_metadata_stage_not_gate_verification",
             "audio_noise_features_or_scores_read": False, "shared_split_or_manifest_reopened": False,
             "administrative_export_attempts_spent": 1, "additional_administrative_export_attempts": 0,
             "gate0_passed": False, "research_execution_authorised": False,
             "institutional_authority_authenticated": False}
    try:
        read_result = read_bound_selection_metadata_once(binding)
    except SelectionMetadataAttemptUnavailable:
        raise  # Rejected callers do not own the debit or the final audit.
    except Exception as error:
        failure = {**audit, "status": "FAILED_METADATA_READ_NO_RETRY",
                   "metadata_attempts_spent": int(os.path.lexists(binding.debit_path)),
                   "failure_type": type(error).__name__, "retry_permitted": False, "refunded": False,
                   "completed_utc": datetime.now(timezone.utc).isoformat()}
        _write_exclusive(audit_path, _canonical(failure).encode("utf-8"))
        raise
    summary = summarize_selection_metadata_report(read_result.report)
    receipt = {**audit, "status": "COMPLETED_APPROVED_METADATA_STAGE", "metadata_attempts_spent": 1,
               "metadata_content_opens": 1, "input_and_report_not_reopened": True,
               "structural_summary": summary, "metadata_report_sha256": read_result.report.sha256,
               "metadata_report_path": str(binding.report_path), "read_outcome": json.loads(read_result.outcome_json),
               "retry_permitted": False, "refunded": False, "completed_utc": datetime.now(timezone.utc).isoformat()}
    receipt_json = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False)
    _write_exclusive(audit_path, receipt_json.encode("utf-8"))
    return AdmittedSelectionMetadataReadResult(read_result, receipt_json)
