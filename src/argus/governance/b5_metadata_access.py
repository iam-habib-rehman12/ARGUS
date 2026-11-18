"""Source-bound approved metadata scope; the current grant has no safe input."""

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

APPROVAL_PATH = "docs/audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json"
REQUEST_PATH = "docs/audits/b5_metadata_access_request_2026_11_15_v1/request_draft.json"
REQUEST_DOC = "docs/b5_metadata_access_request.md"
DECISION_ID = "b5-selection-metadata-stage-01-scope-v1"


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata approval key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite metadata approval value: " + value)


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Non-finite metadata approval value")
    return parsed


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def inspect_approved_metadata_scope(root: Path) -> dict[str, object]:
    """Validate this pending-input approval; never read its proposed data paths.

    The record attributes an explicit project-owner choice. This checker does
    not authenticate institutional authority or turn edited input fields into
    a new source binding. A subsequent binding record is needed for actual I/O.
    """
    raw = (root / APPROVAL_PATH).read_bytes()
    record = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant, parse_float=_finite_float)
    keys = {"schema_version", "decision_id", "record_kind", "prepared_date", "captured_utc", "status",
            "scope_authorised", "input_bound", "access_ready", "approved_scope", "adopted_query_policy",
            "accounting", "input_state", "conversation_evidence", "boundaries", "software_scope",
            "next_input_dependency", "sources"}
    if (type(record) is not dict or set(record) != keys or type(record["schema_version"]) is not int
            or record["schema_version"] != 1 or record["decision_id"] != DECISION_ID
            or record["record_kind"] != "attributable_project_owner_metadata_scope_approval_input_unavailable"
            or record["status"] != "APPROVED_SCOPE_NO_EXISTING_INPUT"
            or record["scope_authorised"] is not True or record["input_bound"] is not False
            or record["access_ready"] is not False):
        raise ValueError("Expected approved metadata scope with no existing input; edited flags cannot enable access")
    dependency = "Responsible producer must supply selection-only metadata through an independently permitted source; existing mixed-role loaders cannot be used under this read grant"
    if (record["prepared_date"] != "2026-11-15" or type(record["captured_utc"]) is not str
            or record["next_input_dependency"] != dependency):
        raise ValueError("Metadata approval preparation fields or input dependency differ")
    try:
        timestamp = datetime.fromisoformat(record["captured_utc"])
    except ValueError as error:
        raise ValueError("Metadata approval capture timestamp must be explicit") from error
    if timestamp.tzinfo is None:
        raise ValueError("Metadata approval capture timestamp must include timezone")
    expected_accounting = {"approved_attempts": 1, "reserved_attempts": 0, "spent_attempts": 0,
                           "usable_attempts": 0, "status": "NOT_STARTED_INPUT_UNAVAILABLE"}
    expected_input = {"exact_path": None, "producer": None, "producer_provenance": None,
                      "user_reports_existing_selection_only_sidecar": False, "filesystem_inventory_verified": False}
    if (_canonical(record["accounting"]) != _canonical(expected_accounting)
            or _canonical(record["input_state"]) != _canonical(expected_input)):
        raise ValueError("Missing-input approval cannot spend, reset or bind a query by editing its record")
    sources = record["sources"]
    if type(sources) is not dict or set(sources) != {REQUEST_PATH, REQUEST_DOC}:
        raise ValueError("Metadata approval must bind its exact prepared request")
    source_bytes = {}
    for relative, expected in sources.items():
        source_bytes[relative] = (root / relative).read_bytes()
        if hashlib.sha256(source_bytes[relative]).hexdigest() != expected:
            raise ValueError("Metadata request source SHA-256 mismatch: " + relative)
    request = json.loads(source_bytes[REQUEST_PATH], object_pairs_hook=_unique_keys, parse_constant=_reject_constant, parse_float=_finite_float)
    expected_policy = {**request["proposed_query_policy"], "adopted": True}
    expected_scope = {**request["proposed_scope"],
        "accountable_researcher": "Habib (project technical lead and current human user)",
        "operator": "Codex under the accountable researcher's instruction",
        "authority_identity": "Current human user approving as project owner",
        "authority_basis_and_evidence": "Explicit current-chat approval of the prepared one-attempt metadata scope",
        "metadata_stage_gate0_disposition": "Project-owner approval of this limited metadata stage while global Gate 0 remains pending",
        "report_destination_approved": True}
    if (_canonical(record["adopted_query_policy"]) != _canonical(expected_policy)
            or _canonical(record["approved_scope"]) != _canonical(expected_scope)):
        raise ValueError("Approved scope/accounting differs from the human-selected request")
    evidence = record["conversation_evidence"]
    expected_evidence = [
        {"question": "Which existing metadata file contains only `model_selection_source` source records, and who produced it? Please give its exact path and producer/provenance, or say that no selection-only sidecar exists. I’m preparing the access request; I have not opened real metadata.",
         "exact_reply": "no", "effect": "User reports no existing selection-only sidecar; no filesystem inventory inferred"},
        {"question": "Do you approve the [prepared metadata-only request](D:/FYP/Argus/docs/b5_metadata_access_request.md) as project owner for this limited stage while Gate 0 remains pending? It proposes one selection-only sidecar read attempt, charged even on failure, includes initial report delivery, and allows no retries. The exact approved input and producer provenance are still required. This decision is needed because the current B5 contract keeps the real-data query budget at zero.",
         "exact_reply": "Approve one-attempt scope", "effect": "Adopts the proposed one-attempt scope and accounting, conditional on the required safe input/producer binding"},
    ]
    if _canonical(evidence) != _canonical(expected_evidence):
        raise ValueError("Explicit metadata input/approval replies must be preserved")
    boundaries = {"institutional_authority_authenticated": False, "gate0_passed": False,
        "historical_acceptance_granted": False, "protocol_frozen": False,
        "research_execution_authorised": False, "protected_role_access_enabled": False,
        "real_sidecar_production_authorised": False, "mixed_role_manifest_filtering_authorised": False,
        "real_metadata_access_performed": False, "commit_authorised_by_this_record": False}
    software = {"single_buffer_reader_implementation": True, "durable_accounting_implementation": True,
                "generated_file_verification": True, "actual_read_blocked_until_safe_input_bound": True}
    if (_canonical(record["boundaries"]) != _canonical(boundaries)
            or _canonical(record["software_scope"]) != _canonical(software)):
        raise ValueError("Metadata scope approval cannot grant production or broader research authority")
    return {
        "schema_version": 1, "decision_id": DECISION_ID, "status": "APPROVED_SCOPE_INPUT_UNAVAILABLE",
        "scope_authorised": True, "metadata_access_ready": False,
        "approved_attempts": 1, "reserved_attempts": 0, "spent_attempts": 0, "usable_attempts": 0,
        "input_state": dict(expected_input), "approved_scope": expected_scope, "adopted_query_policy": expected_policy,
        "source_bindings": dict(sources), "approval_sha256": hashlib.sha256(raw).hexdigest(),
        "project_owner_approval_recorded": True, "institutional_authority_authenticated": False,
        "gate0_passed": False, "protocol_frozen": False, "research_execution_authorised": False,
        "real_sidecar_production_authorised": False, "mixed_role_manifest_filtering_authorised": False,
        "data_content_opened": False, "query_debit_written": False,
    }


def read_approved_selection_metadata_once(root: Path):
    """Refuse the present missing-input grant before any debit or input I/O.

    The durable read kernel is implemented separately and tested on generated
    files. It is not execution permission. This version cannot accept an input
    supplied via caller arguments or edits to its missing-input record.
    """
    inspect_approved_metadata_scope(root)
    raise ValueError("Approved metadata attempt has no existing selection-only sidecar/producer binding; no debit or content-open performed")
