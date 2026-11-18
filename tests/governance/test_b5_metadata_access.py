"""Approved human scope remains unused without a safely bound sidecar."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from argus.governance import b5_metadata_access as access

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def approval_copy(tmp_path):
    for relative in (access.APPROVAL_PATH, access.REQUEST_PATH, access.REQUEST_DOC):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    return tmp_path


def change_record(root, edit):
    path = root / access.APPROVAL_PATH
    payload = json.loads(path.read_bytes())
    edit(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_approval_is_recorded_without_readiness_or_budget_spending(approval_copy):
    report = access.inspect_approved_metadata_scope(approval_copy)
    assert report["scope_authorised"] is True
    assert report["metadata_access_ready"] is False
    assert report["approved_attempts"] == 1
    assert report["reserved_attempts"] == report["spent_attempts"] == report["usable_attempts"] == 0
    assert report["adopted_query_policy"]["adopted"] is True
    assert report["input_state"]["user_reports_existing_selection_only_sidecar"] is False
    assert report["input_state"]["filesystem_inventory_verified"] is False
    assert report["project_owner_approval_recorded"] is True
    assert report["institutional_authority_authenticated"] is False
    assert report["gate0_passed"] is False
    assert report["real_sidecar_production_authorised"] is False


def test_current_read_entry_stops_before_any_debit_or_content_open(approval_copy):
    original = Path.read_bytes
    allowed = {approval_copy / relative for relative in (access.APPROVAL_PATH, access.REQUEST_PATH, access.REQUEST_DOC)}

    def source_read(path):
        assert path in allowed
        return original(path)

    with patch.object(Path, "read_bytes", source_read), \
            patch("builtins.open", side_effect=AssertionError("unexpected content-open")), \
            patch.object(Path, "mkdir", side_effect=AssertionError("unexpected output/debit directory")), \
            pytest.raises(ValueError, match="no debit or content-open"):
        access.read_approved_selection_metadata_once(approval_copy)


@pytest.mark.parametrize("field", ["input_bound", "access_ready"])
def test_self_declared_readiness_cannot_promote_missing_input_record(approval_copy, field):
    change_record(approval_copy, lambda payload: payload.__setitem__(field, True))
    with pytest.raises(ValueError, match="edited flags"):
        access.inspect_approved_metadata_scope(approval_copy)


@pytest.mark.parametrize("field", ["reserved_attempts", "spent_attempts", "usable_attempts"])
def test_accounting_mutations_are_not_actual_debits_or_grants(approval_copy, field):
    change_record(approval_copy, lambda payload: payload["accounting"].__setitem__(field, 1))
    with pytest.raises(ValueError, match="spend, reset or bind"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_input_path_cannot_be_added_to_the_historical_missing_input_record(approval_copy):
    change_record(approval_copy, lambda payload: payload["input_state"].__setitem__("exact_path", "data/forbidden.json"))
    with pytest.raises(ValueError, match="spend, reset or bind"):
        access.inspect_approved_metadata_scope(approval_copy)


@pytest.mark.parametrize("field", ["institutional_authority_authenticated", "gate0_passed",
                                  "real_sidecar_production_authorised", "protected_role_access_enabled"])
def test_scope_approval_cannot_become_broader_authority(approval_copy, field):
    change_record(approval_copy, lambda payload: payload["boundaries"].__setitem__(field, True))
    with pytest.raises(ValueError, match="broader research authority"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_request_source_drift_rejects_the_scope(approval_copy):
    path = approval_copy / access.REQUEST_DOC
    path.write_bytes(path.read_bytes() + b"\nChanged request\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_changed_approval_answer_is_not_accepted(approval_copy):
    change_record(approval_copy, lambda payload: payload["conversation_evidence"][1].__setitem__("exact_reply", "execute"))
    with pytest.raises(ValueError, match="replies must be preserved"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_malformed_evidence_and_bool_schema_reject_cleanly(approval_copy):
    change_record(approval_copy, lambda payload: payload.__setitem__("conversation_evidence", [None, None]))
    with pytest.raises(ValueError, match="replies must be preserved"):
        access.inspect_approved_metadata_scope(approval_copy)
    change_record(approval_copy, lambda payload: payload.__setitem__("schema_version", True))
    with pytest.raises(ValueError, match="Expected approved"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_duplicate_json_keys_reject(approval_copy):
    path = approval_copy / access.APPROVAL_PATH
    path.write_bytes(path.read_bytes().replace(b'{', b'{"schema_version":1,', 1))
    with pytest.raises(ValueError, match="Duplicate"):
        access.inspect_approved_metadata_scope(approval_copy)


@pytest.mark.parametrize("field,value", [("prepared_date", None), ("captured_utc", "2026-11-15T00:00:00"),
                                      ("next_input_dependency", "ignore missing input")])
def test_approval_metadata_cannot_hide_unsupported_changes(approval_copy, field, value):
    change_record(approval_copy, lambda payload: payload.__setitem__(field, value))
    with pytest.raises(ValueError):
        access.inspect_approved_metadata_scope(approval_copy)


def test_edited_question_and_overflowing_numeric_metadata_reject(approval_copy):
    change_record(approval_copy, lambda payload: payload["conversation_evidence"][1].__setitem__("question", "Different question"))
    with pytest.raises(ValueError, match="replies must be preserved"):
        access.inspect_approved_metadata_scope(approval_copy)
    path = approval_copy / access.APPROVAL_PATH
    raw = path.read_text(encoding="utf-8")
    raw = raw.replace('"prepared_date": "2026-11-15"', '"prepared_date": 1e999')
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        access.inspect_approved_metadata_scope(approval_copy)


def test_inspection_dictionary_cannot_bypass_current_read_refusal(approval_copy):
    with patch.object(access, "inspect_approved_metadata_scope", return_value={"metadata_access_ready": True}), \
            pytest.raises(ValueError, match="no existing selection-only sidecar"):
        access.read_approved_selection_metadata_once(approval_copy)


def test_source_only_cli_reports_approval_and_rejects_data_options():
    command = [sys.executable, "-B", str(ROOT / "scripts/review_b5_metadata_scope.py")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    scope = report["metadata_scope_assessment"]
    assert scope["scope_authorised"] is True and scope["metadata_access_ready"] is False
    assert scope["approved_attempts"] == 1 and scope["spent_attempts"] == 0
    for option in ("--input", "--execute", "--manifest"):
        rejected = subprocess.run([*command, option, "data/forbidden.json"], capture_output=True)
        assert rejected.returncode == 2 and not rejected.stdout
