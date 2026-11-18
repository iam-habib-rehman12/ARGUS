"""Source-only draft validation; no recording/noise metadata or authority claims."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from argus.governance import b5_contract as contract

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / contract.CONTRACT_PATH


def draft():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def write_draft(tmp_path, payload):
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_bound_draft_preserves_adoption_and_all_stages_stay_blocked():
    report = contract.load_and_assess_review_contract(CONFIG, ROOT)
    assert report["adopted_choices_match_source"] is True
    assert report["proposal_claim_count"] == 8
    assert report["proposed_lower_tail_probability"] == pytest.approx(0.00625)
    assert len(report["unresolved_decisions"]) == 11
    assert report["proposal_adopted"] is False
    assert report["authority_authenticated"] is False
    assert report["real_data_query_budget"] == 0
    assert all(stage["blocking_decisions"] and not stage["access_authorised"] for stage in report["stages"].values())
    assert report["stages"]["content_binding"]["requires_previous_stages"] == ["scientific_freeze"]


@pytest.mark.parametrize("field", ["real_data_execution_enabled", "protected_role_access_enabled", "protocol_frozen", "gate0_passed"])
def test_activation_flags_reject_before_any_source_binding_is_read(tmp_path, field):
    payload = draft()
    payload["scope"][field] = True
    path = write_draft(tmp_path, payload)
    original = Path.read_bytes
    def only_draft(file, *args, **kwargs):
        assert file == path
        return original(file, *args, **kwargs)
    with patch.object(Path, "read_bytes", only_draft), pytest.raises(ValueError, match="non-executing"):
        contract.load_and_assess_review_contract(path, ROOT)


@pytest.mark.parametrize("change", ["frozen_status", "nonzero_budget", "boolean_budget", "proposal_adopted",
                                   "changed_family", "duplicate_claim", "missing_decision", "fake_decision_approval",
                                   "missing_proposal", "wrong_proposal_direction", "nonfinite_coverage", "bool_replicates"])
def test_invalid_or_self_approved_contract_cannot_advance(change):
    payload = draft()
    if change == "frozen_status":
        payload["status"] = "FROZEN"
    elif change == "nonzero_budget":
        payload["scope"]["real_data_query_budget"] = 30
    elif change == "boolean_budget":
        payload["scope"]["real_data_query_budget"] = False
    elif change == "proposal_adopted":
        payload["proposal"]["adopted"] = True
    elif change == "changed_family":
        payload["proposal"]["family"].pop()
    elif change == "duplicate_claim":
        payload["proposal"]["family"][0] = payload["proposal"]["family"][1]
    elif change == "missing_decision":
        payload["decisions"].pop(contract.DECISIONS[0])
    elif change == "fake_decision_approval":
        payload["decisions"][contract.DECISIONS[0]] = {"status": "accepted", "value": "independent", "evidence_bindings": ["fake approval"]}
    elif change == "missing_proposal":
        payload["proposal"] = None
    elif change == "wrong_proposal_direction":
        payload["proposal_selection"]["selected_proposal"] = "joint_only"
    elif change == "nonfinite_coverage":
        payload["proposal"]["nominal_family_coverage"] = float("nan")
    elif change == "bool_replicates":
        payload["proposal"]["replicates"] = True
    with pytest.raises(ValueError):
        contract.assess_review_contract(payload)


def test_adopted_recipe_cannot_be_changed_in_the_new_draft(tmp_path):
    payload = draft()
    payload["adopted"]["recipe"]["fixed_epochs"] = 5
    with pytest.raises(ValueError, match="Previously adopted"):
        contract.load_and_assess_review_contract(write_draft(tmp_path, payload), ROOT)


def test_source_hash_drift_or_redirect_cannot_open_unapproved_data(tmp_path):
    payload = draft()
    payload["sources"]["instructions"]["path"] = "data/forbidden.json"
    path = write_draft(tmp_path, payload)
    original = Path.read_bytes
    with patch.object(Path, "read_bytes", lambda file, *args, **kwargs: original(file, *args, **kwargs) if file == path else (_ for _ in ()).throw(AssertionError("Source read after redirect"))), \
            pytest.raises(ValueError, match="bound source document"):
        contract.load_and_assess_review_contract(path, ROOT)
    payload = draft()
    payload["sources"]["instructions"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        contract.load_and_assess_review_contract(write_draft(tmp_path, payload), ROOT)


def test_duplicate_json_keys_and_nonfinite_constants_are_rejected(tmp_path):
    for text in ('{"schema_version": 1, "schema_version": 1}', '{"value": NaN}'):
        path = tmp_path / "bad.json"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            contract.load_and_assess_review_contract(path, ROOT)


def test_review_accesses_only_source_documents_and_execution_is_always_rejected():
    original = Path.read_bytes
    def source_only(file, *args, **kwargs):
        assert file.relative_to(ROOT).parts[0] not in {"data", "results", "outputs"}
        return original(file, *args, **kwargs)
    with patch.object(Path, "read_bytes", source_only):
        report = contract.load_and_assess_review_contract(CONFIG, ROOT)
    with pytest.raises(ValueError, match="cannot authorize research"):
        contract.reject_research_execution(report)
    with pytest.raises(ValueError, match="cannot authorize research"):
        contract.reject_research_execution({"research_execution_authorised": True})
    with patch.object(Path, "read_bytes", side_effect=AssertionError("Protected contract read")), pytest.raises(ValueError):
        contract.load_and_assess_review_contract(ROOT / "data/forbidden.json", ROOT)


def test_cli_outputs_a_blocked_draft_and_has_no_execution_switch():
    command = [sys.executable, "-B", str(ROOT / "scripts/review_b5_uncertainty_contract.py")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "VALID_DRAFT_BLOCKED"
    assert subprocess.run([*command, "--execute"], capture_output=True).returncode == 2


def test_invalid_review_stops_generated_driver_before_fixture_creation():
    from types import SimpleNamespace
    from argus.models import matched_reference_noisy_selection as noisy
    spec = SimpleNamespace(bridge=SimpleNamespace(comparison=SimpleNamespace(contract=SimpleNamespace(
        leakage=SimpleNamespace(repository_root=ROOT)))))
    with patch.object(noisy, "inspect_b5_software_preflight", return_value={}), \
            patch.object(noisy, "load_and_assess_review_contract", side_effect=ValueError("invalid review draft")), \
            patch.object(noisy.bridge, "generate_waveform_fixtures", side_effect=AssertionError("Early fixtures")) as generate, \
            pytest.raises(ValueError, match="invalid review draft"):
        noisy.run_generated_noisy_selection(spec)
    generate.assert_not_called()
