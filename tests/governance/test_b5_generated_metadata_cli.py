"""Integration checks for the source-only generated metadata preview."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/preview_b5_generated_metadata.py"


def test_cli_preserves_blocked_access_and_only_analyzes_complete_generated_support():
    result = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assessment = report["review_contract_assessment"]
    assert assessment["status"] == "VALID_DRAFT_BLOCKED"
    assert all(not stage["access_authorised"] for stage in assessment["stages"].values())
    assert assessment["real_data_query_budget"] == 0
    assert report["software_preflight"]["research_execution_authorised"] is False
    examples = report["examples"]
    assert len(examples) == 6
    for name, example in examples.items():
        review = example["metadata_review"]
        canonical = json.dumps(review, sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == example["metadata_review_sha256"]
        if name in {"complete_cross_section_units", "class_specific_units"}:
            assert review["generated_support_complete"] is True
            assert example["generated_feasibility"]["real_unit_independence_verified"] is False
        else:
            assert review["generated_support_complete"] is False
            assert review["support_units"] is None
            assert example["generated_feasibility"] is None
    assert examples["complete_cross_section_units"]["generated_feasibility"]["single_draw_missing_any_cell_probability_approx"] == 0
    assert examples["class_specific_units"]["generated_feasibility"]["single_draw_missing_any_cell_probability_approx"] == 0.5


@pytest.mark.parametrize("option", ["--manifest", "--dataset", "--metadata", "--execute"])
def test_cli_rejects_input_and_execution_options(option):
    result = subprocess.run([sys.executable, "-B", str(SCRIPT), option, "data/forbidden.json"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert not result.stdout


def test_source_preflight_failure_stops_before_fixture_creation(monkeypatch):
    spec = importlib.util.spec_from_file_location("b5_generated_metadata_preview", SCRIPT)
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    from argus.models import matched_reference_preflight

    def reject_preflight(_root):
        raise ValueError("rejected source binding")

    def forbidden_fixture():
        raise AssertionError("fixture created before source preflight")

    monkeypatch.setattr(matched_reference_preflight, "inspect_b5_software_preflight", reject_preflight)
    monkeypatch.setattr(preview, "generated_examples", forbidden_fixture)
    with pytest.raises(ValueError, match="rejected source binding"):
        preview.main()


def test_invalid_review_draft_stops_before_fixture_creation(monkeypatch):
    spec = importlib.util.spec_from_file_location("b5_generated_metadata_preview", SCRIPT)
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    from argus.models import matched_reference_preflight
    from argus.governance import b5_contract

    def reject_contract(_path, _root):
        raise ValueError("rejected review draft")

    def forbidden_fixture():
        raise AssertionError("fixture created before draft validation")

    monkeypatch.setattr(matched_reference_preflight, "inspect_b5_software_preflight", lambda _root: {})
    monkeypatch.setattr(b5_contract, "load_and_assess_review_contract", reject_contract)
    monkeypatch.setattr(preview, "generated_examples", forbidden_fixture)
    with pytest.raises(ValueError, match="rejected review draft"):
        preview.main()
