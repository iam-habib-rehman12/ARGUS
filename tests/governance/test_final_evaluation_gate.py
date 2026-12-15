"""Synthetic verification that the final-evaluation gate fails closed.

Every test asserts a refusal path. None opens protected data. Authorization
records and protocol files are temporary fixtures; the leakage reports are
synthetic stand-ins, never the real split artifacts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from argus.governance.final_evaluation_gate import (
    FinalEvaluationRefused,
    GATE_ID,
    evaluate_gate,
    historical_artifact_state,
    load_authorization,
    protocol_digest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_ID = "argus-development-access-v2"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout


def write_protocol(path: Path, body: str = "reviewed plan\n") -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def valid_authorization(protocol: Path, **changes) -> dict:
    payload = {
        "schema_version": 1,
        "authorization_id": "fixture-authorization",
        "gate_id": GATE_ID,
        "gate6_passed": True,
        "authorized_by_role": "fixture supervisor",
        "authorization_kind": "supervisor_written",
        "protocol_digest": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "producing_commit": git("rev-parse", "HEAD").strip(),
        "permitted_roles": ["final_source_test", "final_target_test"],
        "single_shot": True,
        "real_data_execution_enabled": True,
    }
    payload.update(changes)
    return payload


def passing_report(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "guard_id": "argus-leakage-guard-v2",
                "overall_status": "pass_with_known_lineage_limitation",
                "operation_policy": {"final_access_operations": []},
            }
        ),
        encoding="utf-8",
    )
    return path


class TestAuthorizationRecord:
    def test_missing_record_is_refused(self, tmp_path):
        with pytest.raises(FinalEvaluationRefused, match="not found"):
            load_authorization(tmp_path / "absent.json")

    def test_malformed_json_is_refused(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(FinalEvaluationRefused, match="not valid JSON"):
            load_authorization(path)

    def test_missing_field_is_refused(self, tmp_path):
        protocol = write_protocol(tmp_path / "protocol.md")
        payload = valid_authorization(protocol)
        del payload["single_shot"]
        path = tmp_path / "auth.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FinalEvaluationRefused, match="missing fields"):
            load_authorization(path)

    def test_unreviewed_extra_field_is_refused(self, tmp_path):
        protocol = write_protocol(tmp_path / "protocol.md")
        payload = valid_authorization(protocol)
        payload["bypass"] = True
        path = tmp_path / "auth.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FinalEvaluationRefused, match="unreviewed fields"):
            load_authorization(path)

    @pytest.mark.parametrize(
        "field,value,match",
        [
            ("gate6_passed", False, "Gate 6 is not recorded as passed"),
            ("real_data_execution_enabled", False, "does not enable real-data"),
            ("single_shot", False, "not single-shot"),
            ("gate_id", "other-gate", "different gate"),
            ("schema_version", 2, "Unsupported authorization schema"),
            ("authorization_kind", "verbal", "written supervisor"),
            ("protocol_digest", "not-a-digest", "lowercase SHA-256"),
            ("producing_commit", "abc123", "full lowercase commit"),
            ("permitted_roles", ["normal_validation_source"], "may only name"),
            ("permitted_roles", [], "non-empty list"),
            ("permitted_roles", ["final_source_test", "final_source_test"], "duplicates"),
            ("authorized_by_role", "  ", "Authorizing role is empty"),
        ],
    )
    def test_each_invalid_field_is_refused(self, tmp_path, field, value, match):
        protocol = write_protocol(tmp_path / "protocol.md")
        payload = valid_authorization(protocol, **{field: value})
        path = tmp_path / "auth.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FinalEvaluationRefused, match=match):
            load_authorization(path)

    def test_valid_record_loads(self, tmp_path):
        protocol = write_protocol(tmp_path / "protocol.md")
        path = tmp_path / "auth.json"
        path.write_text(json.dumps(valid_authorization(protocol)), encoding="utf-8")
        loaded = load_authorization(path)
        assert loaded["gate_id"] == GATE_ID
        assert loaded["permitted_roles"] == ["final_source_test", "final_target_test"]


class TestGateEvaluation:
    def run_gate(self, tmp_path, *, authorization, report, protocol=None):
        protocol_path = protocol or write_protocol(tmp_path / "protocol.md")
        auth_path = tmp_path / "auth.json"
        auth_path.write_text(json.dumps(authorization(protocol_path)), encoding="utf-8")
        return evaluate_gate(
            root=PROJECT_ROOT,
            authorization_path=auth_path,
            protocol_path=protocol_path,
            leakage_report_path=report,
            expected_policy_id=POLICY_ID,
        )

    def test_every_check_is_retained_in_the_outcome(self, tmp_path):
        report = passing_report(tmp_path / "report.json")
        outcome = self.run_gate(tmp_path, authorization=valid_authorization, report=report)
        names = {check.name for check in outcome.checks}
        assert names == {
            "authorization_record",
            "protocol_digest",
            "producing_commit",
            "clean_working_tree",
            "leakage_guard",
            "development_policy_binding",
        }

    def test_absent_authorization_refuses_immediately(self, tmp_path):
        outcome = evaluate_gate(
            root=PROJECT_ROOT,
            authorization_path=tmp_path / "absent.json",
            protocol_path=write_protocol(tmp_path / "protocol.md"),
            leakage_report_path=passing_report(tmp_path / "report.json"),
            expected_policy_id=POLICY_ID,
        )
        assert outcome.allowed is False
        assert [check.name for check in outcome.failed] == ["authorization_record"]

    def test_protocol_digest_mismatch_refuses(self, tmp_path):
        report = passing_report(tmp_path / "report.json")
        protocol = write_protocol(tmp_path / "protocol.md", "original\n")
        outcome = self.run_gate(
            tmp_path, authorization=valid_authorization, report=report, protocol=protocol
        )
        protocol.write_text("edited after authorization\n", encoding="utf-8")
        outcome = evaluate_gate(
            root=PROJECT_ROOT,
            authorization_path=tmp_path / "auth.json",
            protocol_path=protocol,
            leakage_report_path=report,
            expected_policy_id=POLICY_ID,
        )
        failed = {check.name for check in outcome.failed}
        assert "protocol_digest" in failed
        assert outcome.allowed is False

    def test_wrong_producing_commit_refuses(self, tmp_path):
        report = passing_report(tmp_path / "report.json")
        outcome = self.run_gate(
            tmp_path,
            authorization=lambda protocol: valid_authorization(
                protocol, producing_commit="0" * 40
            ),
            report=report,
        )
        assert "producing_commit" in {check.name for check in outcome.failed}
        assert outcome.allowed is False

    def test_missing_leakage_report_refuses(self, tmp_path):
        outcome = self.run_gate(
            tmp_path,
            authorization=valid_authorization,
            report=tmp_path / "absent-report.json",
        )
        assert "leakage_guard" in {check.name for check in outcome.failed}

    @pytest.mark.parametrize(
        "report_body,match",
        [
            ({"guard_id": "argus-leakage-guard-v1"}, "leakage guard is"),
            (
                {"guard_id": "argus-leakage-guard-v2", "overall_status": "fail"},
                "leakage status is",
            ),
            (
                {
                    "guard_id": "argus-leakage-guard-v2",
                    "overall_status": "pass",
                    "operation_policy": {"final_access_operations": ["something"]},
                },
                "prior final access",
            ),
        ],
    )
    def test_unacceptable_leakage_reports_refuse(self, tmp_path, report_body, match):
        report = tmp_path / "report.json"
        report.write_text(json.dumps(report_body), encoding="utf-8")
        outcome = self.run_gate(
            tmp_path, authorization=valid_authorization, report=report
        )
        failed = [check for check in outcome.failed if check.name == "leakage_guard"]
        assert failed and match in failed[0].detail
        assert outcome.allowed is False

    def test_refusal_message_lists_every_failure(self, tmp_path):
        outcome = self.run_gate(
            tmp_path,
            authorization=lambda protocol: valid_authorization(
                protocol, producing_commit="0" * 40
            ),
            report=tmp_path / "absent.json",
        )
        with pytest.raises(FinalEvaluationRefused) as error:
            outcome.raise_for_refusal()
        message = str(error.value)
        assert "producing_commit" in message
        assert "leakage_guard" in message


class TestHistoricalArtifactPreservation:
    def test_missing_historical_report_fails_closed(self, tmp_path):
        check = historical_artifact_state(tmp_path / "absent.json")
        assert check.passed is False

    def test_altered_guard_identity_fails_closed(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text(json.dumps({"guard_id": "argus-leakage-guard-v2"}), encoding="utf-8")
        check = historical_artifact_state(path)
        assert check.passed is False
        assert "original guard identity" in check.detail

    def test_real_historical_artifact_is_preserved(self):
        check = historical_artifact_state(
            PROJECT_ROOT / "data/splits/mimii_due_pump_primary_v1.leakage.json"
        )
        assert check.passed is True


class TestProtocolBinding:
    def test_digest_changes_when_protocol_edits(self, tmp_path):
        path = tmp_path / "protocol.md"
        write_protocol(path, "first\n")
        first = protocol_digest(PROJECT_ROOT, path)
        path.write_text("second\n", encoding="utf-8")
        assert protocol_digest(PROJECT_ROOT, path) != first

    def test_missing_protocol_is_refused(self, tmp_path):
        with pytest.raises(FinalEvaluationRefused, match="missing"):
            protocol_digest(PROJECT_ROOT, tmp_path / "absent.md")

    def test_reviewed_protocol_exists_in_repository(self):
        path = PROJECT_ROOT / "docs/final_evaluation_protocol.md"
        assert path.is_file()
        digest = protocol_digest(PROJECT_ROOT, path)
        assert len(digest) == 64
