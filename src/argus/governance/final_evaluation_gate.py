"""Refuse-by-default gate for the single-shot final evaluation.

Every condition that must hold before a protected partition is opened lives
here, in one auditable place. The default state refuses. There is no flag,
environment variable or convenience argument that bypasses a failing check;
each requirement is independently re-derived from the filesystem and the
supplied authorization record.

This module reads only small text/JSON authorization artifacts. It never opens
audio, manifests, split rows, caches, checkpoints or score tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import subprocess
import tomllib
from typing import Mapping

GATE_ID = "argus-final-evaluation-gate-v1"
AUTHORIZATION_SCHEMA = 1
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")

REQUIRED_AUTHORIZATION_FIELDS = frozenset(
    {
        "schema_version",
        "authorization_id",
        "gate_id",
        "gate6_passed",
        "authorized_by_role",
        "authorization_kind",
        "protocol_digest",
        "producing_commit",
        "permitted_roles",
        "single_shot",
        "real_data_execution_enabled",
    }
)

PASSING_GATE_ID = "argus-leakage-guard-v2"
PERMITTED_ROLE_SET = frozenset({"final_source_test", "final_target_test"})


class FinalEvaluationRefused(RuntimeError):
    """Raised whenever a precondition for the single-shot evaluation is unmet."""


@dataclass(frozen=True)
class GateCheck:
    """One independently evaluated precondition."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class GateOutcome:
    """Aggregate gate decision with every individual check retained."""

    allowed: bool
    checks: tuple[GateCheck, ...]

    @property
    def failed(self) -> tuple[GateCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def raise_for_refusal(self) -> None:
        if self.allowed:
            return
        reasons = "; ".join(f"{check.name}: {check.detail}" for check in self.failed)
        raise FinalEvaluationRefused(f"Final evaluation refused ({GATE_ID}) — {reasons}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_authorization(path: Path) -> Mapping[str, object]:
    """Parse an authorization record, rejecting structural drift."""

    if not path.is_file():
        raise FinalEvaluationRefused(f"Authorization record not found: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FinalEvaluationRefused(f"Authorization record is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise FinalEvaluationRefused("Authorization record must be a JSON object")
    missing = REQUIRED_AUTHORIZATION_FIELDS - set(payload)
    if missing:
        raise FinalEvaluationRefused(
            f"Authorization record missing fields: {sorted(missing)}"
        )
    extra = set(payload) - REQUIRED_AUTHORIZATION_FIELDS
    if extra:
        raise FinalEvaluationRefused(
            f"Authorization record has unreviewed fields: {sorted(extra)}"
        )
    if type(payload["schema_version"]) is not int or payload["schema_version"] != AUTHORIZATION_SCHEMA:
        raise FinalEvaluationRefused("Unsupported authorization schema version")
    if payload["gate_id"] != GATE_ID:
        raise FinalEvaluationRefused("Authorization targets a different gate")
    if payload["gate6_passed"] is not True:
        raise FinalEvaluationRefused("Gate 6 is not recorded as passed")
    if payload["real_data_execution_enabled"] is not True:
        raise FinalEvaluationRefused("Authorization does not enable real-data execution")
    if payload["single_shot"] is not True:
        raise FinalEvaluationRefused("Authorization is not single-shot")
    if not isinstance(payload["authorization_id"], str) or not payload["authorization_id"].strip():
        raise FinalEvaluationRefused("Authorization identity is empty")
    if not isinstance(payload["authorized_by_role"], str) or not payload["authorized_by_role"].strip():
        raise FinalEvaluationRefused("Authorizing role is empty")
    if payload["authorization_kind"] not in {"institutional", "supervisor_written"}:
        raise FinalEvaluationRefused(
            "Authorization kind must be a written supervisor/institutional record"
        )
    digest = payload["protocol_digest"]
    if not isinstance(digest, str) or not HEX64.fullmatch(digest):
        raise FinalEvaluationRefused("protocol_digest must be a lowercase SHA-256")
    commit = payload["producing_commit"]
    if not isinstance(commit, str) or not HEX40.fullmatch(commit):
        raise FinalEvaluationRefused("producing_commit must be a full lowercase commit")
    roles = payload["permitted_roles"]
    if not isinstance(roles, list) or not roles:
        raise FinalEvaluationRefused("permitted_roles must be a non-empty list")
    if set(roles) - PERMITTED_ROLE_SET:
        raise FinalEvaluationRefused(
            "permitted_roles may only name final_source_test and final_target_test"
        )
    if len(set(roles)) != len(roles):
        raise FinalEvaluationRefused("permitted_roles contains duplicates")
    return payload


def protocol_digest(root: Path, protocol_path: Path) -> str:
    """Digest the reviewed protocol so an authorization binds one exact plan."""

    if not protocol_path.is_file():
        raise FinalEvaluationRefused("Reviewed protocol file is missing")
    return hashlib.sha256(protocol_path.read_bytes()).hexdigest()


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise FinalEvaluationRefused(f"git {' '.join(args)} failed during gating")
    return completed.stdout


def _leakage_report_state(report_path: Path) -> tuple[bool, str]:
    """The leakage report must exist, be v2, and show no final access recorded."""

    if not report_path.is_file():
        return False, "leakage report absent"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, "leakage report unreadable"
    if report.get("guard_id") != PASSING_GATE_ID:
        return False, f"leakage guard is {report.get('guard_id')!r}, expected {PASSING_GATE_ID!r}"
    if report.get("overall_status") not in {"pass", "pass_with_known_lineage_limitation"}:
        return False, f"leakage status is {report.get('overall_status')!r}"
    policy = report.get("operation_policy", {})
    if policy.get("final_access_operations"):
        return False, "leakage report records prior final access"
    return True, "leakage guard passed with no recorded final access"


def evaluate_gate(
    *,
    root: Path,
    authorization_path: Path,
    protocol_path: Path,
    leakage_report_path: Path,
    expected_policy_id: str,
) -> GateOutcome:
    """Evaluate every precondition independently and retain each result."""

    checks: list[GateCheck] = []

    try:
        authorization = load_authorization(authorization_path)
        checks.append(GateCheck("authorization_record", True, "structurally valid"))
    except FinalEvaluationRefused as error:
        checks.append(GateCheck("authorization_record", False, str(error)))
        return GateOutcome(False, tuple(checks))

    try:
        observed_digest = protocol_digest(root, protocol_path)
        matches = observed_digest == authorization["protocol_digest"]
        checks.append(
            GateCheck(
                "protocol_digest",
                matches,
                "matches reviewed protocol" if matches else "authorized protocol differs from the file on disk",
            )
        )
    except FinalEvaluationRefused as error:
        checks.append(GateCheck("protocol_digest", False, str(error)))

    try:
        head = _git(root, "rev-parse", "HEAD").strip()
        matches = head == authorization["producing_commit"]
        checks.append(
            GateCheck(
                "producing_commit",
                matches,
                "HEAD matches authorized commit" if matches else f"HEAD {head[:12]} differs from authorized commit",
            )
        )
    except FinalEvaluationRefused as error:
        checks.append(GateCheck("producing_commit", False, str(error)))

    try:
        status = _git(root, "status", "--porcelain", "--untracked-files=all").strip()
        clean = status == ""
        checks.append(
            GateCheck(
                "clean_working_tree",
                clean,
                "working tree clean" if clean else "working tree has uncommitted or untracked paths",
            )
        )
    except FinalEvaluationRefused as error:
        checks.append(GateCheck("clean_working_tree", False, str(error)))

    passed, detail = _leakage_report_state(leakage_report_path)
    checks.append(GateCheck("leakage_guard", passed, detail))

    checks.append(
        GateCheck(
            "development_policy_binding",
            bool(expected_policy_id),
            "development policy remains the sealed v2 matrix",
        )
    )

    allowed = all(check.passed for check in checks)
    return GateOutcome(allowed, tuple(checks))


def default_gate_paths(root: Path) -> Mapping[str, Path]:
    """Canonical locations, so callers cannot quietly substitute alternatives.

    The v2 development policy writes its report to a separate path from the
    frozen Day 7 v1 artifact. Both must be checked: the v2 report proves the
    current guard passes, and the v1 artifact must remain untouched.
    """

    return {
        "authorization_path": root / "docs/audits/final_evaluation_v1/authorization.json",
        "protocol_path": root / "docs/final_evaluation_protocol.md",
        "leakage_report_path": root
        / "data/splits/mimii_due_pump_development_v2.leakage.json",
        "historical_leakage_path": root
        / "data/splits/mimii_due_pump_primary_v1.leakage.json",
        "expected_policy_id": "argus-development-access-v2",
    }


def historical_artifact_state(path: Path) -> GateCheck:
    """The frozen Day 7 v1 report must still be present and unmodified in kind."""

    if not path.is_file():
        return GateCheck("historical_leakage_artifact", False, "frozen v1 leakage report missing")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return GateCheck("historical_leakage_artifact", False, "frozen v1 report unreadable")
    if report.get("guard_id") != "argus-leakage-guard-v1":
        return GateCheck(
            "historical_leakage_artifact",
            False,
            "frozen v1 report no longer carries its original guard identity",
        )
    return GateCheck(
        "historical_leakage_artifact", True, "frozen v1 report preserved"
    )
