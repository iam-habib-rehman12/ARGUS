"""Fail-closed review of DEMAND noise candidate admission prerequisites."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import tomllib
from typing import Any


CHANNEL_RE = re.compile(r"^ch([0-9]{2})\.wav$", re.IGNORECASE)
REVIEW_FIELDS = (
    "licence_conflict_resolved",
    "source_use_authorized_by_supervisor",
    "semantic_audio_review_complete",
    "recording_session_lineage_verified",
    "cross_dataset_evaluation_overlap_cleared",
)


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def review_demand_noise_admission(config_path: Path, root: Path) -> dict[str, Any]:
    """Verify pinned inputs and report whether the human admission gates pass.

    This function never opens waveform files or admits/assigns any candidate.
    """
    root = root.resolve()
    config_path = config_path.resolve()
    config_path.relative_to(root)
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if config.get("schema_version") != 1 or config.get("config_id") != "demand-noise-admission-review-v1":
        raise ValueError("unexpected admission review configuration")
    scope = config.get("scope", {})
    if any(scope.get(key) is not False for key in (
        "assign_augmentation_role", "admit_audio", "select_channel", "mix_channels",
        "augment_audio", "train_model", "fit_threshold", "calculate_metrics",
        "access_target_or_final_roles", "authorize_redistribution",
    )):
        raise ValueError("admission review cannot enable data/model operations")

    input_specs = (
        ("candidate_csv", "candidate_csv_sha256"),
        ("candidate_receipt", "candidate_receipt_sha256"),
        ("source_receipt", "source_receipt_sha256"),
    )
    inputs: dict[str, dict[str, str]] = {}
    for path_key, hash_key in input_specs:
        path = _inside(root, str(config[path_key]))
        actual = _sha256(path)
        if actual != config[hash_key]:
            raise ValueError(f"pinned identity mismatch: {path_key}")
        inputs[path_key] = {"path": str(path.relative_to(root)), "sha256": actual}

    candidate_receipt = json.loads(_inside(root, str(config["candidate_receipt"])).read_text(encoding="utf-8"))
    source_receipt = json.loads(_inside(root, str(config["source_receipt"])).read_text(encoding="utf-8"))
    if candidate_receipt.get("run_status") != "accepted_committed_builder_rerun":
        raise ValueError("Day 28 candidate receipt is not accepted")
    if candidate_receipt.get("overall_status") != "pass":
        raise ValueError("Day 28 candidate audit did not pass")

    groups: dict[str, dict[str, Any]] = {}
    rows_seen = 0
    with _inside(root, str(config["candidate_csv"])).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"archive_name", "archive_sha256", "archive_member_path", "integrity_status", "decode_status", "candidate_status", "admitted_for_augmentation"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("candidate CSV schema is incomplete")
        for row in reader:
            rows_seen += 1
            archive = row["archive_name"]
            channel_match = CHANNEL_RE.fullmatch(Path(row["archive_member_path"]).name)
            if channel_match is None:
                raise ValueError("candidate member does not have the reviewed chNN.wav form")
            group = groups.setdefault(archive, {"archive_sha256": row["archive_sha256"], "channels": [], "all_verified_readable": True})
            if group["archive_sha256"] != row["archive_sha256"]:
                raise ValueError("one archive name maps to multiple archive identities")
            group["channels"].append(int(channel_match.group(1)))
            group["all_verified_readable"] = bool(group["all_verified_readable"]) and row["integrity_status"] == "verified" and row["decode_status"] == "ok"
            if row["candidate_status"] != "candidate_unreviewed" or row["admitted_for_augmentation"].lower() != "false":
                raise ValueError("candidate manifest contains an assigned or admitted file")

    if rows_seen != int(config["expected_files"]) or len(groups) != int(config["expected_archives"]):
        raise ValueError("candidate file/archive counts differ from frozen expectations")
    expected_channels = list(range(1, int(config["channels_per_archive"]) + 1))
    archive_groups = []
    for archive, group in sorted(groups.items()):
        channels = sorted(group["channels"])
        if channels != expected_channels or not group["all_verified_readable"]:
            raise ValueError(f"archive group is incomplete or unreadable: {archive}")
        archive_groups.append({
            "archive_name": archive,
            "archive_sha256": group["archive_sha256"],
            "file_count": len(channels),
            "channel_ids": channels,
            "grouping_note": "Keep all channel files under this archive together; shared session lineage remains unverified.",
        })

    official_conflict = source_receipt.get("official_evidence_discrepancies", {}).get("license_fields_agree") is False
    review = config.get("review", {})
    checks = {
        "day28_integrity_and_decode_audit_accepted": True,
        "official_license_conflict_resolved": bool(review.get("licence_conflict_resolved")) and not official_conflict,
        "supervisor_source_use_authorization_recorded": bool(review.get("source_use_authorized_by_supervisor")),
        "semantic_audio_review_complete": bool(review.get("semantic_audio_review_complete")),
        "recording_session_lineage_verified": bool(review.get("recording_session_lineage_verified")),
        "cross_dataset_evaluation_overlap_cleared": bool(review.get("cross_dataset_evaluation_overlap_cleared")),
    }
    blockers = [name for name, passed in checks.items() if not passed]
    return {
        "schema_version": 1,
        "config_id": config["config_id"],
        "decision": "withheld_pending_manual_review" if blockers else "eligible_for_separate_admission_decision",
        "admission_granted": False,
        "augmentation_authorized": False,
        "redistribution_authorized": False,
        "question": "Do the existing evidence and explicit human reviews satisfy the prerequisites to consider any DEMAND file for training-only augmentation?",
        "conclusion": "No DEMAND file is admitted. All prerequisites must pass before a separate prospective experiment decision; passing this review alone never grants admission.",
        "input_identities": inputs,
        "checks": checks,
        "blockers": blockers,
        "candidate_counts": {"files": rows_seen, "archives": len(groups), "files_per_archive": int(config["channels_per_archive"])},
        "archive_groups": archive_groups,
        "scope_guard": {key: False for key, value in scope.items() if value is False},
        "unknowns_preserved": [
            "official licence-field conflict and rights interpretation",
            "actual semantic suitability of audio for the planned machine-noise task",
            "recording-session lineage within/across archive groups",
            "whether any recording overlaps any pump evaluation source",
            "any final SNR/channel/mixing policy",
        ],
    }
