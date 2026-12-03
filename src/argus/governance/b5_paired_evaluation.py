"""Run one scoped descriptive evaluation of the completed real B5 fit."""

from collections import Counter
from pathlib import Path
import os
import re
import subprocess

from argus.evaluation.matched_reference_grid import ARMS, CONDITIONS, ENDPOINTS, SEEDS, SECTIONS
from argus.features.logmel import load_feature_spec
from argus.governance import b5_paired_fit_launch as fit
from argus.governance import b5_training_noise_verification as noise
from argus.governance.b5_input_admission import PROJECT_ROOT, _canonical
from argus.governance.b5_waveform_verification import Artifact, MAX_WAV_BYTES, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import (
    _object, _pinned_object, inspect_closed_admission, load_admitted_packages,
)
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE, _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.matched_reference_b5 import load_matched_reference_contract
from argus.models.matched_reference_fit_runner import SELECTION_ROLE, _digest, _validate_panel
from argus.models.matched_reference_frozen_selection import score_frozen_selection


SCOPE_ID = "b5-paired-evaluation-v1"
DESTINATION = "outputs/b5_paired_evaluation_v1"
APPROVAL_PATH = "docs/audits/b5_paired_evaluation_v1/approval.json"
LAUNCH_SCRIPT = "scripts/launch_b5_paired_evaluation.py"
FIT_COMMIT = "5d3deff1bd9b5cdf076904ca6ba02c25b54ab46c"
FIT_SCOPE_SHA256 = "690bc4af644fc06ba5f41f2764789f71f86a723691d27aa803d33b5ec4cc16b3"
FIT_RECEIPT = f"{fit.DESTINATION}/receipt.json"
FIT_RECEIPT_SHA256 = "6660ceb7c4e392bddbb827ba3afa3c81f2687daebc760308b7c71564064e4221"
FREEZE_DIRECTORY = f"{fit.DESTINATION}/frozen"
FREEZE_SHA256 = "d71c7efcc93166632dee7dd62b95e7798fcbb6817ebd3c6847aa130aca28a1e0"


class EvaluationFailed(ValueError):
    def __init__(self, receipt: dict):
        self.receipt = receipt
        super().__init__("B5 evaluation stopped after reserving its attempt")


def inspect_launch(root: Path, *, require_committed: bool = False) -> dict:
    """Describe the exact scope using source pins without reopening private inputs."""
    plan = noise.inspect_scope(root, require_committed=require_committed)
    paired = plan["scope"]["paired_comparison_plan"]
    recipe = paired["recipe"]
    machine = _pinned_object(_source_bytes(root, noise.MACHINE_CLOSURE), noise.MACHINE_CLOSURE_SHA256,
                             "Machine verification closure")
    selection_count = machine["initial_outcome"]["verified_machine_parents_by_role"][SELECTION_ROLE]
    if (recipe["paired_seeds"] != list(SEEDS) or recipe["evaluation_conditions"] != list(CONDITIONS)
            or recipe["retained_scoring_rule"] != "mean:none" or paired["sections"] != list(SECTIONS)
            or paired["co_primary_metrics"] != list(ENDPOINTS)):
        raise ValueError("Frozen evaluation recipe differs from the adopted descriptive plan")
    reviewed_fit = _object(fit._committed(root, FIT_COMMIT, fit.APPROVAL_PATH))
    if reviewed_fit["scope_id"] != fit.SCOPE_ID or reviewed_fit["scope_sha256"] != FIT_SCOPE_SHA256:
        raise ValueError("Producing fit approval differs from the frozen run binding")
    sources = {path: _digest(_source_bytes(root, path)) for path in (fit.PREFLIGHT_PATH, LAUNCH_SCRIPT)}
    if require_committed:
        subprocess.run(["git", "merge-base", "--is-ancestor", FIT_COMMIT, plan["producing_commit"]],
                       cwd=root, check=True, capture_output=True)
        if any(_digest(fit._committed(root, plan["producing_commit"], path)) != digest
               for path, digest in sources.items()):
            raise ValueError("Evaluation source differs from the producing commit")
    evaluation_archives = len(inspect_closed_admission(root).archive_roles.evaluation_archive_sha256s)
    scope = {
        "scope_id": SCOPE_ID, "maximum_attempts": 1, "destination": DESTINATION,
        "source_sha256": sources, "paired_plan_sha256": plan["scope_sha256"],
        "fit_receipt": {"path": FIT_RECEIPT, "sha256": FIT_RECEIPT_SHA256, "producing_commit": FIT_COMMIT,
                        "fit_scope_sha256": FIT_SCOPE_SHA256},
        "freeze": {"directory": FREEZE_DIRECTORY, "sha256": FREEZE_SHA256, "required_states": len(SEEDS) * len(ARMS)},
        "admitted_artifacts": plan["scope"]["artifact_read_order"],
        "maximum_opens_per_artifact_or_audio_parent": 1,
        "audio_open_budget": {SELECTION_ROLE: selection_count, EVAL_NOISE_ROLE: evaluation_archives * 16,
                              TRAIN_NOISE_ROLE: 0, **dict.fromkeys(fit.FIT_OPERATIONS, 0)},
        "reserved_archive_groups": evaluation_archives,
        "reserved_audio_access": "only_eligible_parents_drawn_by_pinned_seed_condition_parent_key",
        "paired_seeds": list(SEEDS), "arms": list(ARMS), "conditions": list(CONDITIONS), "sections": list(SECTIONS),
        "metric_cells": len(SEEDS) * len(ARMS) * len(CONDITIONS) * len(SECTIONS),
        "endpoints": list(ENDPOINTS), "interpretation": "fixed_source_development_panel_descriptive",
    }
    return {"scope": scope, "scope_sha256": _digest(_canonical(scope).encode()),
            "producing_commit": plan["producing_commit"], "working_tree_clean": plan["working_tree_clean"]}


def _verify_approval(root: Path, review: dict) -> None:
    raw = _source_bytes(root, APPROVAL_PATH)
    if raw.replace(b"\r\n", b"\n") != fit._committed(root, review["producing_commit"], APPROVAL_PATH):
        raise ValueError("Evaluation approval must be tracked in the producing commit")
    approval = _object(raw)
    fields = {"scope_id", "scope_sha256", "reviewed_commit", "approved_by", "decision_date", "exact_decision"}
    if (approval.keys() != fields or approval["scope_id"] != SCOPE_ID
            or approval["scope_sha256"] != review["scope_sha256"]
            or any(type(approval[key]) is not str or not approval[key].strip() for key in fields)
            or not re.fullmatch(r"[0-9a-f]{40}", approval["reviewed_commit"])):
        raise ValueError("Approval must bind the exact evaluation scope and reviewed commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", approval["reviewed_commit"], review["producing_commit"]],
                   cwd=root, check=True, capture_output=True)
    for path, digest in review["scope"]["source_sha256"].items():
        if _digest(fit._committed(root, approval["reviewed_commit"], path)) != digest:
            raise ValueError("Evaluation source differs from the reviewed commit")


def _read_fit_receipt(root: Path, scope: dict) -> dict:
    pin = scope["fit_receipt"]
    payload = _read_once(root / pin["path"], 64 * 1024, lambda: None)
    receipt = _pinned_object(payload, pin["sha256"], "Completed fit receipt")
    binding = receipt["binding"]
    if (receipt["status"] != "FROZEN" or receipt["attempts_spent"] != 1
            or receipt["states"] != scope["freeze"]["required_states"] or receipt["freeze_sha256"] != scope["freeze"]["sha256"]
            or binding["scope_id"] != fit.SCOPE_ID or binding["scope_sha256"] != pin["fit_scope_sha256"]
            or binding["producing_commit"] != pin["producing_commit"] or binding["input_kind"] != "admitted_source_development"
            or set(receipt["opened"]) != {"admitted_artifacts", *fit.FIT_OPERATIONS, TRAIN_NOISE_ROLE}):
        raise ValueError("Evaluation requires a completed fit under the expected source-only scope")
    return receipt


def _publish(directory: Path, filename: str, payload: dict) -> str:
    raw = _canonical(payload).encode()
    prepared = directory / f"{filename}.prepared"
    _write_exclusive(prepared, raw)
    os.link(prepared, directory / filename)
    prepared.unlink()
    return _digest(raw)


def _score_once(root: Path, review: dict, fit_receipt: dict, admission, contract, feature_spec) -> dict:
    scope = review["scope"]
    destination = root / DESTINATION
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    attempt = {"scope_id": SCOPE_ID, "scope_sha256": review["scope_sha256"], "attempts_spent": 1,
               "producing_commit": review["producing_commit"], "freeze_sha256": fit_receipt["freeze_sha256"]}
    budget = {"admitted_artifacts": len(scope["admitted_artifacts"]), **scope["audio_open_budget"]}
    opened = Counter(dict.fromkeys(budget, 0))
    seen = set()
    stage = "debit"

    def read(path, limit, group):
        if path in seen or opened[group] >= budget[group]:
            raise ValueError("Evaluation input is repeated or outside its open budget")
        seen.add(path)

        def account():
            opened[group] += 1

        return _read_once(path, limit, account)

    try:
        _write_exclusive(destination / "attempt.json", _canonical(attempt).encode())
        stage = "admitted_artifacts"
        buffers = {}
        for data in scope["admitted_artifacts"]:
            artifact = Artifact(**data)
            raw = read(root / artifact.relative_path, artifact.maximum_bytes, "admitted_artifacts")
            if _digest(raw) != artifact.sha256:
                raise ValueError("Admitted evaluation artifact digest differs")
            buffers[artifact.buffer_key] = raw
        packages = load_admitted_packages(admission, **buffers)
        stage = "validate_evaluation_catalog"
        cohorts, _ = _validate_panel(contract, packages)
        selection = cohorts[SELECTION_ROLE]
        reserved = [parent for parent in packages.noise_parents if parent.pool_role == EVAL_NOISE_ROLE]
        expected_archives = set(admission.archive_roles.evaluation_archive_sha256s)
        if (len(selection) != budget[SELECTION_ROLE] or len(reserved) > budget[EVAL_NOISE_ROLE]
                or {parent.archive_sha256 for parent in reserved} != expected_archives
                or len(expected_archives) != scope["reserved_archive_groups"]):
            raise ValueError("Selection panel or reserved archive groups differ from the evaluation scope")
        selection_paths = {}
        for parent in selection:
            path = root / _relative(parent.repository_relative_path, raw_audio=True)
            if not path.is_relative_to(root / admission.machine_paths.raw_root_relative_path):
                raise ValueError("Selection path falls outside the admitted machine raw root")
            selection_paths[parent] = path
        noise_paths = {}
        for parent in reserved:
            if parent.eligible:
                relative = _relative(parent.repository_relative_path, raw_audio=True)
                if not relative.startswith(noise.NOISE_ROOT + "/") or parent.byte_count > noise.MAX_WAV_BYTES:
                    raise ValueError("Reserved noise path or size falls outside the evaluation scope")
                noise_paths[parent] = root / relative
        stage = "verify_freeze_and_score"
        result = score_frozen_selection(contract, feature_spec, packages,
            freeze_directory=root / scope["freeze"]["directory"], freeze_sha256=fit_receipt["freeze_sha256"],
            expected_binding=fit_receipt["binding"],
            read_selection=lambda parent: read(selection_paths[parent], MAX_WAV_BYTES, SELECTION_ROLE),
            read_reserved_noise=lambda parent: read(noise_paths[parent], parent.byte_count, EVAL_NOISE_ROLE))
        stage = "verify_report"
        summary = result["summary"]
        if (opened[SELECTION_ROLE] != budget[SELECTION_ROLE] or not opened[EVAL_NOISE_ROLE]
                or len(summary["metric_cells"]) != scope["metric_cells"]
                or len(result["recording_scores"]) != len(selection) * len(SEEDS) * len(ARMS) * len(CONDITIONS)):
            raise ValueError("Evaluation did not produce the complete approved report")
        stage = "publish_report"
        receipt = {**attempt, "status": "COMPLETED", "opened": dict(opened),
                   "metric_cells": len(summary["metric_cells"]), "recording_scores": len(result["recording_scores"]),
                   "report_sha256": _publish(destination, "report.json", {**attempt, "opened": dict(opened), **result})}
        _publish(destination, "receipt.json", receipt)
        return receipt
    except Exception as error:
        receipt = {**attempt, "status": "FAILED_ATTEMPT_SPENT", "opened": dict(opened), "failure_stage": stage,
                   "error_type": type(error).__name__}
        try:
            _write_exclusive(destination / "failure.json", _canonical(receipt).encode())
        except OSError:
            pass
        raise EvaluationFailed(receipt) from None


def execute_approved(root: Path) -> dict:
    if root != PROJECT_ROOT:
        raise ValueError("Real B5 evaluation requires the original project root")
    _unredirected(root)
    if not (root / APPROVAL_PATH).is_file():
        raise PermissionError("Real B5 evaluation requires a committed approval for the exact launch scope")
    review = inspect_launch(root, require_committed=True)
    _verify_approval(root, review)
    receipt = _read_fit_receipt(root, review["scope"])
    admission = inspect_closed_admission(root)
    contract = load_matched_reference_contract(root / fit.CONTRACT_PATH, root)
    features = load_feature_spec(root / fit.FEATURE_PATH, root)
    return _score_once(root, review, receipt, admission, contract, features)
