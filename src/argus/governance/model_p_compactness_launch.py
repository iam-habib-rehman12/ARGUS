"""Review and authorize one scoped clean Model P fit and comparison."""

from collections import Counter
from pathlib import Path
import re
import subprocess
import tomllib

from argus.features.logmel import load_feature_spec
from argus.governance import b5_paired_evaluation as b5, b5_paired_fit_launch as fit, b5_training_noise_verification as noise
from argus.governance.b5_input_admission import PROJECT_ROOT, _canonical
from argus.governance.b5_waveform_verification import Artifact, MAX_WAV_BYTES, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import (
    _object, _pinned_object, inspect_closed_admission, load_admitted_packages,
)
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE, _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.matched_reference_b5 import load_matched_reference_contract
from argus.models.matched_reference_fit_runner import FIT_OPERATIONS, PAIRED_SEEDS, SELECTION_ROLE, _digest, _validate_panel
from argus.models.model_p_compactness_run import read_control_state, run_compactness_ablation


SCOPE_ID = "model-p-compactness-clean-launch-v1"
DESTINATION = "outputs/model_p_compactness_clean_v1"
PROPOSAL = "configs/experiments/model_p_compactness_source_v1.toml"
LAUNCH_SCRIPT = "scripts/launch_model_p_compactness.py"
APPROVAL_PATH = "docs/audits/model_p_compactness_clean_launch_v1/approval.json"
CONTROL_SCORE_RECEIPT = "outputs/b5_paired_evaluation_v1/receipt.json"
CONTROL_SCORE_RECEIPT_SHA256 = "fce327c3c0b92d44381f369cc81ceaea3a71c1e147c0b55bfc0aa48a08bbe0f7"


class ModelPAttemptFailed(ValueError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__("Model P attempt was stopped")


def inspect_launch(root: Path, *, require_committed=False):
    """Render exact source and input pins without opening runtime inputs."""
    inherited = b5.inspect_launch(root, require_committed=require_committed)
    base = inherited["scope"]
    raw = _source_bytes(root, PROPOSAL)
    proposal = tomllib.loads(raw.decode())
    comparison, policy = proposal["comparison"], proposal["scope"]
    rule = proposal["proposed_selection_rule"]
    if (policy["data_execution_enabled"] is not False or policy["maximum_real_attempts_authorized"] != 0
            or (policy["fit_role"], policy["calibration_role"], policy["selection_role"]) != (*FIT_OPERATIONS, SELECTION_ROLE)
            or comparison["treatment_weight"] != 0.05 or comparison["control_weight"] != 0.0
            or comparison["training_augmentation"] != "none" or comparison["sampler"] != "ordinary_seeded_shuffle"
            or comparison["center_initialization_seed"] != "paired_model_seed_in_separate_cpu_generator"
            or comparison["normalize_embeddings_for_center_loss"] is not True
            or comparison["seeds"] != list(PAIRED_SEEDS) or comparison["epochs"] != 12
            or proposal["evaluation"]["condition"] != "clean" or proposal["evaluation"]["aggregation"] != "mean"
            or proposal["evaluation"]["score_standardization"] != "none"
            or rule["status"] != "pending_project_review"):
        raise ValueError("Model P scope differs from the single clean compactness proposal")
    sources = {path: _digest(_source_bytes(root, path)) for path in (fit.PREFLIGHT_PATH, LAUNCH_SCRIPT, PROPOSAL)}
    if require_committed and any(
        _digest(fit._committed(root, inherited["producing_commit"], path)) != digest for path, digest in sources.items()
    ):
        raise ValueError("Model P launch sources differ from the producing commit")
    for key, (path, digest) in proposal["bindings"].items():
        if key not in {"control_freeze", "control_scores"} and _digest(_source_bytes(root, path)) != digest:
            raise ValueError(f"Model P source binding differs: {key}")
    decision_path, decision_sha = proposal["bindings"]["sequencing_decision"]
    decision = _pinned_object(_source_bytes(root, decision_path), decision_sha, "Reported sequencing decision")
    if decision["approved_sequence_as_reported"] != {
        "source_only_model_p_ablations_before_gate6": 1, "first_target_evaluation_stage": "PSD-G6",
        "protected_split_policy": "retain_existing_assignments",
    }:
        raise ValueError("Reported sequencing decision differs")
    if proposal["bindings"]["control_freeze"] != [base["freeze"]["directory"] + "/freeze.json", base["freeze"]["sha256"]]:
        raise ValueError("Proposed B5 freeze differs from completed fit binding")
    machine = _pinned_object(_source_bytes(root, noise.MACHINE_CLOSURE), noise.MACHINE_CLOSURE_SHA256,
                             "Closed machine waveform verification")
    counts = machine["initial_outcome"]["verified_machine_parents_by_role"]
    if set(counts) != {*FIT_OPERATIONS, SELECTION_ROLE}:
        raise ValueError("Machine verification counts differ from the scope")
    scope = {"scope_id": SCOPE_ID, "destination": DESTINATION, "maximum_attempts": 1,
             "maximum_content_opens_per_artifact_or_parent": 1, "source_sha256": sources,
             "proposal_bindings": proposal["bindings"], "admitted_artifacts": base["admitted_artifacts"],
             "fit_receipt": base["fit_receipt"], "freeze": base["freeze"],
             "control_score_receipt": [CONTROL_SCORE_RECEIPT, CONTROL_SCORE_RECEIPT_SHA256],
             "audio_open_budget": {**counts, **dict.fromkeys((TRAIN_NOISE_ROLE, EVAL_NOISE_ROLE, *policy["protected_roles"]), 0)},
             "selection_opens_after": "all_three_treatment_states_and_thresholds_frozen_and_restored",
             "comparison": comparison, "evaluation": proposal["evaluation"],
             "advancement_rule_to_approve": {key: value for key, value in rule.items() if key != "status"},
             "new_treatment_fits": len(PAIRED_SEEDS), "metric_cells": 18, "recording_scores": counts[SELECTION_ROLE] * 6}
    return {"scope": scope, "scope_sha256": _digest(_canonical(scope).encode()),
            "producing_commit": inherited["producing_commit"], "working_tree_clean": inherited["working_tree_clean"]}


def _verify_approval(root, review):
    raw = _source_bytes(root, APPROVAL_PATH)
    if raw.replace(b"\r\n", b"\n") != fit._committed(root, review["producing_commit"], APPROVAL_PATH):
        raise ValueError("Model P approval must be tracked in the producing commit")
    approval = _object(raw)
    fields = {"scope_id", "scope_sha256", "reviewed_commit", "approved_by", "decision_date", "exact_decision"}
    if (approval.keys() != fields | {"recipe_and_advancement_rule_accepted"} or approval["scope_id"] != SCOPE_ID
            or approval["scope_sha256"] != review["scope_sha256"] or approval["recipe_and_advancement_rule_accepted"] is not True
            or any(type(approval[key]) is not str or not approval[key].strip() for key in fields)
            or not re.fullmatch(r"[0-9a-f]{40}", approval["reviewed_commit"])):
        raise ValueError("Approval must bind the exact scope, recipe and advancement rule")
    subprocess.run(["git", "merge-base", "--is-ancestor", approval["reviewed_commit"], review["producing_commit"]],
                   cwd=root, check=True, capture_output=True)
    for path, digest in review["scope"]["source_sha256"].items():
        if _digest(fit._committed(root, approval["reviewed_commit"], path)) != digest:
            raise ValueError("Model P source differs from the reviewed commit")


def _read_archived_controls(root, scope, contract):
    def pinned(binding, capacity):
        name, digest = binding
        return _pinned_object(_read_once(root / name, capacity, lambda: None), digest, name)

    fit_receipt = b5._read_fit_receipt(root, scope)
    frozen = pinned(scope["proposal_bindings"]["control_freeze"], 256 * 1024)
    score_receipt = pinned(scope["control_score_receipt"], 64 * 1024)
    score_binding = scope["proposal_bindings"]["control_scores"]
    if (frozen["status"] != "FROZEN" or frozen["binding"] != fit_receipt["binding"]
            or score_receipt["status"] != "COMPLETED" or score_receipt["freeze_sha256"] != fit_receipt["freeze_sha256"]
            or score_receipt["report_sha256"] != score_binding[1]):
        raise ValueError("B5 saved fit and scoring receipts do not match")
    rows = pinned(score_binding, 16 * 1024 * 1024)
    if rows["freeze_sha256"] != fit_receipt["freeze_sha256"]:
        raise ValueError("B5 archived score report belongs to another freeze")
    directory = root / scope["freeze"]["directory"]
    records = [state for state in frozen["states"] if state["arm"] == "control"]
    if [state["seed"] for state in records] != list(PAIRED_SEEDS):
        raise ValueError("Archived fit lacks the exact clean B5 controls")
    return frozen, {state["seed"]: read_control_state(contract, directory, state, state["seed"]) for state in records}, rows


def _run_once(root, review, admission, contract, features, archived):
    scope = review["scope"]
    destination = root / scope["destination"]
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    attempt = {"scope_id": SCOPE_ID, "scope_sha256": review["scope_sha256"], "attempts_spent": 1,
               "producing_commit": review["producing_commit"], "control_freeze_sha256": scope["freeze"]["sha256"]}
    budget = {"admitted_artifacts": len(scope["admitted_artifacts"]), **scope["audio_open_budget"]}
    opened = Counter(dict.fromkeys(budget, 0))
    seen = set()
    stage = "debit"

    def read(path, limit, role):
        if path in seen or opened[role] >= budget[role]:
            raise ValueError("Model P input was repeated or exceeded its reviewed budget")
        seen.add(path)

        def account():
            opened[role] += 1

        return _read_once(path, limit, account)

    try:
        _write_exclusive(destination / "attempt.json", _canonical(attempt).encode())
        stage = "admitted_artifacts"
        buffers = {}
        for entry in scope["admitted_artifacts"]:
            artifact = Artifact(**entry)
            raw = read(root / artifact.relative_path, artifact.maximum_bytes, "admitted_artifacts")
            if _digest(raw) != artifact.sha256:
                raise ValueError("Admitted artifact digest differs")
            buffers[artifact.buffer_key] = raw
        packages = load_admitted_packages(admission, **buffers)
        stage = "validate_machine_catalog"
        cohorts, _ = _validate_panel(contract, packages)
        if any(len(members) != budget[role] for role, members in cohorts.items()):
            raise ValueError("Clean panel counts differ from the exact review")
        paths = {}
        for members in cohorts.values():
            for parent in members:
                path = root / _relative(parent.repository_relative_path, raw_audio=True)
                if not path.is_relative_to(root / admission.machine_paths.raw_root_relative_path):
                    raise ValueError("Machine parent path falls outside the admitted raw root")
                paths[parent] = path
        stage = "verify_clean_inputs_fit_and_score"
        frozen, controls, scores = archived
        result = run_compactness_ablation(contract, features, packages, control_freeze=frozen, controls=controls,
            control_report=scores, read_machine=lambda parent: read(paths[parent], MAX_WAV_BYTES, parent.identity.split_role),
            destination=destination, weight=scope["comparison"]["treatment_weight"],
            rule=scope["advancement_rule_to_approve"], binding=attempt)
        stage = "verify_outputs"
        if (opened != Counter(budget) or len(result["recording_scores"]) != scope["recording_scores"]
                or len(result["summary"]["metric_cells"]) != scope["metric_cells"]):
            raise ValueError("Model P output or input accounting is incomplete")
        stage = "publish_report"
        receipt = {**attempt, "status": "COMPLETED", "opened": dict(opened),
                   "treatment_freeze_sha256": result["treatment_freeze_sha256"],
                   "metric_cells": scope["metric_cells"], "recording_scores": scope["recording_scores"],
                   "report_sha256": b5._publish(destination, "report.json", {**attempt, **result, "opened": dict(opened)})}
        b5._publish(destination, "receipt.json", receipt)
        return receipt
    except Exception as error:
        receipt = {**attempt, "status": "FAILED_ATTEMPT_SPENT", "failure_stage": stage,
                   "opened": dict(opened), "error_type": type(error).__name__}
        try:
            _write_exclusive(destination / "failure.json", _canonical(receipt).encode())
        except OSError:
            pass
        raise ModelPAttemptFailed(receipt) from None


def execute_approved(root: Path):
    if root != PROJECT_ROOT:
        raise ValueError("Real Model P execution requires the original project root")
    _unredirected(root)
    if not (root / APPROVAL_PATH).is_file():
        raise PermissionError("Model P requires approval of the exact scope, recipe and advancement rule")
    review = inspect_launch(root, require_committed=True)
    _verify_approval(root, review)
    if (root / DESTINATION).exists():
        raise FileExistsError("The Model P attempt destination already exists")
    contract = load_matched_reference_contract(root / fit.CONTRACT_PATH, root)
    features = load_feature_spec(root / fit.FEATURE_PATH, root)
    return _run_once(root, review, inspect_closed_admission(root), contract, features,
                     _read_archived_controls(root, review["scope"], contract))
