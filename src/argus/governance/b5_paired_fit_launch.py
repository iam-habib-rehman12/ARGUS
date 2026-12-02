"""Bind and launch one expressly approved B5 fit with train/calibration readers."""

from collections import Counter
from pathlib import Path
import re
import subprocess

from argus.evaluation.matched_reference_grid import CONDITIONS
from argus.features.logmel import load_feature_spec
from argus.governance import b5_training_noise_verification as noise
from argus.governance.b5_input_admission import PROJECT_ROOT, _canonical
from argus.governance.b5_waveform_verification import Artifact, MAX_WAV_BYTES, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import (
    _object, _pinned_object, inspect_closed_admission, load_admitted_packages,
)
from argus.governance.matched_reference_input_projection import TRAIN_NOISE_ROLE, _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.matched_reference_b5 import load_matched_reference_contract
from argus.models.matched_reference_fit_runner import (
    ARMS, FIT_OPERATIONS, PAIRED_SEEDS, RUNNER_ID, SELECTION_ROLE, _digest, _validate_panel,
    run_paired_fit, verify_paired_freeze,
)
from argus.models.matched_reference_frozen_selection import catalog_sha256, logmel_policy_sha256
from argus.models.matched_reference_preflight import CONFIG_PATH as PREFLIGHT_PATH


SCOPE_ID = "b5-paired-fit-launch-v1"
DESTINATION = "outputs/b5_paired_fit_launch_v1"
APPROVAL_PATH = "docs/audits/b5_paired_fit_launch_v1/approval.json"
LAUNCH_SCRIPT = "scripts/launch_b5_paired_fit.py"
CONTRACT_PATH = "configs/experiments/b5_matched_reference_contract_v1.toml"
FEATURE_PATH = "configs/preprocessing/mimii_due_pump_features_v1.toml"
NOISE_CLOSURE = Path(noise.APPROVAL_PATH).with_name("closure.json")
NOISE_CLOSURE_SHA = "f02ca2439c8a827b098a84e200c7d6f9cfe54f3118edd0e0c8e60704ea113fa9"


class FitLaunchFailed(ValueError):
    def __init__(self, receipt: dict):
        self.receipt = receipt
        super().__init__("B5 paired fit stopped after reserving its attempt")


def inspect_launch(root: Path, *, require_committed: bool = False) -> dict:
    """Produce an exact approval target from tracked source and closed receipts."""
    plan = noise.inspect_scope(root, require_committed=require_committed)
    machine = _pinned_object(_source_bytes(root, noise.MACHINE_CLOSURE), noise.MACHINE_CLOSURE_SHA256,
                             "Machine closure")
    training = _pinned_object(_source_bytes(root, NOISE_CLOSURE), NOISE_CLOSURE_SHA, "Training noise closure")
    machine_counts = machine["initial_outcome"]["verified_machine_parents_by_role"]
    recipe = plan["scope"]["paired_comparison_plan"]["recipe"]
    if (training["scope_sha256"] != plan["scope_sha256"] or set(machine_counts) != {*FIT_OPERATIONS, SELECTION_ROLE}
            or recipe["paired_seeds"] != list(PAIRED_SEEDS) or recipe["fixed_epochs"] != 12
            or recipe["evaluation_conditions"] != list(CONDITIONS) or recipe["retained_scoring_rule"] != "mean:none"
            or any(record["source_execution_closed"] is not True or record["initial_outcome"]["status"] != "COMPLETED"
                   or record["remaining_attempts"] != 0 for record in (machine, training))):
        raise ValueError("Closed B5 fit prerequisites differ from the adopted plan")
    sources = {path: _digest(_source_bytes(root, path)) for path in (PREFLIGHT_PATH, LAUNCH_SCRIPT)}
    if require_committed and any(
        _digest(_committed(root, plan["producing_commit"], path)) != digest for path, digest in sources.items()
    ):
        raise ValueError("Fit launch sources differ from the producing commit")
    scope = {
        "scope_id": SCOPE_ID, "runner_id": RUNNER_ID, "destination": DESTINATION, "maximum_attempts": 1,
        "source_sha256": sources, "paired_plan_sha256": plan["scope_sha256"], "seeds": list(PAIRED_SEEDS),
        "arms": list(ARMS), "epochs": 12, "required_states": len(PAIRED_SEEDS) * len(ARMS),
        "machine_lineage_sha256": machine["initial_outcome"]["result_sha256"],
        "training_noise_lineage_sha256": training["initial_outcome"]["result_sha256"],
        "admitted_artifacts": plan["scope"]["artifact_read_order"], "machine_catalog_counts": machine_counts,
        "audio_open_budget": {**{role: machine_counts[role] for role in FIT_OPERATIONS}, SELECTION_ROLE: 0,
                              TRAIN_NOISE_ROLE: training["initial_outcome"]["verified_training_noise_parents"],
                              noise.EVAL_NOISE_ROLE: 0},
        "maximum_content_opens_per_input": 1,
    }
    return {"scope": scope, "scope_sha256": _digest(_canonical(scope).encode()),
            "producing_commit": plan["producing_commit"], "working_tree_clean": plan["working_tree_clean"]}


def _committed(root: Path, commit: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, check=True, capture_output=True).stdout


def _verify_approval(root: Path, review: dict) -> None:
    raw = _source_bytes(root, APPROVAL_PATH)
    if raw.replace(b"\r\n", b"\n") != _committed(root, review["producing_commit"], APPROVAL_PATH):
        raise ValueError("Fit approval must be tracked in the producing commit")
    approval = _object(raw)
    fields = {"scope_id", "scope_sha256", "reviewed_commit", "approved_by", "decision_date", "exact_decision"}
    if (approval.keys() != fields or approval["scope_id"] != SCOPE_ID
            or approval["scope_sha256"] != review["scope_sha256"]
            or any(type(approval[key]) is not str or not approval[key].strip() for key in fields)
            or not re.fullmatch(r"[0-9a-f]{40}", approval["reviewed_commit"])):
        raise ValueError("Approval must bind the exact fit launch scope and reviewed commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", approval["reviewed_commit"], review["producing_commit"]],
                   cwd=root, check=True, capture_output=True)
    for path, digest in review["scope"]["source_sha256"].items():
        if _digest(_committed(root, approval["reviewed_commit"], path)) != digest:
            raise ValueError("Fit source differs from the reviewed commit")


def _fit_once(root: Path, review: dict, admission, contract, feature_spec) -> dict:
    scope = review["scope"]
    destination = root / DESTINATION
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    binding = {"scope_id": SCOPE_ID, "scope_sha256": review["scope_sha256"],
               "producing_commit": review["producing_commit"], "input_kind": "admitted_source_development",
               "logmel_policy_sha256": logmel_policy_sha256(feature_spec)}
    accounted = Counter()
    seen = set()
    stage = "debit"

    def read(path, limit, group):
        if path in seen:
            raise ValueError("Fit input cannot be opened twice")
        seen.add(path)

        def account():
            accounted[group] += 1

        return _read_once(path, limit, account)

    try:
        _write_exclusive(destination / "attempt.json", _canonical(binding).encode())
        stage = "admitted_artifacts"
        buffers = {}
        for data in scope["admitted_artifacts"]:
            artifact = Artifact(**data)
            raw = read(root / artifact.relative_path, artifact.maximum_bytes, "admitted_artifacts")
            if _digest(raw) != artifact.sha256:
                raise ValueError("Admitted fit artifact digest differs")
            buffers[artifact.buffer_key] = raw
        packages = load_admitted_packages(admission, **buffers)
        stage = "validate_fit_catalog"
        cohorts, training_pool = _validate_panel(contract, packages)
        if ({role: len(parents) for role, parents in cohorts.items()} != scope["machine_catalog_counts"]
                or len(training_pool) != scope["audio_open_budget"][TRAIN_NOISE_ROLE]):
            raise ValueError("Fit catalog counts differ from the closed verification receipts")
        binding["catalog_sha256"] = catalog_sha256(packages)
        machine_paths = {}
        for role in FIT_OPERATIONS:
            for parent in cohorts[role]:
                relative = _relative(parent.repository_relative_path, raw_audio=True)
                path = root / relative
                if not path.is_relative_to(root / admission.machine_paths.raw_root_relative_path):
                    raise ValueError("Fit machine path falls outside the admitted raw root")
                machine_paths[parent] = path
        noise_paths = {}
        for parent in training_pool:
            relative = _relative(parent.repository_relative_path, raw_audio=True)
            if not relative.startswith(noise.NOISE_ROOT + "/") or parent.byte_count > noise.MAX_WAV_BYTES:
                raise ValueError("Training noise path or size falls outside the fit scope")
            noise_paths[parent] = root / relative
        stage = "fit_and_freeze"
        freeze = run_paired_fit(contract, feature_spec, packages, destination=destination / "frozen", binding=binding,
            read_machine=lambda parent: read(machine_paths[parent], MAX_WAV_BYTES, parent.identity.split_role),
            read_training_noise=lambda parent: read(noise_paths[parent], parent.byte_count, TRAIN_NOISE_ROLE))
        stage = "verify_freeze"
        expected = Counter({"admitted_artifacts": len(scope["admitted_artifacts"]), **scope["audio_open_budget"]})
        if accounted != expected:
            raise ValueError("Fit content opens differ from the approved counts")
        verify_paired_freeze(contract, destination / "frozen", freeze_sha256=freeze["freeze_sha256"],
                             expected_binding=binding)
        receipt = {**freeze, "binding": binding, "opened": dict(accounted), "attempts_spent": 1}
        stage = "publish_receipt"
        _write_exclusive(destination / "receipt.json", _canonical(receipt).encode())
        return receipt
    except Exception:
        receipt = {"status": "FAILED_ATTEMPT_SPENT", "binding": binding, "failure_stage": stage,
                   "opened": dict(accounted), "attempts_spent": 1}
        try:
            _write_exclusive(destination / "failure.json", _canonical(receipt).encode())
        except OSError:
            pass
    raise FitLaunchFailed(receipt) from None


def execute_approved(root: Path) -> dict:
    if root != PROJECT_ROOT:
        raise ValueError("Real B5 fitting requires the original project root")
    _unredirected(root)
    if not (root / APPROVAL_PATH).is_file():
        raise PermissionError("Real B5 fitting requires a committed approval for the exact launch scope")
    review = inspect_launch(root, require_committed=True)
    _verify_approval(root, review)
    admission = inspect_closed_admission(root)
    contract = load_matched_reference_contract(root / CONTRACT_PATH, root)
    feature_spec = load_feature_spec(root / FEATURE_PATH, root)
    return _fit_once(root, review, admission, contract, feature_spec)
