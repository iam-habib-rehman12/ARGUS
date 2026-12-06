"""Inspect the archived B5 noise comparison or execute a separately approved run."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import tomllib

import numpy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from argus.evaluation.matched_reference_grid import ARMS, CONDITIONS, SEEDS
from argus.features.logmel import load_feature_spec
from argus.governance.b5_input_admission import _canonical
from argus.governance.b5_paired_evaluation import _publish
from argus.governance.b5_training_noise_verification import NOISE_ROOT
from argus.governance.b5_waveform_verification import ADMISSION_OUTPUT, MAX_WAV_BYTES, _artifacts, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import _pinned_object, inspect_closed_admission, load_admitted_packages
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.models.matched_reference_b5 import load_matched_reference_contract
from argus.models.matched_reference_fit_runner import CALIBRATION_ROLE, SELECTION_ROLE, TRAIN_ROLE, verify_paired_freeze
from b5_knn_noise_comparison import FPR_CAP, NEIGHBORS, archived_views, run_comparison

CONFIG = "configs/experiments/b5_knn_noise_v1.toml"
DESTINATION = "outputs/b5_knn_noise_v1"
APPROVAL = "docs/audits/b5_knn_noise_v1/approval.json"
MACHINE_ROLES = (TRAIN_ROLE, CALIBRATION_ROLE, SELECTION_ROLE)
FINAL_ROLES = {"normal_validation_source", "reserved_target_adaptation_normal",
               "final_source_test", "final_target_test"}


def _sha(raw):
    return sha256(raw).hexdigest()


def _pinned(root, binding):
    name, expected = binding
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Pinned binding must stay within the project")
    raw = _source_bytes(root, name)
    if _sha(raw) != expected:
        raise ValueError(f"Pinned input differs for {name}")
    return raw


def inspect_scope(root):
    """Verify saved artifacts and state membership with zero waveform opens."""
    raw = _source_bytes(root, CONFIG)
    config = tomllib.loads(raw.decode())
    if (tuple(config["seed_order"]), tuple(config["arms"]), tuple(config["conditions"]),
            config["maximum_calibration_fpr"], config["neighbors"]) != (SEEDS, ARMS, CONDITIONS, FPR_CAP, NEIGHBORS):
        raise ValueError("Fixed comparison recipe differs")
    bindings = config["bindings"]
    for key in ("contract", "features"):
        _pinned(root, bindings[key])
    pinned_report = {key: json.loads(_pinned(root, bindings[key]))
                     for key in ("fit_receipt", "freeze", "mahalanobis", "clean_cosine")}
    fit_receipt, freeze, archive, clean_cosine = pinned_report.values()
    freeze_digest = bindings["freeze"][1]
    if (fit_receipt["status"] != "FROZEN" or fit_receipt["freeze_sha256"] != freeze_digest
            or archive["freeze_sha256"] != freeze_digest or freeze["binding"] != fit_receipt["binding"]
            or clean_cosine["frozen_input_sha256"]["freeze"] != freeze_digest
            or clean_cosine["frozen_input_sha256"]["report"] != bindings["mahalanobis"][1]):
        raise ValueError("Archived results do not bind the same six-state freeze")
    views = archived_views(archive)
    allowed_noise = {row["noise_crop"]["parent_file_id"] for row in archive["recording_scores"]
                     if "noise_crop" in row}
    budgets = config["audio_open_budget"]
    if (set(budgets) != {*MACHINE_ROLES, EVAL_NOISE_ROLE, "augmentation_noise_train_only", *FINAL_ROLES}
            or any(budgets[role] != 0 for role in (*FINAL_ROLES, "augmentation_noise_train_only"))
            or budgets[EVAL_NOISE_ROLE] != len(allowed_noise)
            or any(len(group) != budgets[SELECTION_ROLE] for group in views.values())
            or budgets[TRAIN_ROLE] != fit_receipt["opened"][TRAIN_ROLE]
            or budgets[CALIBRATION_ROLE] != fit_receipt["opened"][CALIBRATION_ROLE]):
        raise ValueError("Archived read counts differ from the configured scope")
    expected_clean = {run["seed"]: run["paired"]["cosine_5nn"] for run in clean_cosine["runs"]}
    if expected_clean.keys() != set(SEEDS):
        raise ValueError("Saved clean cosine comparison is missing a seed")
    contract = load_matched_reference_contract(root / bindings["contract"][0], root)
    features = load_feature_spec(root / bindings["features"][0], root)
    states = verify_paired_freeze(contract, (root / bindings["freeze"][0]).parent,
                                  freeze_sha256=freeze_digest, expected_binding=freeze["binding"])
    sources = [*sorted((root / "src/argus").rglob("*.py")), root / "scripts/launch_b5_knn_noise.py",
               root / "scripts/b5_knn_noise_comparison.py", root / "requirements-day22-cnn-lock.txt",
               root / "requirements-panns-mobilenetv1-smoke-lock.txt"]
    scope = {"scope_id": config["experiment_id"], "configuration_sha256": _sha(raw),
             "source_tree_sha256": _sha(_canonical({
                 path.relative_to(root).as_posix(): _sha(_source_bytes(root, path.relative_to(root))) for path in sources
             }).encode()), "bindings": bindings, "audio_open_budget": budgets,
             "reserved_noise_id_list_sha256": _sha(_canonical(sorted(allowed_noise)).encode()),
             "arms": list(ARMS), "seeds": list(SEEDS), "conditions": list(CONDITIONS),
             "runtime": {"python": platform.python_version(), "numpy": numpy.__version__,
                         "torch": str(torch.__version__), "torch_threads": contract.model.cpu_threads, "blas_threads": 1},
             "maximum_attempts": 1, "maximum_opens_per_waveform": 1, "encoder_retraining": False,
             "destination": DESTINATION, "analysis_scope": "fixed_source_development_descriptive"}
    plan = {"scope": scope, "scope_sha256": _sha(_canonical(scope).encode())}
    return plan, contract, features, states, archive, freeze, allowed_noise, expected_clean


def _approved(root, plan):
    try:
        raw = _source_bytes(root, APPROVAL)
    except FileNotFoundError:
        raise PermissionError("Reserved-noise run needs a new approval bound to this scope SHA-256") from None
    approval = json.loads(raw)
    if (approval.get("scope_id") != plan["scope"]["scope_id"]
            or approval.get("scope_sha256") != plan["scope_sha256"]
            or approval.get("status") != "SUPERVISOR_APPROVAL_REPORTED_BY_PROJECT_OWNER"
            or any(not isinstance(approval.get(key), str) or not approval[key].strip()
                   for key in ("reported_by", "reported_on", "reported_reply"))):
        raise PermissionError("Approval does not bind the exact reserved-noise scope")
    return _sha(raw)


def execute(root, context):
    plan, contract, features, states, archive, freeze, allowed_noise, expected_clean = context
    approval_sha = _approved(root, plan)
    budget = plan["scope"]["audio_open_budget"]
    admission = inspect_closed_admission(root)
    outcome_path = root / ADMISSION_OUTPUT / f"{admission.grant_id}.outcome.json"
    outcome_raw = _read_once(outcome_path, 1024 * 1024, lambda: None)
    outcome = _pinned_object(outcome_raw, admission.outcome_sha256, "Admission outcome")
    buffers = {
        item.buffer_key: _read_once(root / item.relative_path, item.maximum_bytes, lambda: None)
        for item in _artifacts(admission, outcome) if item.buffer_key != "outcome_bytes"
    }
    packages = load_admitted_packages(admission, outcome_bytes=outcome_raw, **buffers)
    counts = Counter(p.identity.split_role for p in packages.machine_parents)
    noise = {p.file_id: p for p in packages.noise_parents
             if p.pool_role == EVAL_NOISE_ROLE and p.eligible and p.file_id in allowed_noise}
    if counts != Counter({role: budget[role] for role in MACHINE_ROLES}) or noise.keys() != allowed_noise:
        raise ValueError("Admitted parents differ from the approved open budget")
    machine_root = root / admission.machine_paths.raw_root_relative_path
    machine_paths = {p.identity.file_id: root / _relative(p.repository_relative_path, raw_audio=True)
                     for p in packages.machine_parents}
    noise_paths = {key: root / _relative(p.repository_relative_path, raw_audio=True) for key, p in noise.items()}
    if (any(not path.is_relative_to(machine_root) for path in machine_paths.values())
            or any(not path.is_relative_to(root / NOISE_ROOT) for path in noise_paths.values())):
        raise ValueError("Admitted waveform path falls outside its original root")
    seen, opened = set(), Counter()

    def read(path, maximum, role):
        if path in seen or opened[role] >= budget[role]:
            raise ValueError("Repeated or out-of-scope waveform read")

        def account():
            seen.add(path)
            opened[role] += 1

        return _read_once(path, maximum, account)

    def read_machine(parent):
        return read(machine_paths[parent.identity.file_id], MAX_WAV_BYTES, parent.identity.split_role)

    def read_noise(parent):
        return read(noise_paths[parent.file_id], parent.byte_count, EVAL_NOISE_ROLE)

    dest = root / DESTINATION
    _unredirected(dest)
    dest.mkdir()
    receipt = {**plan, "approval_sha256": approval_sha}
    _publish(dest, "attempt.json", receipt)
    try:
        result = run_comparison(contract, features, packages, states, archive, freeze, read_machine=read_machine,
                                read_noise=read_noise, expected_clean=expected_clean)
        if opened != Counter({role: count for role, count in budget.items() if count}):
            raise ValueError("Completed opens differ from the approved scopes")
        summary = {**receipt, "status": "completed", "opened": dict(opened), "by_condition": result["by_condition"],
                   "augmentation_deltas": result["augmentation_deltas"],
                   "clean_cosine_replayed": result["clean_cosine_replayed"]}
        summary["report_sha256"] = _publish(dest, "report.json", {**receipt, **result})
        _publish(dest, "summary.json", summary)
        return summary
    except Exception as error:
        _publish(dest, "failure.json", {**receipt, "status": "failed", "opened": dict(opened),
                                        "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run only under a new exact-scope approval")
    args = parser.parse_args()
    context = inspect_scope(ROOT)
    try:
        result = execute(ROOT, context) if args.execute else context[0]
    except PermissionError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
