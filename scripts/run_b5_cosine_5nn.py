"""Run the approved source-only comparison of the two frozen B5 scorers."""

from collections import Counter
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import tomllib

import psutil
from threadpoolctl import threadpool_limits
import torch

import compare_day41_source_baselines as day41
from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES
from argus.governance.b5_waveform_verification import MAX_WAV_BYTES, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import inspect_closed_admission
from argus.governance.matched_reference_input_projection import _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.models.b5_cosine_knn import run_b5_knn
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_b5 import _lineage_sha256
from prepare_b5_cosine_5nn import (
    CALIBRATION, CONFIG, PAIRED_SEEDS, ROOT, SELECTION, TRAIN, SourcePanel, digest, load_feature_spec,
    load_matched_reference_contract, logmel_policy_sha256, pinned, read_control_state,
)
from run_panns_source_comparison import load_approved_machine_catalog, publish


APPROVAL = "docs/audits/b5_cosine_5nn_v1/approval.json"
RESULTS = "results/experiments/b5_cosine_5nn_v1"
DESTINATION = ROOT / "outputs/b5_cosine_5nn_v1"


def restore_controls(config, preflight):
    review = tomllib.loads(pinned(config["bindings"]["day41_config"]).decode())
    expected = {name: review["b5"][name][1] for name in ("freeze", "report", "receipt")}
    if expected != preflight["frozen_input_sha256"] or config["seed_order"] != list(PAIRED_SEEDS):
        raise ValueError("Frozen control differs from the approved preflight")
    method, _, clean = next(day41.frozen_b5(ROOT, review))
    if method != "B5 clean-trained" or tuple(seed for seed, _, _ in clean) != PAIRED_SEEDS:
        raise ValueError("Expected all three archived clean B5 seed controls")
    archived = {seed: records for seed, records, _ in clean}
    for records in archived.values():
        day41.verify_same_panel(records, clean[0][1], review, has_parent_hashes=True)
    selection = {key: (row.section, row.label, row.parent_sha256) for key, row in clean[0][1].items()}
    if (preflight["selection_membership_sha256"] != digest(json.dumps(selection, sort_keys=True).encode())
            or preflight["calibration_membership_sha256"] != review["calibration_record_ids_sha256"]):
        raise ValueError("Archived calibration or selection panel differs from the approved scope")
    panel = SourcePanel(config["scope"]["training_parent_count"], config["scope"]["calibration_per_section"],
                        config["scope"]["selection_per_section_label"], review["calibration_record_ids_sha256"], selection)

    for key in ("contract", "features"):
        pinned(config["bindings"][key])
    contract = load_matched_reference_contract(ROOT / config["bindings"]["contract"][0], ROOT)
    features = load_feature_spec(ROOT / config["bindings"]["features"][0], ROOT)
    path, _ = review["b5"]["freeze"]
    freeze = json.loads(day41.pinned_bytes(ROOT, review["b5"]["freeze"]))
    if (freeze["binding"]["catalog_sha256"] != preflight["fit_catalog_sha256"]
            or freeze["binding"]["logmel_policy_sha256"] != logmel_policy_sha256(features)):
        raise ValueError("Frozen B5 catalog or feature policy differs")
    rows = [row for row in freeze["states"] if row["arm"] == "control"]
    if (tuple(row["seed"] for row in rows) != PAIRED_SEEDS
            or {str(row["seed"]): row["state_sha256"] for row in rows} != preflight["clean_state_sha256"]):
        raise ValueError("Archived clean state grid differs from the approved states")
    states = tuple(read_control_state(contract, (ROOT / path).parent, row, row["seed"]) for row in rows)
    if any(state.threshold["threshold"] != threshold for state, (_, _, threshold) in zip(states, clean, strict=True)):
        raise ValueError("Restored threshold differs from archived clean selection")
    return contract, features, states, archived, panel, freeze


def run():
    approval_bytes = _source_bytes(ROOT, APPROVAL)
    approval = json.loads(approval_bytes)
    config_bytes = pinned((CONFIG.relative_to(ROOT).as_posix(), approval["configuration_sha256"]))
    config = tomllib.loads(config_bytes.decode())
    preflight = json.loads(pinned((f"{RESULTS}/scope_preflight.json", approval["scope_preflight_sha256"])))
    generated = json.loads(pinned((f"{RESULTS}/generated_integration.json", approval["generated_integration_sha256"])))
    if (approval["scope_id"] != config["experiment_id"]
            or approval["status"] != "SUPERVISOR_APPROVAL_REPORTED_BY_PROJECT_OWNER"
            or approval["source_only_machine_catalog_reuse"] is not True
            or approval["noise_audio_authorized"] is not False or approval["protected_roles_authorized"] is not False
            or preflight["status"] != "archived_clean_controls_verified" or generated["status"] != "pass"
            or preflight["configuration_sha256"] != digest(config_bytes)
            or generated["configuration_sha256"] != digest(config_bytes)
            or preflight["source_sha256"] != generated["source_sha256"]):
        raise PermissionError("Recorded approval or comparison evidence differs")
    for name, expected in preflight["source_sha256"].items():
        pinned((name, expected))
    if DESTINATION.exists():
        raise FileExistsError("Comparison output directory already exists")
    contract, features, states, archived, panel, freeze = restore_controls(config, preflight)
    allowed = {TRAIN: panel.training_count, CALIBRATION: panel.calibration_per_section * 3, SELECTION: len(panel.selection)}
    if approval["authorized_machine_parents"] != allowed:
        raise ValueError("Approved waveform counts differ from the exact source panel")
    binding = inspect_closed_admission(ROOT)
    packages, catalog_digest = load_approved_machine_catalog(binding)
    if packages.grant_id != freeze["admission_grant_id"] or Counter(p.identity.split_role for p in packages.machine_parents) != Counter(allowed):
        raise ValueError("Admitted machine catalog differs from the frozen B5 cohorts")
    for role, prefix in ((TRAIN, "training"), (CALIBRATION, "calibration")):
        parents = sorted((p.identity for p in packages.machine_parents if p.identity.split_role == role), key=lambda row: row.file_id)
        rows = [{**row, "parent_sample_count": RECORDING_SAMPLES} for parent in parents for row in _parent_rows(parent)]
        if _lineage_sha256(rows) != freeze[f"{prefix}_lineage_sha256"]:
            raise ValueError(f"Admitted {prefix} parent and window lineage differs from the original fit")

    opened, seen = Counter(), set()
    source_sha256 = {**preflight["source_sha256"], Path(__file__).relative_to(ROOT).as_posix(): digest(Path(__file__).read_bytes())}
    audio_root = ROOT / binding.machine_paths.raw_root_relative_path
    start = perf_counter()

    def read_machine(parent):
        identity = parent.identity
        role = identity.split_role
        if role not in allowed or opened[role] >= allowed[role] or identity.file_id in seen:
            raise ValueError("Unapproved or repeated waveform read")
        path = ROOT / _relative(parent.repository_relative_path, raw_audio=True)
        if not path.is_relative_to(audio_root):
            raise ValueError("Waveform path falls outside the admitted raw root")

        def account():
            opened[role] += 1
            seen.add(identity.file_id)
            count = opened[role]
            if count == 1 or count % 200 == 0 or count == allowed[role]:
                print(f"{role} {count}/{allowed[role]} waveform opens at {perf_counter() - start:.0f}s", file=sys.stderr, flush=True)

        return _read_once(path, MAX_WAV_BYTES, account)

    base = {"experiment_id": config["experiment_id"], "approval_sha256": digest(approval_bytes),
            "configuration_sha256": digest(config_bytes), "source_sha256": source_sha256,
            "frozen_input_sha256": preflight["frozen_input_sha256"], "machine_catalog_package_sha256": catalog_digest,
            "admission_grant_id": packages.grant_id, "authorized_parent_counts": allowed,
            "original_training_lineage_sha256": freeze["training_lineage_sha256"],
            "original_calibration_lineage_sha256": freeze["calibration_lineage_sha256"],
            "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "encoder_threads": contract.model.cpu_threads}
    _unredirected(DESTINATION)
    DESTINATION.mkdir()
    publish(DESTINATION / "attempt.json", base)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            result = run_b5_knn(contract, features, packages, panel, states=states, archived_scores=archived,
                                read_machine=read_machine, fpr_cap=config["maximum_calibration_fpr"], advancement=config["advancement"])
        if opened != Counter(allowed):
            raise ValueError("Completed waveform opens differ from approved counts")
        summary = {**base, "status": "completed", "opened": dict(opened), "archive_control_parity": True,
                   "advancement_screen": result["advancement_screen"],
                   "runs": [{**{key: run[key] for key in ("seed", "normal_bank_bytes")},
                             "paired": {method: {key: arm[key] for key in ("sections", "section_macro", "threshold")}
                                        for method, arm in run["paired"].items()}} for run in result["runs"]],
                   "elapsed_seconds": perf_counter() - start,
                   "peak_process_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)}
        summary["report_sha256"] = publish(DESTINATION / "report.json", {**summary, **result})
        publish(DESTINATION / "summary.json", summary)
        return summary
    except Exception as error:
        publish(DESTINATION / "failure.json", {**base, "status": "failed", "opened": dict(opened), "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
