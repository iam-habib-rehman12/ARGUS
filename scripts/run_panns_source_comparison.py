"""Run the approved source-only PANNs comparison against the admitted machine catalog."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import tomllib

import psutil
from threadpoolctl import threadpool_limits
import torch

from argus.governance.b5_waveform_verification import MAX_WAV_BYTES, _artifacts, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import (
    AdmittedPackages, CLOSURE_PATH, CLOSURE_SHA256, _completed, _machine_parents,
    _pinned_object, _read_package, inspect_closed_admission,
)
from argus.governance.matched_reference_input_projection import _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.matched_reference_machine_paths_v3 import PACKAGE_KIND
from argus.governance.selection_metadata_read import _write_exclusive
from argus.data.leakage import load_leakage_spec
from argus.models.panns_source_comparison import CALIBRATION, SELECTION, TRAIN, run_source_comparison
from prepare_panns_source_comparison import (
    CONFIG, ENCODER_CONFIG, ROOT, digest, inspect_source_panel, make_frozen_encoders, verified_bytes,
)


APPROVAL = ROOT / "docs/audits/panns_source_comparison_v1/approval.json"
PREFLIGHT = ROOT / "results/experiments/panns_source_comparison_v1/scope_preflight.json"
DESTINATION = ROOT / "outputs/panns_source_comparison_v1"


def load_approved_machine_catalog(binding):
    closure = _pinned_object(_source_bytes(ROOT, CLOSURE_PATH), CLOSURE_SHA256, "Admission closure")
    outcomes = closure["initial_outcome"]
    artifacts = [entry for entry in _artifacts(binding, outcomes) if entry.buffer_key != "noise_bytes"]
    raw = {
        entry.buffer_key: _read_once(ROOT / entry.relative_path, entry.maximum_bytes, lambda: None)
        for entry in artifacts
    }
    outcome = _pinned_object(raw["outcome_bytes"], binding.outcome_sha256, "Admission outcome")
    if not _completed(outcome, binding.grant_id):
        raise ValueError("The source catalog admission did not complete")
    audit = _pinned_object(raw["audit_bytes"], outcome["audit_sha256"], "Admission audit")
    if (audit.get("grant_id") != binding.grant_id or audit.get("status") != "PROJECTED_PACKAGES_WRITTEN"
            or audit.get("record_kind") != "matched_reference_input_admission_audit"):
        raise ValueError("The admission audit differs from the completed outcome")
    machine = _read_package(raw["machine_bytes"], outcome, audit, "machine", PACKAGE_KIND, 3,
                            binding.split_sha256, binding.provenance_ref)
    return AdmittedPackages(binding.grant_id, _machine_parents(machine, binding.machine_paths), ()), outcome["machine_package_sha256"]


def summarize(result, baselines, maximum_fpr):
    arms = result["arms"]
    raw = arms["pretrained"]["section_macro"]
    pca = arms["pretrained_pca"]["section_macro"]
    random = arms["random"]["section_macro"]
    pauc = "standardized_pauc_at_0_1"
    section_delta = {section: stats[pauc] - arms["pretrained"]["sections"][section][pauc]
                     for section, stats in arms["pretrained_pca"]["sections"].items()}
    checks = {
        "higher_macro_pauc": pca[pauc] > raw[pauc],
        "recall_at_least_frozen_pretrained": pca["recall"] >= raw["recall"],
        "observed_macro_fpr_within_cap": pca["false_positive_rate"] <= maximum_fpr,
        "no_section_loses_more_than_two_pauc_points": min(section_delta.values()) >= -0.02,
    }
    return {"comparators": baselines,
            "pretrained_minus_random_macro": {key: raw[key] - random[key] for key in raw},
            "pca_minus_pretrained_macro": {key: pca[key] - raw[key] for key in raw},
            "pca_minus_pretrained_section_pauc": section_delta,
            "proposed_pca_advancement_screen": {"passed": all(checks.values()), "checks": checks}}


def publish(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    temp = path.with_suffix(".tmp")
    _write_exclusive(temp, raw)
    os.replace(temp, path)
    return digest(raw)


def run(torch_threads):
    approval_bytes = _source_bytes(ROOT, APPROVAL.relative_to(ROOT))
    approval = json.loads(approval_bytes)
    config_bytes = verified_bytes(CONFIG, approval["configuration_sha256"])
    config = tomllib.loads(config_bytes.decode())
    preflight = json.loads(verified_bytes(PREFLIGHT, approval["scope_preflight_sha256"]))
    upstream = tomllib.loads(verified_bytes(ENCODER_CONFIG, config["encoder_config_sha256"]).decode())
    panel, baselines = inspect_source_panel(config)
    allowed = {TRAIN: panel.training_count, CALIBRATION: panel.calibration_per_section * 3, SELECTION: len(panel.selection)}
    scope = preflight["source_input_scope"]
    if (approval["scope_id"] != config["experiment_id"] or approval["authorized_machine_parents"] != allowed
            or approval["status"] != "SUPERVISOR_APPROVAL_REPORTED_BY_PROJECT_OWNER"
            or approval["source_only_machine_catalog_reuse"] is not True
            or approval["noise_audio_authorized"] is not False or approval["protected_roles_authorized"] is not False
            or scope["calibration_membership_sha256"] != panel.calibration_membership
            or scope["selection_members_and_parent_bytes_sha256"] != digest(json.dumps(panel.selection, sort_keys=True).encode())):
        raise PermissionError("Recorded approval or exact source panel differs")

    binding = inspect_closed_admission(ROOT)
    packages, catalog_hash = load_approved_machine_catalog(binding)
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)
    encoders, checkpoint_hash = make_frozen_encoders(config, upstream)
    policy_path = ROOT / upstream["leakage_config"]
    policy = load_leakage_spec(policy_path, ROOT)
    audio_root = ROOT / binding.machine_paths.raw_root_relative_path
    opened, seen = Counter(), set()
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
                print(f"{role}: {count}/{allowed[role]} waveform opens at {perf_counter() - start:.0f}s", file=sys.stderr, flush=True)

        return _read_once(path, MAX_WAV_BYTES, account)

    source_paths = {name: digest(_source_bytes(ROOT, name)) for name in preflight["source_sha256"]}
    if source_paths != preflight["source_sha256"]:
        raise ValueError("Comparison sources differ from the reviewed preflight")
    source_paths.update({path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in (Path(__file__), policy_path)})
    base = {"experiment_id": config["experiment_id"], "approval_sha256": digest(approval_bytes),
            "configuration_sha256": digest(config_bytes), "source_sha256": source_paths,
            "catalog_sha256": catalog_hash, "admission_grant_id": binding.grant_id,
            "checkpoint_sha256": checkpoint_hash, "torch_threads": torch_threads,
            "torch_version": str(torch.__version__), "python_version": platform.python_version(),
            "authorized_parent_counts": allowed}
    _unredirected(DESTINATION)
    DESTINATION.mkdir()
    publish(DESTINATION / "attempt.json", base)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            result = run_source_comparison(policy, packages, panel, read_machine=read_machine, encoders=encoders,
                                           width=upstream["smoke"]["embedding_dimension"],
                                           projection_dimension=config["projection_dimension"],
                                           fpr_cap=config["maximum_normal_false_positive_rate"])
        if opened != Counter(allowed):
            raise ValueError("Completed comparison waveform opens differ from the approved cohort")
        assessment = summarize(result, baselines, config["maximum_normal_false_positive_rate"])
        report = {**base, **result, **assessment, "opened": dict(opened), "status": "completed",
                  "elapsed_seconds": perf_counter() - start,
                  "peak_process_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)}
        report_hash = publish(DESTINATION / "report.json", report)
        summary = {**base, **assessment, "status": "completed", "report_sha256": report_hash,
                   "opened": dict(opened), "elapsed_seconds": report["elapsed_seconds"],
                   "peak_process_working_set_bytes": report["peak_process_working_set_bytes"],
                   "arms": {arm: {"sections": row["sections"], "section_macro": row["section_macro"],
                                   "threshold": row["threshold"]["threshold"]} for arm, row in result["arms"].items()}}
        publish(DESTINATION / "summary.json", summary)
        return summary
    except Exception as error:
        publish(DESTINATION / "failure.json", {**base, "status": "failed", "opened": dict(opened), "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-threads", type=int, choices=(1, 2, 4, 6), default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.torch_threads), indent=2, sort_keys=True, allow_nan=False))
