"""Run the approved PANNs fine-tuning experiment against the fixed source panel."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
import tomllib

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import torch

from argus.data.leakage import load_leakage_spec
from argus.governance.b5_waveform_verification import MAX_WAV_BYTES, _read_once
from argus.governance.matched_reference_admitted_packages import inspect_closed_admission
from argus.governance.matched_reference_input_projection import _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.panns_section_adaptation import SectionAdaptationSpec
from argus.models.panns_section_adaptation_run import run_adaptation
from argus.models.panns_source_comparison import CALIBRATION, SELECTION, TRAIN
from prepare_panns_source_comparison import CONFIG as PANEL_CONFIG, inspect_source_panel, verified_bytes
from run_panns_mobilenetv1_smoke import CONFIG as ENCODER_CONFIG, DEPENDENCY_LOCK, ROOT, digest, load_encoder
from run_panns_projection_smoke import encoder_sha256
from run_panns_section_adaptation_smoke import CONFIG
from run_panns_source_comparison import load_approved_machine_catalog, publish


APPROVAL = ROOT / "docs/audits/panns_section_adaptation_v1/approval.json"
RESULTS = ROOT / "results/experiments/panns_section_adaptation_v1"
BASELINE = ROOT / "results/experiments/panns_source_comparison_v1/source_summary.json"
DESTINATION = ROOT / "outputs/panns_section_adaptation_v1"
THREADS = 6


def freeze_state(path, layer, references, threshold):
    buffer = BytesIO()
    np.savez(buffer, weight=layer.weight.detach().numpy(), bias=layer.bias.detach().numpy(),
             centers=np.stack([reference.center for reference in references]),
             precisions=np.stack([reference.precision for reference in references]),
             sections=np.array([reference.section for reference in references]),
             classes=np.array([reference.class_index for reference in references]),
             train_counts=np.array([reference.training_embedding_count for reference in references]),
             threshold=np.float64(threshold))
    payload = buffer.getvalue()
    expected = digest(payload)
    _write_exclusive(path, payload)
    del buffer, payload
    raw = verified_bytes(path, expected)
    restored = deepcopy(layer)
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        restored.load_state_dict({key: torch.from_numpy(arrays[key]) for key in ("weight", "bias")}, strict=True)
        centers, precisions = arrays["centers"], arrays["precisions"]
        sections, classes, counts = arrays["sections"], arrays["classes"], arrays["train_counts"]
        loaded = tuple(replace(reference, center=centers[i], precision=precisions[i],
                               section=str(sections[i]), class_index=int(classes[i]),
                               training_embedding_count=int(counts[i]))
                       for i, reference in enumerate(references))
        return expected, restored, loaded, float(arrays["threshold"])


def run():
    approval_bytes = APPROVAL.read_bytes()
    approval = json.loads(approval_bytes)
    config_bytes = verified_bytes(CONFIG, approval["recipe_sha256"])
    config = tomllib.loads(config_bytes.decode())
    panel_config = tomllib.loads(verified_bytes(PANEL_CONFIG, approval["source_panel_config_sha256"]).decode())
    generated = json.loads(verified_bytes(RESULTS / "generated_report.json", approval["generated_report_sha256"]))
    baseline = json.loads(verified_bytes(BASELINE, config["source_comparison_sha256"]))
    if (approval["scope_id"] != config["experiment_id"]
            or approval["status"] != "SUPERVISOR_APPROVAL_REPORTED_BY_PROJECT_OWNER"
            or approval["source_only_machine_catalog_reuse"] is not True
            or approval["noise_audio_authorized"] is not False or approval["protected_roles_authorized"] is not False
            or generated["status"] != "pass" or generated["configuration_sha256"] != digest(config_bytes)
            or baseline["status"] != "completed"):
        raise PermissionError("Recorded fine-tuning scope or comparison evidence differs")
    panel, comparators = inspect_source_panel(panel_config)
    allowed = {TRAIN: panel.training_count, CALIBRATION: panel.calibration_per_section * 3, SELECTION: len(panel.selection)}
    cap = config["maximum_normal_false_positive_rate"]
    if (approval["authorized_machine_parents"] != allowed or baseline["opened"] != allowed
            or baseline["comparators"] != comparators or cap != panel_config["maximum_normal_false_positive_rate"]):
        raise ValueError("Approved cohorts or evaluator differ from the archived comparison")

    upstream = tomllib.loads(verified_bytes(ENCODER_CONFIG, config["encoder_config_sha256"]).decode())
    if upstream["frontend"]["sample_rate"] != 2 * upstream["smoke"]["input_rate_hz"]:
        raise ValueError("Adaptation expects the approved 2:1 waveform resampling")
    code_paths = (Path(__file__), ROOT / "src/argus/models/panns_section_adaptation_run.py",
                  ROOT / "src/argus/models/panns_section_adaptation.py", ROOT / "src/argus/models/panns_source_comparison.py",
                  ROOT / "scripts/run_panns_mobilenetv1_smoke.py", ROOT / "scripts/run_panns_source_comparison.py",
                  ROOT / "scripts/prepare_panns_source_comparison.py", ROOT / upstream["leakage_config"], DEPENDENCY_LOCK)
    code_sha256 = {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in code_paths}
    if (code_sha256["src/argus/models/panns_section_adaptation.py"] != generated["module_sha256"]
            or any(baseline["source_sha256"].get(path, checksum) != checksum for path, checksum in code_sha256.items())):
        raise ValueError("Source differs from the generated check or frozen comparison")

    binding = inspect_closed_admission(ROOT)
    packages, catalog_hash = load_approved_machine_catalog(binding)
    if catalog_hash != baseline["catalog_sha256"]:
        raise ValueError("Machine catalog differs from the frozen comparison")
    policy = load_leakage_spec(ROOT / upstream["leakage_config"], ROOT)
    spec = SectionAdaptationSpec(**config["training"])
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    encoder, checkpoint_hash = load_encoder(upstream)
    if checkpoint_hash != baseline["checkpoint_sha256"] or checkpoint_hash != generated["checkpoint_sha256"]:
        raise ValueError("AudioSet checkpoint differs from the frozen comparison or generated check")
    initial = encoder_sha256(encoder)
    audio_root = ROOT / binding.machine_paths.raw_root_relative_path
    opened, seen = Counter(), set()
    start = perf_counter()

    def progress(message):
        print(f"{message} at {perf_counter() - start:.0f}s", file=sys.stderr, flush=True)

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
            if count == 1 or count % 300 == 0 or count == allowed[role]:
                progress(f"{role} {count}/{allowed[role]} waveform opens")

        return _read_once(path, MAX_WAV_BYTES, account)

    base = {"experiment_id": config["experiment_id"], "approval_sha256": digest(approval_bytes),
            "configuration_sha256": digest(config_bytes), "source_sha256": code_sha256,
            "baseline_summary_sha256": config["source_comparison_sha256"], "catalog_sha256": catalog_hash,
            "checkpoint_sha256": checkpoint_hash, "original_encoder_sha256": initial, "torch_threads": THREADS,
            "torch_version": str(torch.__version__), "authorized_parent_counts": allowed}
    _unredirected(DESTINATION)
    DESTINATION.mkdir()
    publish(DESTINATION / "attempt.json", base)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            result = run_adaptation(policy, packages, panel, read_machine=read_machine, encoder=encoder, spec=spec,
                                    fpr_cap=cap, progress=progress,
                                    freeze_state=lambda *args: freeze_state(DESTINATION / "frozen_state.npz", *args))
        if opened != Counter(allowed) or encoder_sha256(encoder) != initial:
            raise ValueError("Completed waveform opens or original checkpoint state differ")
        fitted = result["section_macro"]
        frozen = baseline["arms"]["pretrained"]["section_macro"]
        delta = {key: fitted[key] - frozen[key] for key in fitted}
        checks = {"higher_roc_auc": delta["roc_auc"] > 0,
                  "higher_pauc": delta["standardized_pauc_at_0_1"] > 0,
                  "observed_fpr_within_cap": fitted["false_positive_rate"] <= cap}
        summary = {**base, "status": "completed", "opened": dict(opened), "fit": result["fit"],
                   "threshold": result["threshold"], "sections": result["sections"], "section_macro": fitted,
                   "comparators": {"Frozen pretrained PANNs": frozen, **comparators}, "delta_vs_frozen": delta,
                   "advance": all(checks.values()), "checks": checks, "original_encoder_unchanged": True,
                   "frozen_state_sha256": result["frozen_state_sha256"], "elapsed_seconds": perf_counter() - start,
                   "peak_process_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)}
        summary["report_sha256"] = publish(DESTINATION / "report.json", {**result, **summary})
        publish(DESTINATION / "summary.json", summary)
        return summary
    except Exception as error:
        publish(DESTINATION / "failure.json", {**base, "status": "failed", "opened": dict(opened), "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
