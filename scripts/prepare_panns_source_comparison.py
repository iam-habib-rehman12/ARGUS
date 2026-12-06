"""Verify archived B1/B5 comparators or exercise the source runner on generated WAVs."""

import argparse
from collections import Counter
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tomllib
import wave

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import compare_day41_source_baselines as day41
from run_panns_mobilenetv1_smoke import CONFIG as ENCODER_CONFIG, ROOT, digest, load_encoder
from run_panns_projection_smoke import generate_inputs
from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES, SAMPLE_RATE_HZ
from argus.data.leakage import load_leakage_spec, membership_sha256
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent
from argus.models.panns_source_comparison import CALIBRATION, OPERATIONS, SELECTION, SourcePanel, run_source_comparison


CONFIG = ROOT / "configs/experiments/panns_source_comparison_v1.toml"
DAY41_REPORT = ROOT / "results/experiments/day41_source_baseline_comparison_v1/report.json"


def verified_bytes(path, expected):
    content = path.read_bytes()
    if digest(content) != expected:
        raise ValueError(f"Input SHA-256 differs for {path.name}")
    return content


def inspect_source_panel(config):
    review = tomllib.loads(verified_bytes(ROOT / day41.CONFIG, config["day41_config_sha256"]).decode())
    recorded = json.loads(verified_bytes(DAY41_REPORT, config["day41_report_sha256"]))
    if (review["expected_per_section_label"] != config["selection_per_section_label"]
            or review["calibration_normal_count"] != len(review["section_ids"]) * config["calibration_per_section"]
            or review["windows_per_recording"] != config["windows_per_recording"]
            or review["max_fpr"] != config["maximum_normal_false_positive_rate"] or config["aggregation"] != "mean"):
        raise ValueError("PANNs scope differs from the fixed Day 41 panel")
    name_b5, _, seeds = next(day41.frozen_b5(ROOT, review))
    reference = seeds[0][1]
    for _, candidate, _ in seeds:
        day41.verify_same_panel(candidate, reference, review, has_parent_hashes=True)
    b1_config = {**review, "historical": {"b1": review["historical"]["b1"]}}
    name_b1, _, b1 = next(day41.archived_methods(ROOT, b1_config))
    day41.verify_same_panel(b1[0][1], reference, review, has_parent_hashes=False)
    members = {key: (row.section, row.label, row.parent_sha256) for key, row in reference.items()}
    panel = SourcePanel(config["training_parent_count"], config["calibration_per_section"],
                        config["selection_per_section_label"], review["calibration_record_ids_sha256"], members)
    return panel, {row["method"]: row["section_macro"] for row in recorded["methods"] if row["method"] in {name_b1, name_b5}}


def make_frozen_encoders(config, upstream):
    pretrained, checkpoint_hash = load_encoder(upstream)
    torch.manual_seed(config["random_control_seed"])
    random_model = type(pretrained)(**upstream["frontend"])
    for frontend in ("spectrogram_extractor", "logmel_extractor"):
        getattr(random_model, frontend).load_state_dict(getattr(pretrained, frontend).state_dict(), strict=True)
    return {"random": random_model.eval().requires_grad_(False), "pretrained": pretrained}, checkpoint_hash


def run_generated(config, upstream):
    fixture = {"seed": 32026, "train_per_section": 5, "calibration_per_section": 2,
               "selection_per_section": 2, "section_fundamentals_hz": [160, 280, 440]}
    contract = {**upstream["smoke"], "window_samples": RECORDING_SAMPLES}
    identities, _, signals, _ = generate_inputs(fixture, contract)
    parents, buffers, reads = [], {}, []
    for identity, signal in zip(identities.values(), signals, strict=True):
        buffer = BytesIO()
        with wave.open(buffer, "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
            stream.writeframes(np.rint(signal * 32768).astype("<i2").tobytes())
        raw = buffer.getvalue()
        buffers[identity.file_id] = raw
        parents.append(MachineParent(replace(identity, file_sha256=digest(raw)), f"fixtures/{len(parents)}.wav"))
    panel = SourcePanel(
        15, 2, 1,
        membership_sha256(parent.identity.file_id for parent in parents if parent.identity.split_role == CALIBRATION),
        {row.file_id: (row.section, int(row.condition_label == "anomaly"), row.file_sha256)
         for row in (parent.identity for parent in parents) if row.split_role == SELECTION},
    )

    def read_machine(parent):
        reads.append(parent.identity)
        return buffers[parent.identity.file_id]

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    encoders, checkpoint_hash = make_frozen_encoders(config, upstream)
    policy = load_leakage_spec(ROOT / upstream["leakage_config"], ROOT)
    packages = AdmittedPackages("generated-source-comparison", tuple(parents), ())
    with threadpool_limits(limits=1, user_api="blas"):
        result = run_source_comparison(
            policy, packages, panel, read_machine=read_machine, encoders=encoders,
            width=upstream["smoke"]["embedding_dimension"], projection_dimension=config["projection_dimension"],
            fpr_cap=config["maximum_normal_false_positive_rate"],
        )
    if len(reads) != len(set(reads)) or [row.split_role for row in reads] != sorted(
        (parent.identity.split_role for parent in parents), key=list(OPERATIONS).index,
    ):
        raise ValueError("Generated reader did not visit each declared parent once in stage order")
    return {"status": "pass", "evidence_type": "generated_wav_integration_only", "checkpoint_sha256": checkpoint_hash,
            "parent_reads": dict(Counter(row.split_role for row in reads)), "projection_sha256": result["projection_sha256"],
            "windows_verified": result["lineage"]["derivative_row_count"],
            "recordings_scored_by_arm": {arm: len(value["recording_scores"]) for arm, value in result["arms"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", action="store_true", help="Run the real encoders on generated WAV buffers only")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = tomllib.loads(raw.decode())
    upstream = tomllib.loads(verified_bytes(ENCODER_CONFIG, config["encoder_config_sha256"]).decode())
    if args.generated:
        result = run_generated(config, upstream)
    else:
        panel, baselines = inspect_source_panel(config)
        result = {"status": "archived_panel_verified", "source_input_scope": {
            "training_normals": panel.training_count, "calibration_normals": panel.calibration_per_section * 3,
            "selection_recordings": len(panel.selection), "calibration_membership_sha256": panel.calibration_membership,
            "selection_members_and_parent_bytes_sha256": digest(json.dumps(panel.selection, sort_keys=True).encode()),
        }, "saved_baselines": baselines, "real_audio_opened": False}
    source_files = (Path(__file__), ROOT / "src/argus/models/panns_source_comparison.py",
                    ROOT / "src/argus/models/panns_projection.py", Path(__file__).with_name("run_panns_mobilenetv1_smoke.py"))
    print(json.dumps({"experiment_id": config["experiment_id"], "configuration_sha256": digest(raw),
                      "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in source_files},
                      **result}, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
