"""Inspect saved clean B5 controls or run the matched scorer on generated WAV buffers."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tomllib

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import compare_day41_source_baselines as day41
from argus.data.leakage import RecordingIdentity, membership_sha256
from argus.evaluation.metrics import fit_conservative_normal_threshold
from argus.features.logmel import load_feature_spec
from argus.features.logmel_cache import make_logmel_kernel
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent
from argus.models.b5_cosine_knn import NEIGHBORS, _recordings, run_b5_knn
from argus.models.compact_cnn import CompactSectionEncoder, SECTION_TO_CLASS, fit_section_references, fit_spectral_standardizer, score_known_sections
from argus.models.matched_reference_augmentation import _wav_bytes
from argus.models.matched_reference_b5 import _embed, load_matched_reference_contract
from argus.models.matched_reference_fit_runner import FrozenArmState, PAIRED_SEEDS, _prepare_machine_batch
from argus.models.matched_reference_frozen_selection import _recording_rows, _state_hashes, logmel_policy_sha256
from argus.models.model_p_compactness_run import read_control_state
from argus.models.panns_source_comparison import CALIBRATION, OPERATIONS, SELECTION, TRAIN, SourcePanel


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/b5_cosine_5nn_v1.toml"


def digest(raw):
    return sha256(raw).hexdigest()


def pinned(binding):
    name, expected = binding
    path = (ROOT / name).resolve()
    if path != ROOT / name or not path.is_relative_to(ROOT):
        raise ValueError("Configuration path is outside the workspace or redirected")
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Pinned source differs for {name}")
    return raw


def inspect_source_scope(config, contract, features):
    bindings = config["bindings"]
    review = tomllib.loads(pinned(bindings["day41_config"]).decode())
    report = json.loads(pinned(bindings["day41_report"]))
    scope = config["scope"]
    if (review["calibration_normal_count"] != 3 * scope["calibration_per_section"]
            or review["expected_per_section_label"] != scope["selection_per_section_label"]
            or review["calibration_record_ids_sha256"] != report["calibration_record_ids_sha256"]
            or review["windows_per_recording"] != config["windows_per_recording"]
            or review["max_fpr"] != config["maximum_calibration_fpr"]):
        raise ValueError("Proposed scoring scope differs from the reviewed Day 41 panel")
    method, _, clean = next(day41.frozen_b5(ROOT, review))
    frozen_path, frozen_hash = review["b5"]["freeze"]
    frozen = json.loads(day41.pinned_bytes(ROOT, (frozen_path, frozen_hash)))
    if method != "B5 clean-trained" or frozen["binding"]["logmel_policy_sha256"] != logmel_policy_sha256(features):
        raise ValueError("Archived clean B5 does not bind the fixed log-mel policy")
    state_records = [row for row in frozen["states"] if row["arm"] == "control"]
    if tuple(row["seed"] for row in state_records) != PAIRED_SEEDS or tuple(seed for seed, _, _ in clean) != PAIRED_SEEDS:
        raise ValueError("Archived clean control seed grid differs from the planned comparison")
    states = tuple(read_control_state(contract, (ROOT / frozen_path).parent, row, row["seed"]) for row in state_records)
    reference = clean[0][1]
    for state, (_, records, threshold) in zip(states, clean, strict=True):
        day41.verify_same_panel(records, reference, review, has_parent_hashes=True)
        if state.threshold["threshold"] != threshold:
            raise ValueError("Restored clean B5 threshold differs from archived scoring")
    _, _, b1_runs = next(day41.archived_methods(ROOT, {**review, "historical": {"b1": review["historical"]["b1"]}}))
    day41.verify_same_panel(b1_runs[0][1], reference, review, has_parent_hashes=False)
    b1 = next(row["section_macro"] for row in report["methods"] if row["method"] == "B1 handcrafted OCSVM")
    if b1["recall"] != config["advancement"]["minimum_recall_exclusive"]:
        raise ValueError("Proposed recall floor differs from the archived B1 comparator")
    member_hash = digest(json.dumps({key: (row.section, row.label, row.parent_sha256) for key, row in reference.items()}, sort_keys=True).encode())
    return {"status": "archived_clean_controls_verified", "real_data_run_pending_review": True,
            "raw_audio_opened": False, "planned_training_normals": scope["training_parent_count"],
            "calibration_normals": review["calibration_normal_count"], "selection_recordings": len(reference),
            "calibration_membership_sha256": review["calibration_record_ids_sha256"], "selection_membership_sha256": member_hash,
            "frozen_input_sha256": {key: review["b5"][key][1] for key in ("freeze", "report", "receipt")},
            "fit_catalog_sha256": frozen["binding"]["catalog_sha256"],
            "clean_state_sha256": {str(row["seed"]): row["state_sha256"] for row in state_records}}


def generated_panel():
    parents, payloads = [], {}
    t = np.arange(160000, dtype=np.float64) / 16000
    roles = {TRAIN: (6, "fit"), CALIBRATION: (2, "calibration"), SELECTION: (2, "development")}
    for role_number, (role, (count, access)) in enumerate(roles.items()):
        for section_number, section in enumerate(SECTION_TO_CLASS):
            for item in range(count):
                is_anomaly = role == SELECTION and item == 1
                frequency = 210 + 151 * section_number + item * 3.1 + role_number * 0.4 + 62 * is_anomaly
                signal = 0.3 * np.sin(2 * np.pi * frequency * t) + 0.13 * np.sin(4 * np.pi * frequency * t + item)
                payload = _wav_bytes(signal)
                key = f"synthetic:knn:{role_number}:{section}:{item}"
                parent = RecordingIdentity(key, key, digest(payload), section, "source", "synthetic", "synthetic",
                                           "anomaly" if is_anomaly else "normal", key, "none", role, access)
                parents.append(MachineParent(parent, f"generated/{len(parents)}.wav"))
                payloads[key] = payload
    records = [parent.identity for parent in parents]
    panel = SourcePanel(18, 2, 1, membership_sha256(row.file_id for row in records if row.split_role == CALIBRATION),
                        {row.file_id: (row.section, int(row.condition_label == "anomaly"), row.file_sha256)
                         for row in records if row.split_role == SELECTION})
    return AdmittedPackages("generated-b5-cosine-knn", tuple(parents), ()), panel, payloads


def run_generated(config, contract, features):
    packages, panel, payloads = generated_panel()
    kernel = make_logmel_kernel(features)
    opened = []
    batches = {}
    for role, operation in OPERATIONS.items():
        parents = sorted((p for p in packages.machine_parents if p.identity.split_role == role), key=lambda p: p.identity.file_id)
        batches[role], _ = _prepare_machine_batch(contract, features, kernel, packages, parents, operation,
                                                 lambda parent: payloads[parent.identity.file_id])
    torch.set_num_threads(contract.model.cpu_threads)
    torch.use_deterministic_algorithms(True)
    spec = contract.model
    train = batches[TRAIN]
    standardizer = fit_spectral_standardizer(train.features, spec.time_frames, spec.mel_bins)
    states, archived = [], {}
    for seed in PAIRED_SEEDS:
        torch.manual_seed(seed)
        encoder = CompactSectionEncoder(replace(spec, random_seed=seed)).eval()
        training = _embed(encoder, train, standardizer, spec)
        labels = np.array([SECTION_TO_CLASS[row["section"]] for row in train.rows])
        refs = fit_section_references(training, labels, spec.embedding_dimension)
        calibration = batches[CALIBRATION]
        cal_labels = np.array([SECTION_TO_CLASS[row["section"]] for row in calibration.rows])
        cal_scores = score_known_sections(_embed(encoder, calibration, standardizer, spec), cal_labels, refs, spec.embedding_dimension)
        _, records = _recordings(calibration.rows, cal_scores, "generated_archived_calibration")
        state = FrozenArmState(seed, "control", encoder, standardizer, refs,
                               fit_conservative_normal_threshold(records, config["maximum_calibration_fpr"]))
        selected = batches[SELECTION]
        rows = _recording_rows(contract, state, selected.rows, selected.features, {key: {} for key in panel.selection},
                               "clean", selected.features_sha256, selected.lineage_sha256, _state_hashes(state))
        states.append(state)
        archived[seed] = {row["record_id"]: day41.Recording(row["section"], row["label"], row["parent_file_sha256"], row["score"]) for row in rows}

    def reader(parent):
        opened.append(parent.identity.split_role)
        return payloads[parent.identity.file_id]

    result = run_b5_knn(contract, features, packages, panel, states=tuple(states), archived_scores=archived,
                        read_machine=reader, fpr_cap=config["maximum_calibration_fpr"], advancement=config["advancement"])
    if opened != [TRAIN] * 18 + [CALIBRATION] * 6 + [SELECTION] * 6:
        raise ValueError("Generated parent reads differ from the intended comparison order")
    return {"status": "pass", "evidence_type": "generated_wav_integration_only", "parent_reads": dict(Counter(opened)),
            "windows_verified": result["lineage"]["derivative_row_count"], "generated_control_reproduced": True,
            "advancement_checks_exercised": sorted(result["advancement_screen"]["checks"]),
            "normal_bank_bytes_by_seed": {str(run["seed"]): run["normal_bank_bytes"] for run in result["runs"]},
            "recordings_scored_per_seed_per_arm": [len(arm["recording_scores"]) for run in result["runs"] for arm in run["paired"].values()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", action="store_true", help="Use generated waveform buffers only")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = tomllib.loads(raw.decode())
    if (config["schema_version"] != 1 or config["seed_order"] != list(PAIRED_SEEDS) or config["condition"] != "clean"
            or config["aggregation"] != "mean" or config["windows_per_recording"] != 5
            or config["scorer"] != {"distance": "cosine", "neighbors": NEIGHBORS,
                                   "reference_unit": "distinct_training_recording", "within_parent": "closest_window"}):
        raise ValueError("B5 cosine comparison recipe differs from the proposed fixed scope")
    bindings = config["bindings"]
    for key in ("contract", "features"):
        pinned(bindings[key])
    contract = load_matched_reference_contract(ROOT / bindings["contract"][0], ROOT)
    features = load_feature_spec(ROOT / bindings["features"][0], ROOT)
    with threadpool_limits(limits=1, user_api="blas"):
        result = (run_generated if args.generated else inspect_source_scope)(config, contract, features)
    sources = (Path(__file__), ROOT / "src/argus/models/b5_cosine_knn.py")
    print(json.dumps({"experiment_id": config["experiment_id"], "configuration_sha256": digest(raw),
                      "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in sources},
                      **result}, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
