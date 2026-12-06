"""Fit and compare PANNs embeddings with and without PCA on generated audio."""

import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
import torch

from argus.data.leakage import (
    RecordingIdentity,
    STRICT_DG,
    authorize_operation,
    load_leakage_spec,
    validate_derivative_records,
    validate_known_lineage_exclusivity,
)
from argus.evaluation.metrics import ScoreRecord, fit_conservative_normal_threshold
from argus.models.panns_projection import fit_panns_projection
from argus.models.pretrained_embeddings import (
    fit_pretrained_section_references,
    score_pretrained_embeddings,
)
from run_panns_mobilenetv1_smoke import CONFIG as ENCODER_CONFIG, DEPENDENCY_LOCK, ROOT, digest, load_encoder


CONFIG = ROOT / "configs/experiments/panns_projection_smoke_v1.toml"
COHORTS = {
    "train": ("model_train_source_normal", "fit", "reference_fitting"),
    "calibration": ("threshold_calibration_source", "development", "normal_only_threshold_fitting"),
    "selection": ("model_selection_source", "development", "model_comparison"),
}


def array_sha256(values):
    return digest(np.asarray(values, dtype="<f8").tobytes())


def generate_inputs(fixture, input_contract):
    rng = np.random.default_rng(fixture["seed"])
    count = input_contract["window_samples"]
    rate = input_contract["input_rate_hz"]
    time = np.arange(count, dtype=np.float64) / rate
    parents, windows, waveforms, cohort_indices = {}, [], [], {}

    for purpose, (role, access, _) in COHORTS.items():
        indices = []
        for section, fundamental in enumerate(fixture["section_fundamentals_hz"]):
            for index in range(fixture[f"{purpose}_per_section"]):
                shifted = purpose == "selection" and index % 2 == 1
                frequency = fundamental * rng.uniform(0.87, 1.13) + 75 * shifted
                phase, overtone_phase = rng.uniform(-np.pi, np.pi, size=2)
                signal = (
                    0.29 * np.sin(2 * np.pi * frequency * time + phase)
                    + rng.uniform(0.08, 0.16) * np.sin(4 * np.pi * frequency * time + overtone_phase)
                    + 0.035 * np.sin(2 * np.pi * rng.uniform(700, 2600) * time)
                ).astype("<f4")
                file_id = f"synthetic:panns-projection:{purpose}:{section:02d}:{index:02d}"
                parent = RecordingIdentity(
                    file_id=file_id,
                    relative_path="generated-in-memory",
                    file_sha256=digest(signal.tobytes()),
                    section=f"{section:02d}",
                    domain="source",
                    provided_partition="synthetic",
                    task_role="synthetic",
                    condition_label="anomaly" if shifted else "normal",
                    parent_recording_lineage=file_id,
                    exact_duplicate_group_id="none",
                    split_role=role,
                    access_class=access,
                )
                parents[file_id] = parent
                windows.append({
                    "artifact_id": f"{file_id}:window:0",
                    "artifact_kind": "window",
                    "parent_file_id": file_id,
                    "parent_file_sha256": parent.file_sha256,
                    "inherited_split_role": parent.split_role,
                    "inherited_access_class": parent.access_class,
                    "parent_recording_lineage": parent.parent_recording_lineage,
                    "start_sample": 0,
                    "end_sample": count,
                })
                indices.append(len(waveforms))
                waveforms.append(signal)
        cohort_indices[purpose] = indices
    return parents, windows, waveforms, cohort_indices


@torch.inference_mode()
def extract_embeddings(encoder, windows, waveforms, width):
    result = []
    for row, signal in zip(windows, waveforms, strict=True):
        if (
            row["start_sample"] != 0 or row["end_sample"] != signal.size
            or not np.isfinite(signal).all()
            or digest(signal.tobytes()) != row["parent_file_sha256"]
        ):
            raise ValueError("Generated parent bytes or sample bounds differ from the window lineage")
        waveform = torch.from_numpy(resample_poly(signal, up=2, down=1)).unsqueeze(0)
        embedding = encoder(waveform)["embedding"].numpy()
        if embedding.shape != (1, width) or not np.isfinite(embedding).all():
            raise ValueError("Invalid PANNs embedding")
        result.append(embedding[0])
    matrix = np.asarray(result, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize a zero PANNs embedding")
    return matrix / norms


def compare_arm(embeddings, cohorts, cohort_indices, fpr):
    width = embeddings.shape[1]
    train = cohorts["train"]
    references = fit_pretrained_section_references(
        embeddings[cohort_indices["train"]], [row.section for row in train],
        [row.split_role for row in train], width, train_labels=[0] * len(train),
    )
    calibration = cohorts["calibration"]
    calibration_scores = score_pretrained_embeddings(
        embeddings[cohort_indices["calibration"]], [row.section for row in calibration], references, width,
    )
    threshold = fit_conservative_normal_threshold([
        ScoreRecord(row.file_id, "threshold_calibration", row.domain, row.section,
                    row.condition_label, 0, float(score), row.split_role)
        for row, score in zip(calibration, calibration_scores, strict=True)
    ], fpr)
    selection_scores = score_pretrained_embeddings(
        embeddings[cohort_indices["selection"]], [row.section for row in cohorts["selection"]],
        references, width,
    )
    return {
        "width": width,
        "reference_training_counts": {ref.section: ref.training_embedding_count for ref in references},
        "threshold": threshold,
        "selection_score_count": int(selection_scores.size),
        "selection_scores_sha256": array_sha256(selection_scores),
        "selection_alarm_count": int(np.count_nonzero(selection_scores >= threshold["threshold"])),
    }


def encoder_sha256(encoder):
    return digest(b"".join(value.numpy().tobytes() for value in encoder.state_dict().values()))


def main():
    config_bytes = CONFIG.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    encoder_bytes = ENCODER_CONFIG.read_bytes()
    if config["schema_version"] != 1 or digest(encoder_bytes) != config["encoder_config_sha256"]:
        raise ValueError("Unexpected projection or upstream encoder configuration")
    upstream = tomllib.loads(encoder_bytes.decode("utf-8"))
    input_contract = upstream["smoke"]
    if upstream["frontend"]["sample_rate"] != 2 * input_contract["input_rate_hz"]:
        raise ValueError("The PANNs smoke resampler requires an exact 2:1 rate ratio")
    torch.set_num_threads(input_contract["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)

    parents, windows, waveforms, indices = generate_inputs(config["fixture"], input_contract)
    if len({row.file_sha256 for row in parents.values()}) != len(parents):
        raise ValueError("Generated smoke cohorts share parent bytes")
    policy_path = ROOT / upstream["leakage_config"]
    policy = load_leakage_spec(policy_path, ROOT)
    validate_known_lineage_exclusivity(parents.values(), policy.unknown_lineage_values)
    lineage = validate_derivative_records(
        policy, parents, windows, operation="development_cache_write", protocol_family=STRICT_DG,
    )
    cohorts = {purpose: [parents[windows[index]["parent_file_id"]] for index in cohort]
               for purpose, cohort in indices.items()}
    authorizations = {
        purpose: authorize_operation(
            policy, parents, operation=operation, protocol_family=STRICT_DG,
            input_file_ids=[row.file_id for row in cohorts[purpose]],
        )
        for purpose, (_, _, operation) in COHORTS.items()
    }

    encoder, checkpoint_hash = load_encoder(upstream)
    original_hash = encoder_sha256(encoder)
    with threadpool_limits(limits=1, user_api="blas"):
        raw = extract_embeddings(encoder, windows, waveforms, input_contract["embedding_dimension"])
        projection, fit_authorization = fit_panns_projection(
            raw[indices["train"]], [row.file_id for row in cohorts["train"]], parents, policy,
            dimension=config["projection"]["dimension"],
        )
        projected = projection.transform(raw)
        fpr = config["projection"]["maximum_normal_false_positive_rate"]
        arms = {"frozen": compare_arm(raw, cohorts, indices, fpr),
                "frozen_with_pca": compare_arm(projected, cohorts, indices, fpr)}
    if encoder.training or any(p.requires_grad for p in encoder.parameters()) or encoder_sha256(encoder) != original_hash:
        raise ValueError("Frozen PANNs state changed")

    print(json.dumps({
        "experiment_id": config["experiment_id"],
        "schema_version": config["schema_version"],
        "evidence_type": "synthetic_projection_integration_only",
        "status": "pass",
        "checkpoint_sha256": checkpoint_hash,
        "encoder_state_sha256": original_hash,
        "encoder_state_unchanged": True,
        "fit_authorization": fit_authorization,
        "operation_authorizations": authorizations,
        "lineage": lineage,
        "window_lineage": windows,
        "projection": {
            "method": "pca_full_svd_unwhitened",
            "weights_shape": list(projection.weights.shape),
            "weights_sha256": array_sha256(projection.weights),
            "mean_sha256": array_sha256(projection.mean),
            "synthetic_training_explained_variance_ratio": projection.explained_variance_ratio,
        },
        "arms": arms,
        "source_sha256": {
            "config": digest(config_bytes), "encoder_config": digest(encoder_bytes),
            "encoder_loader": digest(Path(__file__).with_name("run_panns_mobilenetv1_smoke.py").read_bytes()),
            "policy": digest(policy_path.read_bytes()), "runner": digest(Path(__file__).read_bytes()),
            "runtime_lock": digest(DEPENDENCY_LOCK.read_bytes()),
            "projection": digest((ROOT / "src/argus/models/panns_projection.py").read_bytes()),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
