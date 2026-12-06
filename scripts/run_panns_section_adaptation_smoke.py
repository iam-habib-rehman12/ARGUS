"""Verify training from the official PANNs weights on generated audio only."""

import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
import torch

from argus.data.leakage import STRICT_DG, authorize_operation, load_leakage_spec, validate_derivative_records
from argus.models.panns_section_adaptation import SectionAdaptationSpec, fit_embedding_layer
from prepare_panns_source_comparison import verified_bytes
from run_panns_mobilenetv1_smoke import CONFIG as ENCODER_CONFIG, ROOT, digest, load_encoder
from run_panns_projection_smoke import COHORTS, compare_arm, encoder_sha256, generate_inputs


CONFIG = ROOT / "configs/experiments/panns_section_adaptation_v1.toml"


@torch.no_grad()
def extract_activations(encoder, windows, waveforms):
    features, embeddings = [], []

    def capture(_layer, args):
        features.append(args[0].detach().clone())

    with encoder.fc1.register_forward_pre_hook(capture):
        for row, signal in zip(windows, waveforms, strict=True):
            if (row["start_sample"] != 0 or row["end_sample"] != signal.size
                    or digest(signal.tobytes()) != row["parent_file_sha256"] or not np.isfinite(signal).all()):
                raise ValueError("Generated waveform differs from validated lineage")
            samples = torch.from_numpy(resample_poly(signal, up=2, down=1)).unsqueeze(0)
            embeddings.append(encoder(samples)["embedding"])
    matrix = torch.cat(features)
    original = torch.cat(embeddings)
    torch.testing.assert_close(encoder.fc1(matrix).relu(), original, rtol=1e-4, atol=1e-5)
    return matrix, original


def normalized(values):
    matrix = values.numpy().astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("Adaptation produced invalid embeddings")
    return matrix / norms


def main():
    config_bytes = CONFIG.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    if config["schema_version"] != 1:
        raise ValueError("Unexpected adaptation smoke configuration")
    upstream = tomllib.loads(verified_bytes(ENCODER_CONFIG, config["encoder_config_sha256"]).decode())
    fixture_raw = verified_bytes(ROOT / config["fixture_config"], config["fixture_config_sha256"])
    fixture = tomllib.loads(fixture_raw.decode())["fixture"]
    spec = SectionAdaptationSpec(**config["training"])
    if upstream["frontend"]["sample_rate"] != 2 * upstream["smoke"]["input_rate_hz"]:
        raise ValueError("Adaptation expects the approved 2:1 waveform resampling")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parents, windows, waveforms, indices = generate_inputs(fixture, upstream["smoke"])
    if len({row.file_sha256 for row in parents.values()}) != len(parents):
        raise ValueError("Generated cohorts share parent bytes")
    policy = load_leakage_spec(ROOT / upstream["leakage_config"], ROOT)
    lineage = validate_derivative_records(policy, parents, windows,
                                          operation="development_cache_write", protocol_family=STRICT_DG)
    cohorts = {purpose: [parents[windows[index]["parent_file_id"]] for index in group]
               for purpose, group in indices.items()}
    for purpose, (_, _, operation) in COHORTS.items():
        authorize_operation(policy, parents, operation=operation, protocol_family=STRICT_DG,
                            input_file_ids=[row.file_id for row in cohorts[purpose]])
    encoder, checkpoint_sha256 = load_encoder(upstream)
    control_hash = encoder_sha256(encoder)
    with threadpool_limits(limits=1, user_api="blas"):
        activations, baseline = extract_activations(encoder, windows, waveforms)
        tuned, fit = fit_embedding_layer(encoder.fc1, activations[indices["train"]],
                                         [row.file_id for row in cohorts["train"]], parents, policy, spec)
        fpr = config["maximum_normal_false_positive_rate"]
        frozen_result = compare_arm(normalized(baseline), cohorts, indices, fpr)
        tuned_result = compare_arm(normalized(tuned(activations).relu()), cohorts, indices, fpr)
    if encoder_sha256(encoder) != control_hash or fit["objective_by_epoch"][-1] >= fit["objective_by_epoch"][0]:
        raise ValueError("Generated fit did not preserve the control and reduce the objective")
    if (frozen_result["threshold"]["input_record_ids_sha256"] != tuned_result["threshold"]["input_record_ids_sha256"]
            or frozen_result["selection_scores_sha256"] == tuned_result["selection_scores_sha256"]):
        raise ValueError("Generated comparison failed to use matched calibration and distinct weights")
    print(json.dumps({
        "experiment_id": config["experiment_id"], "status": "pass", "evidence_type": "generated_audio_only",
        "configuration_sha256": digest(config_bytes), "checkpoint_sha256": checkpoint_sha256,
        "module_sha256": digest((ROOT / "src/argus/models/panns_section_adaptation.py").read_bytes()),
        "runner_sha256": digest(Path(__file__).read_bytes()), "original_encoder_sha256": control_hash,
        "original_encoder_unchanged": True, "fit": fit, "lineage": lineage, "windows": windows,
        "arms": {"frozen": frozen_result, "adapted_fc1": tuned_result},
    }, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
