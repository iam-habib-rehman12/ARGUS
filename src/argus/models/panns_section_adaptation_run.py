"""Fit, calibrate and evaluate the adapted PANNs FC layer on an admitted panel."""

import numpy as np
from scipy.signal import resample_poly
import torch

from argus.audio.matched_reference_waveform_buffers import RECORDING_WINDOWS, verify_machine_waveform_buffer
from argus.data.leakage import STRICT_DG, authorize_operation
from argus.evaluation.metrics import ScoreRecord, fit_conservative_normal_threshold
from argus.models.matched_reference_fit_runner import _pcm
from argus.models.panns_section_adaptation import fit_embedding_layer, layer_sha256
from argus.models.panns_source_comparison import CALIBRATION, OPERATIONS, SELECTION, TRAIN, _metrics, _score, _validate_panel
from argus.models.pretrained_embeddings import fit_pretrained_section_references


@torch.no_grad()
def _capture(encoder, packages, members, operation, read_machine):
    """Capture pre-FC activations from verified five-window waveform buffers."""
    width = encoder.fc1.in_features
    values = torch.empty((len(members), RECORDING_WINDOWS, width), dtype=encoder.fc1.weight.dtype)
    position = 0
    calls = 0

    def capture(_layer, args):
        nonlocal calls
        batch = args[0]
        if batch.shape != (RECORDING_WINDOWS, width) or not torch.isfinite(batch).all():
            raise ValueError("Invalid PANNs pre-FC activations")
        values[position].copy_(batch)
        calls += 1

    with encoder.fc1.register_forward_pre_hook(capture):
        for position, parent in enumerate(members):
            raw = read_machine(parent)
            checked = verify_machine_waveform_buffer(packages, file_id=parent.identity.file_id,
                                                     operation=operation, wav_bytes=raw)
            pcm = _pcm(raw).astype(np.float32) / 32768
            waveforms = torch.from_numpy(np.stack([
                resample_poly(pcm[bounds.start_sample:bounds.end_sample], up=2, down=1)
                for bounds in checked.windows
            ]))
            encoder(waveforms)
            if calls != position + 1:
                raise ValueError("Unexpected number of PANNs pre-FC activations")
    return values.reshape(-1, width)


@torch.no_grad()
def _embeddings(layer, activations):
    result = np.empty((len(activations), layer.out_features), dtype=np.float64)
    for start in range(0, len(activations), 128):
        values = layer(activations[start:start + 128]).relu().numpy().astype(np.float64)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid tuned PANNs embedding norm")
        result[start:start + len(values)] = values / norms
    return result


def run_adaptation(policy, packages, panel, *, read_machine, encoder, spec, fpr_cap, freeze_state, progress):
    """Fit on training normals and verify the saved state before selection I/O."""
    if encoder.training or any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError("Expected an evaluation-mode frozen PANNs checkpoint")
    index, cohorts, authorizations, lineage, windows = _validate_panel(policy, packages, panel)
    parent_ids = [parent.identity.file_id for parent in cohorts[TRAIN] for _ in range(RECORDING_WINDOWS)]
    authorize_operation(policy, index, operation="model_fitting", protocol_family=STRICT_DG,
                        input_file_ids=dict.fromkeys(parent_ids))

    training = _capture(encoder, packages, cohorts[TRAIN], "model_fitting", read_machine)
    progress(f"Optimizing the pretrained FC layer for {spec.epochs} fixed epochs")
    layer, fit = fit_embedding_layer(encoder.fc1, training, parent_ids, index, policy, spec)
    fitted = _embeddings(layer, training)
    del training
    references = fit_pretrained_section_references(
        fitted, [index[key].section for key in parent_ids], [TRAIN] * len(parent_ids), layer.out_features,
        train_labels=[0] * len(parent_ids),
    )
    del fitted
    calibration = cohorts[CALIBRATION]
    calibration_values = _capture(encoder, packages, calibration, OPERATIONS[CALIBRATION], read_machine)
    thresholds = fit_conservative_normal_threshold([
        ScoreRecord(parent.identity.file_id, "threshold_calibration", "source", parent.identity.section,
                    "normal", 0, float(score), CALIBRATION)
        for parent, score in zip(calibration, _score(_embeddings(layer, calibration_values), calibration, references), strict=True)
    ], fpr_cap)
    if thresholds["input_record_ids_sha256"] != panel.calibration_membership:
        raise ValueError("Calibrated threshold membership differs from the pinned panel")

    state_hash, restored_layer, restored_references, restored_threshold = freeze_state(layer, references, thresholds["threshold"])
    if layer_sha256(restored_layer) != fit["adapted_layer_sha256"] or restored_threshold != thresholds["threshold"]:
        raise ValueError("Restored adaptation state differs from the fit")
    if (len(restored_references) != len(references) or any(
        loaded.section != ref.section or loaded.class_index != ref.class_index
        or loaded.training_embedding_count != ref.training_embedding_count
        or not np.array_equal(loaded.center, ref.center) or not np.array_equal(loaded.precision, ref.precision)
        for loaded, ref in zip(restored_references, references, strict=True)
    )):
        raise ValueError("Restored references differ from the fitted state")

    progress("State frozen and verified. Scoring the source-selection panel")
    selection = cohorts[SELECTION]
    selected = _capture(encoder, packages, selection, OPERATIONS[SELECTION], read_machine)
    scores = _score(_embeddings(restored_layer, selected), selection, restored_references)
    rows = [{"record_id": parent.identity.file_id, "section": parent.identity.section,
             "label": int(parent.identity.condition_label == "anomaly"), "parent_sha256": parent.identity.file_sha256,
             "window_count": RECORDING_WINDOWS, "score": float(score)}
            for parent, score in zip(selection, scores, strict=True)]
    return {"threshold": thresholds, "fit": fit, "frozen_state_sha256": state_hash,
            "recording_scores": rows, **_metrics(rows, restored_threshold, fpr_cap),
            "parent_access": authorizations, "lineage": lineage, "window_lineage": windows}
