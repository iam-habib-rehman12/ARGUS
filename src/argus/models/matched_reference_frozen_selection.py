"""Score the admitted B5 development panel using a verified six-state freeze."""

from dataclasses import asdict
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Callable
import wave

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import (
    RECORDING_SAMPLES, RECORDING_WINDOWS, SAMPLE_RATE_HZ, verify_machine_waveform_buffer,
)
from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.data.leakage import STRICT_DG, validate_derivative_records
from argus.evaluation.matched_reference_grid import CONDITIONS, summarize_bound_selection_grid
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings
from argus.features.logmel import FeatureSpec
from argus.features.logmel_cache import make_logmel_kernel
from argus.governance.b5_input_admission import _canonical
from argus.governance.b5_training_noise_verification import MAX_WAV_BYTES, plan_evaluation_crop
from argus.governance.matched_reference_admitted_packages import AdmittedPackages, MachineParent, NoiseParent
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE
from argus.models.compact_cnn import SECTION_TO_CLASS, _reference_fingerprint, score_known_sections
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_b5 import MatchedReferenceContract, _model_hash, clean_feature_sha256
from argus.models.matched_reference_fit_runner import (
    ARMS, PAIRED_SEEDS, SELECTION_ROLE, _features_for_parent, _pcm, _validate_panel, verify_paired_freeze,
)


def _json_sha256(value) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def catalog_sha256(packages: AdmittedPackages) -> str:
    """Bind the grant and exact parent declarations, independent of file order."""
    return _json_sha256({
        "grant_id": packages.grant_id,
        "machine": [asdict(parent) for parent in sorted(packages.machine_parents, key=lambda p: p.identity.file_id)],
        "noise": [asdict(parent) for parent in sorted(packages.noise_parents, key=lambda p: p.file_id)],
    })


def logmel_policy_sha256(spec: FeatureSpec) -> str:
    """Bind the numerical log-mel settings used in both stages."""
    fields = ("feature_config_id", "sample_rate_hz", "n_fft", "window_length_samples",
              "hop_length_samples", "mel_band_count", "minimum_frequency_hz",
              "maximum_frequency_hz", "minimum_power")
    return _json_sha256({field: getattr(spec, field) for field in fields})


def _reserved_pcm(parent: NoiseParent, raw: bytes) -> np.ndarray:
    if (parent.pool_role != EVAL_NOISE_ROLE or not parent.eligible or type(raw) is not bytes
            or len(raw) != parent.byte_count or len(raw) > MAX_WAV_BYTES
            or hashlib.sha256(raw).hexdigest() != parent.file_sha256):
        raise ValueError("Reserved noise role, byte count or SHA-256 differs from admission")
    try:
        with wave.open(BytesIO(raw), "rb") as stream:
            if stream.getparams()[:5] != (1, 2, SAMPLE_RATE_HZ, parent.sample_count, "NONE"):
                raise ValueError("Reserved noise PCM format or frame count differs from admission")
            data = stream.readframes(parent.sample_count)
            if len(data) != parent.sample_count * 2 or stream.readframes(1):
                raise ValueError("Reserved noise PCM is incomplete")
    except (wave.Error, EOFError):
        raise ValueError("Reserved noise is not readable PCM WAV") from None
    return np.frombuffer(data, dtype="<i2")


def _state_hashes(state) -> tuple[str, str, str]:
    return (_model_hash(state.encoder, state.standardizer), _reference_fingerprint(state.references),
            _json_sha256(dict(state.threshold)))


def _recording_rows(contract, state, rows, features, mixtures, condition, view_hash, view_lineage, hashes):
    spec = contract.model
    embeddings = np.empty((len(rows), spec.embedding_dimension), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(rows), spec.batch_size):
            end = start + spec.batch_size
            values = state.standardizer.transform(features[start:end], spec.time_frames, spec.mel_bins)
            _, embedding = state.encoder(torch.from_numpy(values))
            embeddings[start:end] = embedding.numpy()
    if not np.isfinite(embeddings).all() or _state_hashes(state) != hashes:
        raise ValueError("Frozen scoring changed state or produced non-finite embeddings")
    labels = np.array([SECTION_TO_CLASS[row["section"]] for row in rows])
    scores = score_known_sections(embeddings, labels, state.references, spec.embedding_dimension)
    aggregated, records = aggregate_windows_to_recordings(rows, np.arange(len(rows)), scores,
        method="mean", method_id="b5-frozen-selection-v1", expected_windows_per_recording=RECORDING_WINDOWS)
    model_sha, reference_sha, threshold_sha = hashes
    return [
        {**row, **mixtures[record.record_id], "score": record.score, "arm_id": state.arm,
         "parent_file_id": record.record_id, "inherited_split_role": SELECTION_ROLE, "aggregation": "mean",
         "model_seed": state.seed, "evaluation_condition": condition, "score_standardization": "none",
         "model_sha256": model_sha, "reference_sha256": reference_sha, "threshold_sha256": threshold_sha,
         "threshold": state.threshold["threshold"], "view_features_sha256": view_hash,
         "view_lineage_sha256": view_lineage,
         "calibration_membership_sha256": state.threshold["input_record_ids_sha256"]}
        for row, record in zip(aggregated, records, strict=True)
    ]


def score_frozen_selection(
    contract: MatchedReferenceContract, feature_spec: FeatureSpec, packages: AdmittedPackages, *,
    freeze_directory: Path, freeze_sha256: str, expected_binding: dict,
    read_selection: Callable[[MachineParent], bytes], read_reserved_noise: Callable[[NoiseParent], bytes],
) -> dict:
    """Use caller-authorized buffers only after verifying the digest and full frozen batch."""
    states = verify_paired_freeze(contract, freeze_directory, freeze_sha256=freeze_sha256,
                                  expected_binding=expected_binding)
    catalog_digest = catalog_sha256(packages)
    if expected_binding.get("catalog_sha256") != catalog_digest:
        raise ValueError("Selection catalog differs from the frozen fit catalog")
    if expected_binding.get("logmel_policy_sha256") != logmel_policy_sha256(feature_spec):
        raise ValueError("Selection log-mel policy differs from the frozen fit policy")
    cohorts, _ = _validate_panel(contract, packages)
    parents = cohorts[SELECTION_ROLE]
    index = {parent.identity.file_id: parent.identity for parent in parents}
    rows = tuple(row for parent in parents for row in _parent_rows(parent.identity))
    validate_derivative_records(contract.leakage, index, rows, operation="development_cache_write",
                                protocol_family=STRICT_DG)
    reserved = tuple(parent for parent in packages.noise_parents if parent.pool_role == EVAL_NOISE_ROLE and parent.eligible)
    noise_by_id = {parent.file_id: parent for parent in reserved}
    if (len(noise_by_id) != len(reserved) or len({parent.file_sha256 for parent in reserved}) != len(reserved)
            or any(parent.sample_count < RECORDING_SAMPLES or parent.byte_count > MAX_WAV_BYTES for parent in reserved)):
        raise ValueError("Reserved noise declarations contain duplicate parents or invalid bounds")
    hashes = {(state.seed, state.arm): _state_hashes(state) for state in states}
    state_by_arm = {(state.seed, state.arm): state for state in states}
    kernel = make_logmel_kernel(feature_spec)
    machine_pcm = {}
    clean = np.empty((len(rows), contract.model.time_frames, contract.model.mel_bins), dtype=np.float32)
    for offset, parent in enumerate(parents):
        raw = read_selection(parent)
        file_id = parent.identity.file_id
        verify_machine_waveform_buffer(packages, file_id=file_id, operation="model_comparison", wav_bytes=raw)
        samples = _pcm(raw).astype(np.float32) / 32768
        machine_pcm[file_id] = samples
        start = offset * RECORDING_WINDOWS
        _features_for_parent(samples, feature_spec, kernel, clean[start:start + RECORDING_WINDOWS])
    noise_pcm, score_rows = {}, []
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(contract.model.cpu_threads)
        torch.use_deterministic_algorithms(True)
        for seed in PAIRED_SEEDS:
            for condition_index, condition in enumerate(CONDITIONS):
                features, mixtures = clean, {file_id: {} for file_id in index}
                if condition != "clean":
                    features = np.empty_like(clean)
                    snr = float(condition.removeprefix("demand_snr_").removesuffix("db"))
                    for offset, (file_id, waveform) in enumerate(machine_pcm.items()):
                        crop = plan_evaluation_crop(reserved, seed=seed, condition_index=condition_index - 1,
                                                    machine_file_id=file_id)
                        if crop.parent_file_id not in noise_pcm:
                            parent = noise_by_id[crop.parent_file_id]
                            noise_pcm[parent.file_id] = _reserved_pcm(parent, read_reserved_noise(parent))
                        samples = noise_pcm[crop.parent_file_id][crop.start_sample:crop.end_sample]
                        mixed = mix_waveforms_at_snr(waveform, samples.astype(np.float32) / 32768, snr)
                        if mixed.absolute_snr_error_db > 1e-4 or mixed.peak_after_shared_gain > 0.99:
                            raise ValueError("Evaluation mixture violates the SNR or peak rule")
                        start = offset * RECORDING_WINDOWS
                        _features_for_parent(mixed.mixture, feature_spec, kernel, features[start:start + RECORDING_WINDOWS])
                        mixtures[file_id] = {"noise_crop": asdict(crop), "requested_snr_db": snr,
                            "achieved_snr_db": mixed.achieved_snr_db, "shared_gain": mixed.shared_post_mix_gain,
                            "peak_after_mix": mixed.peak_after_shared_gain}
                features.setflags(write=False)
                view_hash = clean_feature_sha256(features)
                view_lineage = _json_sha256({"catalog_sha256": catalog_digest, "condition": condition,
                    "seed": None if condition == "clean" else seed, "mixtures": mixtures})
                for arm in ARMS:
                    key = (seed, arm)
                    score_rows.extend(_recording_rows(contract, state_by_arm[key], rows, features, mixtures,
                                                      condition, view_hash, view_lineage, hashes[key]))
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    return {"freeze_sha256": freeze_sha256, "catalog_sha256": catalog_digest,
            "recording_scores": score_rows,
            "summary": summarize_bound_selection_grid(score_rows, expected_parent_ids=frozenset(index))}
