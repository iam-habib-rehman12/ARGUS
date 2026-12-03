"""Fit and freeze B5 pairs from caller-authorized training and calibration buffers."""

from dataclasses import asdict, dataclass, replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Callable
import wave

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import (
    WINDOW_SAMPLES, RECORDING_WINDOWS, verify_machine_waveform_buffer,
)
from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.data.leakage import STRICT_DG, validate_derivative_records, validate_development_identity
from argus.features.logmel import FeatureSpec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.governance.b5_input_admission import _canonical
from argus.governance.b5_training_noise_verification import plan_training_mix, verify_training_noise_buffer
from argus.governance.matched_reference_admitted_packages import (
    AdmittedPackages, MachineParent, NoiseParent, _pinned_object,
)
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.compact_cnn import (
    SECTION_TO_CLASS, CompactSectionEncoder, SectionReference, SpectralStandardizer,
    _fingerprint_model, _reference_fingerprint, fit_spectral_standardizer,
)
from argus.models.compact_cnn_development import train_streaming_compact_cnn
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_b5 import (
    CleanWindowBatch, MatchedReferenceContract, _check_batch, _check_pair_state,
    _lineage_sha256, _model_hash, authorize_batch_operation, clean_feature_sha256,
    fit_matched_clean_references, fit_matched_normal_thresholds, score_matched_clean_windows,
)
from argus.models.matched_reference_training import PAIRED_SEEDS, _normalizer_hashes


TRAIN_ROLE = "model_train_source_normal"
CALIBRATION_ROLE = "threshold_calibration_source"
SELECTION_ROLE = "model_selection_source"
FIT_OPERATIONS = {
    TRAIN_ROLE: "model_fitting",
    CALIBRATION_ROLE: "normal_only_threshold_fitting",
}
ARMS = ("control", "treatment")
FREEZE_NAME = "freeze.json"
RUNNER_ID = "b5-paired-fit-freeze-v1"


@dataclass(frozen=True)
class FrozenArmState:
    seed: int
    arm: str
    encoder: CompactSectionEncoder
    standardizer: SpectralStandardizer
    references: tuple[SectionReference, ...]
    threshold: MappingProxyType


@dataclass(frozen=True)
class FitInputs:
    training: CleanWindowBatch
    calibration: CleanWindowBatch
    training_pcm: tuple[np.ndarray, ...]
    training_noise: tuple[NoiseParent, ...]
    noise_pcm: MappingProxyType
    admission_grant_id: str


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_panel(
    contract: MatchedReferenceContract, packages: AdmittedPackages,
) -> tuple[dict[str, list[MachineParent]], tuple[NoiseParent, ...]]:
    cohorts = {key: [] for key in (*FIT_OPERATIONS, SELECTION_ROLE)}
    known_lineage = set()
    all_ids, all_bytes = set(), set()
    for parent in packages.machine_parents:
        item = parent.identity
        if item.split_role not in cohorts or item.section not in SECTION_TO_CLASS:
            raise ValueError("Machine parent outside the fixed B5 development panel")
        operation = FIT_OPERATIONS.get(item.split_role, "model_comparison")
        validate_development_identity(item, operation=operation)
        if item.file_id in all_ids or item.file_sha256 in all_bytes:
            raise ValueError("Machine panel contains duplicate parent IDs or bytes")
        all_ids.add(item.file_id)
        all_bytes.add(item.file_sha256)
        cohorts[item.split_role].append(parent)
    for role, members in cohorts.items():
        required_labels = ("normal", "anomaly") if role == SELECTION_ROLE else ("normal",)
        if {(row.identity.section, row.identity.condition_label) for row in members} != {
            (section, label) for section in SECTION_TO_CLASS for label in required_labels
        }:
            raise ValueError("Machine panel is missing a required section or condition")
        lineages = {row.identity.parent_recording_lineage for row in members}
        lineages -= contract.leakage.unknown_lineage_values
        if lineages & known_lineage:
            raise ValueError("Known machine parent lineage spans cohort roles")
        known_lineage.update(lineages)
        members.sort(key=lambda parent: parent.identity.file_id)

    noise_by_role = {TRAIN_NOISE_ROLE: [], EVAL_NOISE_ROLE: []}
    for parent in packages.noise_parents:
        if parent.pool_role not in noise_by_role:
            raise ValueError("Unexpected noise role")
        noise_by_role[parent.pool_role].append(parent)
    train, reserved = noise_by_role[TRAIN_NOISE_ROLE], noise_by_role[EVAL_NOISE_ROLE]
    if not train or not any(parent.eligible for parent in reserved) or not all(parent.eligible for parent in train):
        raise ValueError("Training or reserved noise declarations are incomplete")
    for key in ("file_id", "file_sha256", "archive_sha256"):
        if {getattr(parent, key) for parent in train} & {getattr(parent, key) for parent in reserved}:
            raise ValueError("Training and reserved noise declarations overlap")
    if (len({parent.file_id for parent in train}) != len(train)
            or len({parent.file_sha256 for parent in train}) != len(train)
            or all_bytes & {parent.file_sha256 for parent in (*train, *reserved)}):
        raise ValueError("Machine or training-noise parent bytes are duplicated")
    return cohorts, tuple(sorted(train, key=lambda parent: parent.repository_relative_path))


def _pcm(raw: bytes) -> np.ndarray:
    with wave.open(BytesIO(raw), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


def _features_for_parent(samples: np.ndarray, features: FeatureSpec, kernel, destination: np.ndarray) -> None:
    for index in range(RECORDING_WINDOWS):
        start = index * WINDOW_SAMPLES
        destination[index] = extract_logmel_matrix(samples[start:start + WINDOW_SAMPLES], features, kernel)


def _prepare_machine_batch(contract, feature_spec, kernel, packages, members, operation, read_machine,
                           *, retain_pcm=False):
    index = {parent.identity.file_id: parent.identity for parent in members}
    rows = tuple(row for parent in members for row in _parent_rows(parent.identity))
    validate_derivative_records(contract.leakage, index, rows, operation="development_cache_write",
                                protocol_family=STRICT_DG)
    matrix = np.empty((len(rows), contract.model.time_frames, contract.model.mel_bins), dtype=np.float32)
    counts, pcm = {}, []
    for position, parent in enumerate(members):
        raw = read_machine(parent)
        checked = verify_machine_waveform_buffer(packages, file_id=parent.identity.file_id,
                                                 operation=operation, wav_bytes=raw)
        samples = _pcm(raw)
        counts[parent.identity.file_id] = checked.sample_count
        start = position * RECORDING_WINDOWS
        _features_for_parent(samples.astype(np.float32) / 32768, feature_spec, kernel,
                             matrix[start:start + RECORDING_WINDOWS])
        if retain_pcm:
            pcm.append(samples)
    matrix.setflags(write=False)
    immutable = tuple(MappingProxyType({**row, "parent_sample_count": counts[row["parent_file_id"]]}) for row in rows)
    batch = CleanWindowBatch(
        matrix, immutable, clean_feature_sha256(matrix), _lineage_sha256(immutable), frozenset(index),
        frozenset(item.file_sha256 for item in index.values()),
        frozenset(item.parent_recording_lineage for item in index.values()) - contract.leakage.unknown_lineage_values,
    )
    _check_batch(batch)
    return batch, tuple(pcm)


def prepare_fit_inputs(
    contract: MatchedReferenceContract, feature_spec: FeatureSpec, packages: AdmittedPackages,
    *, read_machine: Callable[[MachineParent], bytes], read_training_noise: Callable[[NoiseParent], bytes],
) -> FitInputs:
    """Check all roles first, then read only fit inputs through the supplied readers."""
    cohorts, train_noise = _validate_panel(contract, packages)
    kernel = make_logmel_kernel(feature_spec)
    batches = {}
    train_pcm = ()
    for role, operation in FIT_OPERATIONS.items():
        batches[role], pcm = _prepare_machine_batch(contract, feature_spec, kernel, packages, cohorts[role],
                                                    operation, read_machine, retain_pcm=role == TRAIN_ROLE)
        if role == TRAIN_ROLE:
            train_pcm = pcm
    noise_samples = {}
    for parent in train_noise:
        raw = read_training_noise(parent)
        verify_training_noise_buffer(parent, raw)
        noise_samples[parent.file_id] = _pcm(raw)
    return FitInputs(batches[TRAIN_ROLE], batches[CALIBRATION_ROLE], train_pcm,
                     train_noise, MappingProxyType(noise_samples), packages.grant_id)


def _fit_seed(contract, feature_spec, inputs, seed):
    spec = replace(contract.model, random_seed=seed)
    training = inputs.training
    authorize_batch_operation(contract, training, "model_fitting")
    authorize_batch_operation(contract, training, "normalization_fitting")
    authorize_batch_operation(contract, training, "training_augmentation_input")
    standardizer = fit_spectral_standardizer(training.features, spec.time_frames, spec.mel_bins)
    standardizer.mean.setflags(write=False)
    standardizer.scale.setflags(write=False)
    labels = np.asarray([SECTION_TO_CLASS[row["section"]] for row in training.rows], dtype=np.int64)
    indices = np.arange(len(labels), dtype=np.int64)
    kernel = make_logmel_kernel(feature_spec)
    lineage = BytesIO()
    epoch_count = 0
    augmentation_count = 0

    def augmented_epoch(epoch: int) -> np.ndarray:
        nonlocal epoch_count, augmentation_count
        if epoch != epoch_count:
            raise ValueError("Training augmentation epoch order changed")
        epoch_count += 1
        values = training.features.copy()
        for position, samples in enumerate(inputs.training_pcm):
            start = position * RECORDING_WINDOWS
            row = training.rows[start]
            plan = plan_training_mix(inputs.training_noise, seed=seed, epoch=epoch,
                                     machine_file_id=row["parent_file_id"])
            if plan is None:
                continue
            crop, snr = plan
            noise = inputs.noise_pcm[crop.parent_file_id][crop.start_sample:crop.end_sample]
            mixed = mix_waveforms_at_snr(samples.astype(np.float32) / 32768,
                                        noise.astype(np.float32) / 32768, snr)
            if mixed.absolute_snr_error_db > 1e-4 or mixed.peak_after_shared_gain > 0.99:
                raise ValueError("Augmentation violates the pinned SNR or peak rule")
            _features_for_parent(mixed.mixture, feature_spec, kernel, values[start:start + RECORDING_WINDOWS])
            lineage.write((_canonical({
                "seed": seed, "epoch": epoch, "machine_parent_id": row["parent_file_id"],
                "machine_parent_sha256": row["parent_file_sha256"], "noise_crop": asdict(crop),
                "requested_snr_db": snr, "achieved_snr_db": mixed.achieved_snr_db,
            }) + "\n").encode())
            augmentation_count += 1
        return values

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial_hash = _model_hash(CompactSectionEncoder(spec), standardizer)
        trained = tuple(train_streaming_compact_cnn(
            training.features, indices, labels, standardizer, spec, epoch_training_features=provider,
        ) for provider in (None, augmented_epoch))
    if epoch_count != spec.fixed_epochs:
        raise ValueError("Treatment epoch evidence is incomplete")
    for trained_arm in trained:
        if (not trained_arm.gradient_finite or trained_arm.standardizer is not standardizer
                or trained_arm.loss_curve.shape != (spec.fixed_epochs,)
                or not np.isfinite(trained_arm.loss_curve).all()
                or _model_hash(trained_arm.model, standardizer) != trained_arm.model_fingerprint_sha256):
            raise ValueError("Encoder training is incomplete or changed")
    pair = fit_matched_clean_references(contract, training, *(arm.model for arm in trained))
    if _normalizer_hashes(pair.standardizer) != _normalizer_hashes(standardizer):
        raise ValueError("Reference normalizer differs from training")
    thresholds = fit_matched_normal_thresholds(score_matched_clean_windows(pair, inputs.calibration))
    _check_pair_state(pair)
    return pair, thresholds, trained, initial_hash, augmentation_count, lineage.getvalue()


def _write_arm(directory, seed, arm, standardizer, threshold, trained) -> dict:
    arrays = {f"encoder.{name}": value.detach().cpu().numpy()
              for name, value in arm.model.state_dict().items()}
    arrays.update(normalizer_mean=standardizer.mean, normalizer_scale=standardizer.scale,
                  loss_curve=trained.loss_curve)
    ref_metadata = []
    for ref in arm.references:
        arrays[f"reference.{ref.section}.center"] = ref.center
        arrays[f"reference.{ref.section}.precision"] = ref.precision
        ref_metadata.append({"section": ref.section, "class_index": ref.class_index,
                             "training_embedding_count": ref.training_embedding_count})
    with BytesIO() as archive:
        np.savez(archive, allow_pickle=False, **arrays)
        raw = archive.getvalue()
    name = f"{seed}-{arm.arm_id}.npz"
    _write_exclusive(directory / name, raw)
    return {
        "seed": seed, "arm": arm.arm_id, "state_file": name, "state_sha256": _digest(raw),
        "encoder_sha256": arm.model_sha256, "reference_sha256": arm.references_sha256,
        "threshold": dict(threshold), "threshold_sha256": _digest(_canonical(dict(threshold)).encode()),
        "references": ref_metadata, "zero_scale_mel_count": standardizer.zero_scale_mel_count,
        "loss_curve_sha256": trained.loss_curve_sha256,
    }


def run_paired_fit(
    contract: MatchedReferenceContract, feature_spec: FeatureSpec, packages: AdmittedPackages,
    *, read_machine: Callable[[MachineParent], bytes], read_training_noise: Callable[[NoiseParent], bytes],
    destination: Path, binding: dict,
) -> dict:
    """Produce the six states and publish the freeze only after the complete fit."""
    if contract.model.fixed_epochs != 12:
        raise ValueError("The paired B5 fit requires 12 fixed epochs")
    binding = _canonical(binding)
    destination = destination.absolute()
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    _write_exclusive(destination / "debit.json", binding.encode())
    inputs = prepare_fit_inputs(contract, feature_spec, packages, read_machine=read_machine,
                                read_training_noise=read_training_noise)
    states, mixtures = [], []
    for seed in PAIRED_SEEDS:
        pair, thresholds, trained, initial, count, lineage = _fit_seed(contract, feature_spec, inputs, seed)
        lineage_name = f"{seed}-training-mixtures.jsonl"
        _write_exclusive(destination / lineage_name, lineage)
        mixtures.append({"seed": seed, "file": lineage_name, "sha256": _digest(lineage),
                         "count": count, "initial_encoder_sha256": initial})
        states.extend(_write_arm(destination, seed, arm, pair.standardizer, threshold, fit)
                      for arm, threshold, fit in zip(pair.arms, thresholds, trained, strict=True))
    record = {
        "schema_version": 1, "runner_id": RUNNER_ID, "status": "FROZEN",
        "binding": json.loads(binding), "admission_grant_id": inputs.admission_grant_id,
        "training_lineage_sha256": inputs.training.lineage_sha256,
        "calibration_lineage_sha256": inputs.calibration.lineage_sha256,
        "training_features_sha256": inputs.training.features_sha256,
        "calibration_features_sha256": inputs.calibration.features_sha256,
        "states": states, "training_mixtures": mixtures,
    }
    raw = _canonical(record).encode()
    prepared = destination / "freeze.prepared.json"
    _write_exclusive(prepared, raw)
    os.link(prepared, destination / FREEZE_NAME)
    return {"status": "FROZEN", "freeze_sha256": _digest(raw), "states": len(states)}


def _restore_arm(contract, raw: bytes, record: dict) -> FrozenArmState:
    with torch.random.fork_rng(devices=[]):
        model = CompactSectionEncoder(replace(contract.model, random_seed=record["seed"]))
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        values = {name: torch.from_numpy(arrays[f"encoder.{name}"]) for name in model.state_dict()}
        model.load_state_dict(values, strict=True)
        model.eval()
        standardizer = SpectralStandardizer(arrays["normalizer_mean"], arrays["normalizer_scale"],
                                             record["zero_scale_mel_count"])
        references = tuple(
            SectionReference(item["section"], item["class_index"],
                             arrays[f"reference.{item['section']}.center"],
                             arrays[f"reference.{item['section']}.precision"],
                             item["training_embedding_count"])
            for item in record["references"]
        )
        loss_curve = arrays["loss_curve"]
    threshold = record["threshold"]
    model_hash, loss_hash, _ = _fingerprint_model(model, standardizer, loss_curve)
    if (
        model_hash != record["encoder_sha256"] or loss_hash != record["loss_curve_sha256"]
        or _reference_fingerprint(references) != record["reference_sha256"]
        or _digest(_canonical(threshold).encode()) != record["threshold_sha256"]
        or threshold["arm_id"] != record["arm"] or threshold["input_condition"] != "clean"
        or threshold["reference_sha256"] != record["reference_sha256"]
        or threshold["maximum_normal_false_positive_rate"] != 0.1
        or not np.isfinite(threshold["threshold"])
    ):
        raise ValueError("Frozen arm fingerprints or calibration differ")
    for array in (standardizer.mean, standardizer.scale,
                  *(value for ref in references for value in (ref.center, ref.precision))):
        array.setflags(write=False)
    return FrozenArmState(record["seed"], record["arm"], model, standardizer, references,
                          MappingProxyType(threshold))


def verify_paired_freeze(
    contract: MatchedReferenceContract, directory: Path, *, freeze_sha256: str, expected_binding: dict,
) -> tuple[FrozenArmState, ...]:
    """Require the exact published six-state freeze before any evaluation caller uses it."""
    directory = directory.absolute()

    def read(name: str, digest: str) -> bytes:
        path = directory / name
        _unredirected(path)
        raw = path.read_bytes()
        if _digest(raw) != digest:
            raise ValueError(f"Frozen artifact digest differs: {name}")
        return raw

    freeze = _pinned_object(read(FREEZE_NAME, freeze_sha256), freeze_sha256, "Freeze")
    if (freeze.get("schema_version") != 1 or freeze.get("runner_id") != RUNNER_ID
            or freeze.get("status") != "FROZEN"
            or _canonical(freeze.get("binding")) != _canonical(expected_binding)):
        raise ValueError("Frozen batch does not match the expected run binding")
    grid = [(seed, arm) for seed in PAIRED_SEEDS for arm in ARMS]
    if ([(item["seed"], item["arm"]) for item in freeze["states"]] != grid
            or [item["seed"] for item in freeze["training_mixtures"]] != list(PAIRED_SEEDS)):
        raise ValueError("Freeze requires all three paired seeds and six arm states")
    for item in freeze["training_mixtures"]:
        name = f"{item['seed']}-training-mixtures.jsonl"
        if item["file"] != name:
            raise ValueError("Frozen mixture lineage file name differs")
        read(name, item["sha256"])
    states = []
    for item in freeze["states"]:
        name = f"{item['seed']}-{item['arm']}.npz"
        if item["state_file"] != name:
            raise ValueError("Frozen state file name differs")
        states.append(_restore_arm(contract, read(name, item["state_sha256"]), item))
    return tuple(states)
