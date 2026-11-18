"""Generated-WAV training bridge; no dataset loader or research acceptance rule."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import io
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import tomllib
import wave

import numpy as np
import torch

from argus.audio.noise_augmentation import mix_waveforms_at_snr as mix_at_snr
from argus.audio.noise_lineage import (
    ParentNoiseRecording, slice_parent_safe_noise_windows, verify_noise_split_isolation,
)
from argus.data.leakage import RecordingIdentity, STRICT_DG, validate_derivative_records
from argus.features.logmel import FeatureSpec, load_feature_spec
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.compact_cnn import (
    SECTION_TO_CLASS, CompactSectionEncoder, _array_sha256, fit_spectral_standardizer,
)
from argus.models.compact_cnn_development import train_streaming_compact_cnn
from argus.models.matched_reference_b5 import (
    _model_hash, authorize_batch_operation, clean_feature_sha256, validate_clean_window_batch,
)
from argus.models.matched_reference_comparison import (
    COHORT_ROLES, ComparisonCohorts, ComparisonSmokeSpec, compare_matched_reference_cohorts,
    load_comparison_smoke_spec, validate_comparison_cohorts,
)
from argus.models.matched_reference_training import PAIRED_SEEDS, _normalizer_hashes


CHECK_ID = "b5-matched-reference-augmentation-bridge-v1"
SCOPE = {"mode": "generated_waveform_training_only", "real_data_execution_enabled": False,
         "evaluate_noisy_selection": False, "scientific_acceptance_evaluated": False}
RECIPE = {"paired_seeds": list(PAIRED_SEEDS), "fixed_epochs": 12,
          "augmentation_probability": 0.5, "snr_db": [-6.0, 0.0, 6.0, 12.0]}
SOURCE_PATHS = {
    "bridge_component": "src/argus/models/matched_reference_augmentation.py",
    "bridge_cli": "scripts/run_matched_reference_augmentation_smoke.py",
    "comparison_config": "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml",
    "comparison_component": "src/argus/models/matched_reference_comparison.py",
    "training_parity_component": "src/argus/models/matched_reference_training.py",
    "trainer": "src/argus/models/compact_cnn_development.py",
    "encoder": "src/argus/models/compact_cnn.py",
    "feature_config": "configs/preprocessing/mimii_due_pump_features_v1.toml",
    "feature_component": "src/argus/features/logmel.py",
    "logmel_component": "src/argus/features/logmel_cache.py",
    "mixer": "src/argus/audio/noise_augmentation.py",
    "noise_lineage": "src/argus/audio/noise_lineage.py",
}


@dataclass(frozen=True)
class AugmentationBridgeSpec:
    comparison: ComparisonSmokeSpec
    features: FeatureSpec
    source_hashes: Mapping[str, str]
    configuration_sha256: str


@dataclass(frozen=True)
class WaveformParent:
    identity: RecordingIdentity
    wav_bytes: bytes


@dataclass(frozen=True)
class NoiseParent:
    identity: ParentNoiseRecording
    wav_bytes: bytes


@dataclass(frozen=True)
class WaveformFixtures:
    cohorts: Mapping[str, tuple[WaveformParent, ...]]
    training_noise: NoiseParent
    reserved_noise: NoiseParent


def load_augmentation_bridge_spec(path: Path, root: Path) -> AugmentationBridgeSpec:
    resolved = path.resolve()
    if resolved.suffix.lower() != ".toml" or any(
        resolved.is_relative_to((root / name).resolve()) for name in ("data", "results", "outputs")
    ):
        raise ValueError("Bridge configuration must be TOML outside data/results/outputs")
    raw = resolved.read_bytes()
    payload = tomllib.loads(raw.decode("utf-8"))
    if (set(payload) != {"schema_version", "check_id", "scope", "recipe", "sources"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or payload["check_id"] != CHECK_ID or payload["scope"] != SCOPE
            or any(type(payload["scope"][key]) is not bool for key in SCOPE if key != "mode")
            or payload["recipe"] != RECIPE
            or any(type(seed) is not int for seed in payload["recipe"]["paired_seeds"])
            or type(payload["recipe"]["fixed_epochs"]) is not int
            or type(payload["recipe"]["augmentation_probability"]) is not float
            or any(type(snr) is not float for snr in payload["recipe"]["snr_db"])):
        raise ValueError("Generated bridge scope or fixed recipe drifted")
    sources = payload["sources"]
    if set(sources) != {f"{key}_{suffix}" for key in SOURCE_PATHS for suffix in ("path", "sha256")}:
        raise ValueError("Unexpected bridge source bindings")
    hashes = {}
    for key, relative in SOURCE_PATHS.items():
        source = (root / relative).resolve()
        if (sources[f"{key}_path"] != relative or not source.is_relative_to(root.resolve())
                or hashlib.sha256(source.read_bytes()).hexdigest() != sources[f"{key}_sha256"]):
            raise ValueError("Bridge source path or SHA-256 mismatch")
        hashes[relative] = sources[f"{key}_sha256"]
    return AugmentationBridgeSpec(
        load_comparison_smoke_spec(root / SOURCE_PATHS["comparison_config"], root),
        load_feature_spec(root / SOURCE_PATHS["feature_config"], root),
        MappingProxyType(hashes), hashlib.sha256(raw).hexdigest(),
    )


def _wav_bytes(samples: np.ndarray) -> bytes:
    pcm = np.rint(np.asarray(samples) * 32768).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16000, len(pcm), "NONE", "not compressed"))
        writer.writeframes(pcm.tobytes())
    return stream.getvalue()


def _decode(payload: bytes, expected_sha256: str, count: int) -> np.ndarray:
    if not isinstance(payload, bytes) or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Generated parent byte SHA-256 mismatch")
    with wave.open(io.BytesIO(payload), "rb") as reader:
        if (reader.getparams()[:4] != (1, 2, 16000, count)
                or reader.getcomptype() != "NONE"):
            raise ValueError("Generated WAV sample count or format changed")
        pcm = reader.readframes(count)
    if len(pcm) != count * 2:
        raise ValueError("Generated WAV is truncated")
    values = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if _wav_bytes(values) != payload:
        raise ValueError("Generated WAV must have canonical complete PCM bytes")
    values.setflags(write=False)
    return values


def generate_waveform_fixtures() -> WaveformFixtures:
    """Create canonical 10-second PCM16 tones and independent 20-second noise WAVs."""
    time = np.arange(160000, dtype=np.float64) / 16000
    cohorts = {}
    for name, role in COHORT_ROLES.items():
        parents = []
        conditions = ("normal", "anomaly") if name == "selection" else ("normal",)
        for section in SECTION_TO_CLASS:
            for condition in conditions:
                identifier = f"synthetic:waveform:{name}:{section}:{condition}"
                phase = {"training": 0.0, "calibration": 0.2, "selection": 0.4}[name]
                frequency = 233 + 117 * int(section) + 31 * (condition == "anomaly")
                samples = 0.35 * np.sin(2 * np.pi * frequency * time + phase)
                samples += 0.1 * np.sin(2 * np.pi * (frequency + 444) * time + 0.35)
                payload = _wav_bytes(samples)
                identity = RecordingIdentity(
                    identifier, identifier + ".generated-wav", hashlib.sha256(payload).hexdigest(),
                    section, "source", "synthetic", "synthetic", condition,
                    f"synthetic-session:{name}:{section}:{condition}", "none", role,
                    "fit" if name == "training" else "development",
                )
                parents.append(WaveformParent(identity, payload))
        cohorts[name] = tuple(parents)
    noises = []
    for index, role in enumerate(("augmentation_noise_train_only", "augmentation_noise_eval_only")):
        values = np.random.default_rng(20261111 + index).normal(size=320000)
        values *= 0.8 / np.max(np.abs(values))
        payload = _wav_bytes(values)
        noises.append(NoiseParent(ParentNoiseRecording(
            f"synthetic:noise:{index}", hashlib.sha256(payload).hexdigest(),
            f"synthetic:archive:{index}", 16000, 320000, role,
        ), payload))
    return WaveformFixtures(MappingProxyType(cohorts), *noises)


def _parent_rows(parent: RecordingIdentity) -> tuple[dict[str, object], ...]:
    return tuple({
        "artifact_id": f"{parent.file_id}:window:{index}", "artifact_kind": "window",
        "parent_file_id": parent.file_id, "parent_file_sha256": parent.file_sha256,
        "parent_recording_lineage": parent.parent_recording_lineage,
        "inherited_split_role": parent.split_role, "inherited_access_class": parent.access_class,
        "section": parent.section, "domain": parent.domain, "condition_label": parent.condition_label,
        "label": int(parent.condition_label == "anomaly"), "window_index": index,
        "start_sample": index * 32000, "end_sample": (index + 1) * 32000,
        "input_condition": "clean", "augmentation_applied": False,
    } for index in range(5))


def prepare_waveform_cohorts(spec: AugmentationBridgeSpec, fixtures: WaveformFixtures):
    """Validate every role and pairwise parent boundary before WAV decoding/features."""
    if set(fixtures.cohorts) != set(COHORT_ROLES):
        raise ValueError("Generated waveform cohorts are incomplete")
    identities = []
    for name, role in COHORT_ROLES.items():
        parents = fixtures.cohorts[name]
        expected = {(section, condition) for section in SECTION_TO_CLASS
                    for condition in (("normal", "anomaly") if name == "selection" else ("normal",))}
        if len(parents) != len(expected) or {(p.identity.section, p.identity.condition_label) for p in parents} != expected:
            raise ValueError("Generated cohort must cover the fixed section/class grid")
        if any(len({getattr(p.identity, field) for p in parents}) != len(parents)
               for field in ("file_id", "file_sha256", "parent_recording_lineage")):
            raise ValueError("Generated cohort has duplicate parent identities")
        for parent in parents:
            item = parent.identity
            if (item.split_role != role or item.domain != "source"
                    or not item.file_id.startswith("synthetic:waveform:")
                    or not item.parent_recording_lineage.startswith("synthetic-session:")
                    or item.access_class != ("fit" if name == "training" else "development")):
                raise ValueError("Forbidden role or invalid generated parent provenance")
        # All machine cohorts pass the shared lineage guard before any WAV is decoded.
        validate_derivative_records(
            spec.comparison.contract.leakage,
            {p.identity.file_id: p.identity for p in parents},
            tuple(row for p in parents for row in _parent_rows(p.identity)),
            operation="development_cache_write", protocol_family=STRICT_DG,
        )
        identities.append(parents)
    for index, left in enumerate(identities):
        for right in identities[index + 1:]:
            for field in ("file_id", "file_sha256", "parent_recording_lineage"):
                if {getattr(p.identity, field) for p in left} & {getattr(p.identity, field) for p in right}:
                    raise ValueError("Generated cohorts have overlapping parent identities")
    noise_arrays = []
    for noise, role in zip((fixtures.training_noise, fixtures.reserved_noise),
                           ("augmentation_noise_train_only", "augmentation_noise_eval_only"), strict=True):
        item = noise.identity
        if (item.assigned_role != role or not item.noise_id.startswith("synthetic:noise:")
                or not item.archive_group_id.startswith("synthetic:archive:")
                or item.sample_rate_hz != 16000 or item.total_samples != 320000):
            raise ValueError("Invalid generated noise role or parent metadata")
    if fixtures.training_noise.identity.noise_id == fixtures.reserved_noise.identity.noise_id:
        raise ValueError("Noise parent IDs overlap")
    verify_noise_split_isolation(
        slice_parent_safe_noise_windows(fixtures.training_noise.identity),
        slice_parent_safe_noise_windows(fixtures.reserved_noise.identity),
    )
    for noise in (fixtures.training_noise, fixtures.reserved_noise):
        noise_arrays.append(_decode(noise.wav_bytes, noise.identity.file_sha256, 320000))
    batches, waveforms = {}, {}
    kernel = make_logmel_kernel(spec.features)
    for name, parents in fixtures.cohorts.items():
        index = {p.identity.file_id: p.identity for p in parents}
        rows = tuple(row for p in parents for row in _parent_rows(p.identity))
        validate_derivative_records(spec.comparison.contract.leakage, index, rows,
                                    operation="development_cache_write", protocol_family=STRICT_DG)
        decoded = {p.identity.file_id: _decode(p.wav_bytes, p.identity.file_sha256, 160000) for p in parents}
        matrix = np.stack([extract_logmel_matrix(
            decoded[row["parent_file_id"]][row["start_sample"]:row["end_sample"]], spec.features, kernel,
        ).astype(np.float32) for row in rows])
        batches[name] = validate_clean_window_batch(
            spec.comparison.contract, matrix, rows, parents=index,
            parent_bytes={p.identity.file_id: p.wav_bytes for p in parents},
            parent_sample_counts={key: len(value) for key, value in decoded.items()},
            expected_features_sha256=clean_feature_sha256(matrix),
        )
        waveforms.update(decoded)
    cohorts = ComparisonCohorts(**batches)
    validate_comparison_cohorts(spec.comparison.contract, cohorts)
    return cohorts, MappingProxyType(waveforms), noise_arrays[0]


class GeneratedEpochProvider:
    """Mix verified full training parents, then frame in the clean cohort's order."""

    def __init__(self, spec, cohorts, fixtures, waveforms, noise, seed, *, probability=0.5):
        if (type(seed) is not int or seed not in PAIRED_SEEDS
                or type(probability) is not float or probability not in (0.0, 0.5)):
            raise ValueError("Generated provider requires a paired seed and fixed fixture probability")
        self.spec, self.cohorts, self.fixtures = spec, cohorts, fixtures
        self.waveforms, self.noise, self.seed, self.probability = waveforms, noise, seed, probability
        self.identities = validate_comparison_cohorts(spec.comparison.contract, cohorts)
        self.training_parents = tuple(fixtures.cohorts["training"])
        self.noise_parent = fixtures.training_noise.identity
        expected_rows = tuple({**row, "parent_sample_count": 160000}
                              for parent in self.training_parents for row in _parent_rows(parent.identity))
        if expected_rows != tuple(dict(row) for row in cohorts.training.rows):
            raise ValueError("Generated provider parents differ from clean training lineage")
        for parent in self.training_parents:
            item = parent.identity
            decoded = _decode(parent.wav_bytes, item.file_sha256, 160000)
            if item.file_id not in waveforms or not np.array_equal(decoded, waveforms[item.file_id]):
                raise ValueError("Generated training waveform differs from verified parent bytes")
        if (self.noise_parent.assigned_role != "augmentation_noise_train_only"
                or not np.array_equal(noise, _decode(fixtures.training_noise.wav_bytes,
                                                    self.noise_parent.file_sha256, 320000))):
            raise ValueError("Generated noise waveform differs from verified training parent")
        self.wave_hashes = {key: _array_sha256(key, value, "<f4") for key, value in waveforms.items()}
        self.noise_hash = _array_sha256("noise", noise, "<f4")
        self.kernel = make_logmel_kernel(spec.features)
        self.epochs = []

    def checkpoint(self):
        if validate_comparison_cohorts(self.spec.comparison.contract, self.cohorts) != self.identities:
            raise ValueError("Generated cohort changed")
        if (set(self.waveforms) != set(self.wave_hashes)
                or any(_array_sha256(key, value, "<f4") != self.wave_hashes[key] for key, value in self.waveforms.items())
                or _array_sha256("noise", self.noise, "<f4") != self.noise_hash):
            raise ValueError("Generated waveform snapshot changed")

    def __call__(self, epoch):
        self.checkpoint()
        if type(epoch) is not int or epoch != len(self.epochs) or not 0 <= epoch < 12:
            raise ValueError("Generated provider epoch order changed")
        values = self.cohorts.training.features.copy()
        provenance = []
        for parent in self.training_parents:
            item = parent.identity
            digest = hashlib.sha256(f"{self.seed}:{epoch}:{item.file_id}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            apply = bool(rng.random() < self.probability)
            row = {"parent_file_id": item.file_id, "parent_file_sha256": item.file_sha256,
                   "inherited_split_role": item.split_role, "epoch": epoch,
                   "augmentation_applied": apply, "noise_parent_id": None,
                   "noise_parent_sha256": None, "noise_archive_id": None,
                   "noise_inherited_role": None, "noise_start_sample": None, "noise_end_sample": None,
                   "requested_snr_db": None, "achieved_snr_db": None, "absolute_snr_error_db": None,
                   "shared_gain": None, "peak_after_mix": None}
            waveform = self.waveforms[item.file_id]
            if apply:
                snr = float(rng.choice(RECIPE["snr_db"]))
                start = int(rng.integers(0, len(self.noise) - len(waveform) + 1))
                mixed = mix_at_snr(waveform, self.noise[start:start + len(waveform)], snr)
                if mixed.absolute_snr_error_db > 1e-5 or mixed.peak_after_shared_gain > 0.99:
                    raise ValueError("Generated mix failed SNR or peak bounds")
                waveform = mixed.mixture
                noise = self.noise_parent
                row.update(noise_parent_id=noise.noise_id, noise_parent_sha256=noise.file_sha256,
                           noise_archive_id=noise.archive_group_id, noise_inherited_role=noise.assigned_role,
                           noise_start_sample=start, noise_end_sample=start + len(waveform),
                           requested_snr_db=snr, achieved_snr_db=mixed.achieved_snr_db,
                           absolute_snr_error_db=mixed.absolute_snr_error_db,
                           shared_gain=mixed.shared_post_mix_gain, peak_after_mix=mixed.peak_after_shared_gain)
                for position, window in enumerate(self.cohorts.training.rows):
                    if window["parent_file_id"] == item.file_id:
                        values[position] = extract_logmel_matrix(
                            waveform[window["start_sample"]:window["end_sample"]], self.spec.features, self.kernel,
                        ).astype(np.float32)
            row["view_waveform_sha256"] = _array_sha256("training_view", waveform, "<f4")
            provenance.append(row)
        self.checkpoint()
        if values.shape != self.cohorts.training.features.shape or not np.all(np.isfinite(values)):
            raise ValueError("Generated epoch features are invalid")
        self.epochs.append({"epoch_index": epoch, "features_sha256": clean_feature_sha256(values),
                            "window_lineage_sha256": self.cohorts.training.lineage_sha256,
                            "parents": provenance})
        return values


def train_generated_pair(spec, cohorts, fixtures, waveforms, noise, seed, *, return_comparison=False):
    provider = GeneratedEpochProvider(spec, cohorts, fixtures, waveforms, noise, seed)
    authorize_batch_operation(spec.comparison.contract, cohorts.training, "model_fitting")
    authorize_batch_operation(spec.comparison.contract, cohorts.training, "normalization_fitting")
    authorize_batch_operation(spec.comparison.contract, cohorts.training, "training_augmentation_input")
    model_spec = replace(spec.comparison.contract.model, random_seed=seed)
    standardizer = fit_spectral_standardizer(cohorts.training.features, model_spec.time_frames, model_spec.mel_bins)
    standardizer.mean.setflags(write=False)
    standardizer.scale.setflags(write=False)
    normalizer_hashes = _normalizer_hashes(standardizer)
    indices = np.arange(len(cohorts.training.rows), dtype=np.int64)
    indices.setflags(write=False)
    labels = np.array([SECTION_TO_CLASS[row["section"]] for row in cohorts.training.rows], dtype=np.int64)
    label_hash = _array_sha256("section_labels", labels, "<i8")

    def checkpoint(*args):
        provider.checkpoint()
        if (_normalizer_hashes(standardizer) != normalizer_hashes
                or _array_sha256("section_labels", labels, "<i8") != label_hash):
            raise ValueError("Training normalizer or ordered labels changed")

    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            initial = _model_hash(CompactSectionEncoder(model_spec), standardizer)
            trained = tuple(train_streaming_compact_cnn(
                cohorts.training.features, indices, labels, standardizer, model_spec,
                progress=checkpoint, epoch_training_features=hook,
            ) for hook in (None, provider))
            checkpoint()
            if len(provider.epochs) != model_spec.fixed_epochs:
                raise ValueError("Generated provider has incomplete epoch evidence")
            for arm in trained:
                if (arm.standardizer is not standardizer or not arm.gradient_finite
                        or arm.loss_curve.shape != (model_spec.fixed_epochs,) or not np.isfinite(arm.loss_curve).all()
                        or _model_hash(arm.model, standardizer) != arm.model_fingerprint_sha256
                        or arm.model_fingerprint_sha256 == initial):
                    raise ValueError("Generated trained state is incomplete or invalid")
            comparison = compare_matched_reference_cohorts(spec.comparison.contract, cohorts, *(arm.model for arm in trained))
            if _normalizer_hashes(comparison.pair.standardizer) != normalizer_hashes:
                raise ValueError("Training and clean-reference normalizer bytes differ")
            checkpoint()
            receipt = {"seed": seed, "initial_model_sha256": initial, "normalizer_hashes": normalizer_hashes,
                    "reference_input_condition": "clean", "reference_training_features_sha256": cohorts.training.features_sha256,
                    "provider_epochs": provider.epochs,
                    "arms": [{"arm_id": reference.arm_id, "model_sha256": arm.model_fingerprint_sha256,
                              "loss_curve": arm.loss_curve.tolist(), "loss_curve_sha256": arm.loss_curve_sha256,
                              "reference_sha256": reference.references_sha256,
                              "calibration": dict(threshold), "selection_recording_scores": [dict(row) for row in scores]}
                             for arm, reference, threshold, scores in zip(trained, comparison.pair.arms,
                                 comparison.thresholds, comparison.selection_scores.rows_by_arm, strict=True)]}
            return (receipt, comparison) if return_comparison else receipt
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)


def run_augmentation_bridge_smoke(spec: AugmentationBridgeSpec) -> dict[str, object]:
    from argus.models.matched_reference_preflight import inspect_b5_software_preflight
    preflight = inspect_b5_software_preflight(spec.comparison.contract.leakage.repository_root)
    fixtures = generate_waveform_fixtures()
    cohorts, waveforms, noise = prepare_waveform_cohorts(spec, fixtures)
    checks = [train_generated_pair(spec, cohorts, fixtures, waveforms, noise, seed) for seed in PAIRED_SEEDS]
    return {"schema_version": 1, "check_id": CHECK_ID, "status": "SYNTHETIC_AUGMENTATION_BRIDGE_COMPLETED",
            "evidence_kind": "generated_waveform_software_mechanics_only", "scope": SCOPE,
            "recipe": RECIPE, "configuration_sha256": spec.configuration_sha256,
            "software_preflight": preflight,
            "source_hashes": {**dict(spec.comparison.source_hashes), **dict(spec.source_hashes)}, "gate0_passed": False,
            "real_data_query_count": 0, "reserved_generated_noise_scored": False,
            "cohorts": [{"name": name, "parent_count": len(fixtures.cohorts[name]),
                         "window_count": len(getattr(cohorts, name).rows),
                         "features_sha256": getattr(cohorts, name).features_sha256,
                         "window_lineage": [dict(row) for row in getattr(cohorts, name).rows]}
                        for name in COHORT_ROLES], "paired_checks": checks}
