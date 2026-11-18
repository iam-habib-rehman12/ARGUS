"""Synthetic clean-cache/identity-hook training parity for matched B5 scoring.

No waveform augmentation, dataset loader or scientific success rule is exposed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import tomllib

import numpy as np
import torch

from argus.data.leakage import HASH_PATTERN
from argus.models.compact_cnn import (
    SECTION_TO_CLASS, CompactSectionEncoder, SpectralStandardizer, TrainedCompactCnn,
    _array_sha256, fit_spectral_standardizer,
)
from argus.models.compact_cnn_development import train_streaming_compact_cnn
from argus.models.matched_reference_b5 import MatchedReferenceContract, _model_hash, authorize_batch_operation
from argus.models.matched_reference_comparison import (
    ComparisonCohorts, ComparisonSmokeSpec, MatchedComparison,
    compare_matched_reference_cohorts, generate_comparison_fixtures,
    load_comparison_smoke_spec, validate_comparison_cohorts,
)


PAIRED_SEEDS = (22082026, 22082027, 22082028)
SOURCE_PATHS = {
    "comparison_config": "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml",
    "comparison_component": "src/argus/models/matched_reference_comparison.py",
    "trainer": "src/argus/models/compact_cnn_development.py",
    "encoder": "src/argus/models/compact_cnn.py",
}
SCOPE = {
    "mode": "synthetic_training_parity_only", "train_synthetic_encoders": True,
    "real_data_execution_enabled": False, "apply_augmentation": False,
    "treatment_provider": "identity_clean_training_windows",
}


@dataclass(frozen=True)
class TrainingParitySpec:
    check_id: str
    comparison: ComparisonSmokeSpec
    source_hashes: Mapping[str, str]
    configuration_sha256: str


@dataclass(frozen=True)
class MatchedTrainingParity:
    seed: int
    initial_model_sha256: str
    trained: tuple[TrainedCompactCnn, TrainedCompactCnn]
    normalizer_hashes: Mapping[str, object]
    provider_epochs: tuple[Mapping[str, object], ...]
    comparison: MatchedComparison


def load_training_parity_spec(path: Path, root: Path) -> TrainingParitySpec:
    resolved = path.resolve()
    if resolved.suffix.lower() != ".toml" or any(
        resolved.is_relative_to((root / name).resolve()) for name in ("data", "results", "outputs")
    ):
        raise ValueError("Parity configuration must be TOML outside data/results/outputs")
    raw = resolved.read_bytes()
    payload = tomllib.loads(raw.decode("utf-8"))
    if (set(payload) != {"schema_version", "check_id", "scope", "sources", "training"}
            or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1
            or payload.get("check_id") != "b5-matched-reference-training-parity-v1"
            or payload.get("scope") != SCOPE
            or payload["scope"]["train_synthetic_encoders"] is not True
            or payload["scope"]["real_data_execution_enabled"] is not False
            or payload["scope"]["apply_augmentation"] is not False
            or payload.get("training") != {"paired_seeds": list(PAIRED_SEEDS), "override_recipe": False}
            or payload["training"]["override_recipe"] is not False
            or any(type(seed) is not int for seed in payload["training"]["paired_seeds"])):
        raise ValueError("Synthetic training parity scope or pairing drifted")
    sources = payload["sources"]
    if set(sources) != {f"{name}_{suffix}" for name in SOURCE_PATHS for suffix in ("path", "sha256")}:
        raise ValueError("Unexpected training parity source bindings")
    hashes = {}
    for name, relative in SOURCE_PATHS.items():
        expected = sources[f"{name}_sha256"]
        source = (root / relative).resolve()
        if (sources[f"{name}_path"] != relative or not source.is_relative_to(root.resolve())
                or not isinstance(expected, str) or not HASH_PATTERN.fullmatch(expected)):
            raise ValueError("Parity sources must name pinned repository code/configuration")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Training parity source SHA-256 mismatch")
        hashes[relative] = expected
    comparison = load_comparison_smoke_spec(root / SOURCE_PATHS["comparison_config"], root)
    return TrainingParitySpec(payload["check_id"], comparison, MappingProxyType(hashes), hashlib.sha256(raw).hexdigest())


def _normalizer_hashes(standardizer: SpectralStandardizer) -> dict[str, object]:
    return {
        "mean_sha256": _array_sha256("standardizer_mean", standardizer.mean, "<f8"),
        "scale_sha256": _array_sha256("standardizer_scale", standardizer.scale, "<f8"),
        "zero_scale_mel_count": standardizer.zero_scale_mel_count,
    }


def train_matched_reference_parity(
    contract: MatchedReferenceContract, cohorts: ComparisonCohorts, seed: int,
) -> MatchedTrainingParity:
    """Train two identical arms, one through the identity epoch-feature hook."""
    if type(seed) is not int or seed not in PAIRED_SEEDS:
        raise ValueError("Training parity requires a declared paired seed")
    identities = validate_comparison_cohorts(contract, cohorts)
    authorize_batch_operation(contract, cohorts.training, "model_fitting")
    authorize_batch_operation(contract, cohorts.training, "normalization_fitting")
    spec = replace(contract.model, random_seed=seed)
    standardizer = fit_spectral_standardizer(cohorts.training.features, spec.time_frames, spec.mel_bins)
    standardizer.mean.setflags(write=False)
    standardizer.scale.setflags(write=False)
    normalizer_hashes = _normalizer_hashes(standardizer)
    indices = np.arange(len(cohorts.training.rows), dtype=np.int64)
    labels = np.asarray([SECTION_TO_CLASS[row["section"]] for row in cohorts.training.rows], dtype=np.int64)
    indices.setflags(write=False)
    labels_sha256 = _array_sha256("training_section_labels", labels, "<i8")
    epochs = []

    def checkpoint() -> None:
        if validate_comparison_cohorts(contract, cohorts) != identities:
            raise ValueError("Training parity cohort bindings changed")
        if _normalizer_hashes(standardizer) != normalizer_hashes:
            raise ValueError("Training parity clean normalizer changed")
        if (_array_sha256("training_section_labels", labels, "<i8") != labels_sha256
                or not np.array_equal(indices, np.arange(len(cohorts.training.rows)))):
            raise ValueError("Training parity ordered indices or section labels changed")

    def identity_provider(epoch: int) -> np.ndarray:
        checkpoint()
        if type(epoch) is not int or epoch != len(epochs) or not 0 <= epoch < spec.fixed_epochs:
            raise ValueError("Identity provider epoch order changed")
        epochs.append(MappingProxyType({
            "epoch_index": epoch, "provider_mode": "identity_clean_training_windows",
            "fit_role": identities[0].role, "window_count": len(indices),
            "features_sha256": identities[0].features_sha256,
            "lineage_sha256": identities[0].lineage_sha256,
            "section_labels_sha256": labels_sha256,
            "augmentation_applied": False,
        }))
        return cohorts.training.features

    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            initial_hash = _model_hash(CompactSectionEncoder(spec), standardizer)
            trained = tuple(
                train_streaming_compact_cnn(
                    cohorts.training.features, indices, labels, standardizer, spec,
                    progress=lambda epoch, loss: checkpoint(),
                    epoch_training_features=provider,
                )
                for provider in (None, identity_provider)
            )
            checkpoint()
            for arm in trained:
                if (arm.standardizer is not standardizer or not arm.gradient_finite
                        or arm.loss_curve.shape != (spec.fixed_epochs,)
                        or not np.all(np.isfinite(arm.loss_curve))
                        or _model_hash(arm.model, standardizer) != arm.model_fingerprint_sha256
                        or arm.model_fingerprint_sha256 == initial_hash):
                    raise ValueError("Synthetic training state or complete-epoch evidence is invalid")
            control, treatment = trained
            if (len(epochs) != spec.fixed_epochs
                    or control.model_fingerprint_sha256 != treatment.model_fingerprint_sha256
                    or control.loss_curve_sha256 != treatment.loss_curve_sha256
                    or not np.array_equal(control.loss_curve, treatment.loss_curve)
                    or dict(control.learned_array_sha256) != dict(treatment.learned_array_sha256)):
                raise ValueError("Clean-cache and identity-hook training parity failed")
            comparison = compare_matched_reference_cohorts(contract, cohorts, control.model, treatment.model)
            if _normalizer_hashes(comparison.pair.standardizer) != normalizer_hashes:
                raise ValueError("Training/reference normalizer bytes differ")
            if (comparison.pair.arms[0].references_sha256 != comparison.pair.arms[1].references_sha256
                    or comparison.calibration_scores.records_by_arm[0] != comparison.calibration_scores.records_by_arm[1]
                    or comparison.selection_scores.records_by_arm[0] != comparison.selection_scores.records_by_arm[1]
                    or {key: value for key, value in comparison.thresholds[0].items() if key != "arm_id"}
                    != {key: value for key, value in comparison.thresholds[1].items() if key != "arm_id"}):
                raise ValueError("Identical training arms lost matched scoring parity")
            checkpoint()
            return MatchedTrainingParity(seed, initial_hash, trained, MappingProxyType(normalizer_hashes), tuple(epochs), comparison)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)


def run_training_parity_smoke(spec: TrainingParitySpec) -> dict[str, object]:
    cohorts = generate_comparison_fixtures(spec.comparison)
    checks = [train_matched_reference_parity(spec.comparison.contract, cohorts, seed) for seed in PAIRED_SEEDS]
    return {
        "schema_version": 1, "check_id": spec.check_id,
        "status": "SYNTHETIC_TRAINING_PARITY_COMPLETED",
        "evidence_kind": "synthetic_software_mechanics_only",
        "encoder_training_performed": True, "synthetic_training_only": True,
        "augmentation_applied": False, "real_data_execution_enabled": False,
        "scientific_acceptance_evaluated": False, "gate0_passed": False,
        "configuration_sha256": spec.configuration_sha256,
        "source_hashes": {**dict(spec.comparison.source_hashes), **dict(spec.source_hashes)},
        "cohorts": [
            {"name": identity.name, "role": identity.role,
             "synthetic_parent_count": len(identity.parent_ids), "synthetic_window_count": identity.window_count,
             "features_sha256": identity.features_sha256, "lineage_sha256": identity.lineage_sha256,
             "window_lineage": [dict(row) for row in getattr(cohorts, identity.name).rows]}
            for identity in checks[0].comparison.cohorts
        ],
        "paired_checks": [
            {"seed": check.seed, "fixed_epochs": spec.comparison.contract.model.fixed_epochs,
             "initial_model_sha256": check.initial_model_sha256,
             "normalizer_hashes": dict(check.normalizer_hashes),
             "provider_epochs": [dict(epoch) for epoch in check.provider_epochs],
             "exact_training_and_scoring_parity": True,
             "arms": [
                 {"arm_id": reference.arm_id, "training_path": path,
                  "model_sha256": trained.model_fingerprint_sha256,
                  "loss_curve_sha256": trained.loss_curve_sha256,
                  "loss_curve": trained.loss_curve.tolist(), "finite_gradients": trained.gradient_finite,
                  "learned_array_sha256": dict(trained.learned_array_sha256),
                  "reference_sha256": reference.references_sha256,
                  "calibration": dict(threshold),
                  "selection_recording_scores": [dict(row) for row in rows]}
                 for trained, reference, threshold, rows, path in zip(
                     check.trained, check.comparison.pair.arms, check.comparison.thresholds,
                     check.comparison.selection_scores.rows_by_arm, ("clean_cache", "identity_epoch_hook"), strict=True)
             ]}
            for check in checks
        ],
    }
