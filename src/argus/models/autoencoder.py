"""Normal-only dense feature autoencoder and Day 18 synthetic verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Mapping, Sequence
from dataclasses import dataclass
import warnings
from uuid import uuid4

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from argus.evaluation.metrics import roc_auc_binary


EXPECTED_VERSIONS = {"numpy": "2.3.5", "scikit_learn": "1.9.0"}
SECTIONS = ("00", "01", "02")


@dataclass(frozen=True)
class AutoencoderSpec:
    """Prospectively frozen B3 model and optimization settings."""

    repository_root: Path
    config_path: Path
    model_config_id: str
    feature_count: int
    hidden_layer_sizes: tuple[int, ...]
    bottleneck_layer_index: int
    bottleneck_width: int
    activation: str
    solver: str
    alpha: float
    batch_size: int
    learning_rate_init: float
    max_iter: int
    shuffle: bool
    tol: float
    n_iter_no_change: int
    beta_1: float
    beta_2: float
    epsilon: float
    random_seed_base: int
    section_seed_offsets: Mapping[str, int]
    smoke_seed_offset: int


@dataclass(frozen=True)
class AutoencoderSmokeSpec:
    """Day 18 synthetic-only input, acceptance, and output contract."""

    repository_root: Path
    config_path: Path
    experiment_id: str
    model_config_path: Path
    model_config_sha256: str
    feature_count: int
    latent_dimension: int
    train_normal_count: int
    diagnostic_normal_count: int
    diagnostic_shifted_count: int
    manifold_noise_standard_deviation: float
    shifted_feature_count: int
    shift_standard_deviations: float
    data_random_seed: int
    minimum_score_ratio: float
    minimum_roc_auc: float
    required_epochs: int
    report_path: Path


@dataclass(frozen=True)
class TrainingStandardizer:
    """Population mean/scale fitted from training-normal vectors only."""

    mean: np.ndarray
    scale: np.ndarray
    zero_scale_feature_count: int

    def transform(self, values: np.ndarray) -> np.ndarray:
        matrix = _finite_matrix(values, self.mean.size, "standardizer input")
        return (matrix - self.mean) / self.scale


@dataclass(frozen=True)
class TrainedAutoencoder:
    """Fitted estimator plus deterministic training evidence."""

    estimator: MLPRegressor
    standardizer: TrainingStandardizer
    random_seed: int
    parameter_count: int
    model_fingerprint_sha256: str
    loss_curve_sha256: str
    learned_array_sha256: Mapping[str, str]


@dataclass(frozen=True)
class SyntheticAutoencoderData:
    train_normal: np.ndarray
    diagnostic_normal: np.ndarray
    diagnostic_shifted: np.ndarray
    projection: np.ndarray


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a portable repository-relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must remain inside the repository")
    resolved = (repository_root / candidate).resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} escapes the repository") from error
    return resolved


def _require_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _finite_matrix(values: np.ndarray, feature_count: int, label: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != feature_count:
        raise ValueError(f"{label} must have shape (n, {feature_count})")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must contain only finite values")
    return matrix


def _exact_runtime() -> None:
    observed = {"numpy": np.__version__, "scikit_learn": sklearn.__version__}
    if observed != EXPECTED_VERSIONS:
        raise RuntimeError(
            f"Autoencoder runtime drift: expected {EXPECTED_VERSIONS}, observed {observed}"
        )


def load_autoencoder_spec(config_path: Path, repository_root: Path) -> AutoencoderSpec:
    """Load the exact reviewed B3 model contract."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported autoencoder schema")
    if payload.get("model_config_id") != "argus-dense-feature-autoencoder-v1":
        raise ValueError("Unreviewed autoencoder identity")
    if payload.get("baseline_id") != "B3" or payload.get("model_family") != (
        "normal_only_dense_feature_autoencoder"
    ):
        raise ValueError("Unreviewed B3 model family")
    expected_representation = {
        "input_feature_count": 166,
        "hidden_layer_sizes": [64, 16, 64],
        "bottleneck_layer_index": 1,
        "bottleneck_width": 16,
        "activation": "relu",
        "output_activation": "identity",
        "fit_one_model_per_section": True,
        "sections": list(SECTIONS),
    }
    if payload.get("representation") != expected_representation:
        raise ValueError("Autoencoder representation drifted")
    expected_standardization = {
        "fit_role": "model_train_source_normal",
        "mean": "training_feature_mean",
        "scale": "training_feature_population_standard_deviation",
        "zero_scale_fallback": 1.0,
    }
    if payload.get("standardization") != expected_standardization:
        raise ValueError("Autoencoder standardization policy drifted")
    expected_training = {
        "implementation": "sklearn.neural_network.MLPRegressor",
        "loss": "squared_error",
        "solver": "adam",
        "alpha": 0.0001,
        "batch_size": 256,
        "learning_rate": "constant",
        "learning_rate_init": 0.001,
        "max_iter": 50,
        "shuffle": True,
        "tol": 0.0,
        "n_iter_no_change": 51,
        "early_stopping": False,
        "warm_start": False,
        "beta_1": 0.9,
        "beta_2": 0.999,
        "epsilon": 1e-8,
        "random_seed_base": 18082026,
        "section_seed_offsets": {"00": 0, "01": 1, "02": 2},
        "smoke_seed_offset": 99,
    }
    if payload.get("training") != expected_training:
        raise ValueError("Autoencoder optimization contract drifted")
    expected_scoring = {
        "window_score": "mean_squared_reconstruction_error_in_training_standardized_feature_space",
        "recording_aggregation": "arithmetic_mean_over_exactly_five_windows",
        "higher_score_more_anomalous": True,
        "threshold_fit_role": "threshold_calibration_source_normal_only",
    }
    if payload.get("scoring") != expected_scoring:
        raise ValueError("Autoencoder scoring contract drifted")
    expected_selection = {
        "architecture_search": False,
        "optimizer_search": False,
        "epoch_search": False,
        "feature_selection": False,
        "seed_selection": False,
        "day18_dataset_evaluation": False,
    }
    if payload.get("selection") != expected_selection:
        raise ValueError("Autoencoder selection policy drifted")
    if payload.get("runtime") != {
        "python_constraint": ">=3.12,<3.13",
        "numpy_version": "2.3.5",
        "scikit_learn_version": "1.9.0",
    }:
        raise ValueError("Autoencoder runtime contract drifted")
    if payload.get("scope") != {
        "normal_only_training": True,
        "allow_anomalies_in_training": False,
        "allow_target_in_training": False,
        "allow_final_in_training": False,
        "claim_convolutional_autoencoder": False,
        "claim_edge_model": False,
    }:
        raise ValueError("Autoencoder scope contract drifted")
    training = payload["training"]
    representation = payload["representation"]
    return AutoencoderSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        model_config_id=payload["model_config_id"],
        feature_count=representation["input_feature_count"],
        hidden_layer_sizes=tuple(representation["hidden_layer_sizes"]),
        bottleneck_layer_index=representation["bottleneck_layer_index"],
        bottleneck_width=representation["bottleneck_width"],
        activation=representation["activation"],
        solver=training["solver"],
        alpha=training["alpha"],
        batch_size=training["batch_size"],
        learning_rate_init=training["learning_rate_init"],
        max_iter=training["max_iter"],
        shuffle=training["shuffle"],
        tol=training["tol"],
        n_iter_no_change=training["n_iter_no_change"],
        beta_1=training["beta_1"],
        beta_2=training["beta_2"],
        epsilon=training["epsilon"],
        random_seed_base=training["random_seed_base"],
        section_seed_offsets=dict(training["section_seed_offsets"]),
        smoke_seed_offset=training["smoke_seed_offset"],
    )


def load_smoke_spec(config_path: Path, repository_root: Path) -> AutoencoderSmokeSpec:
    """Load the exact synthetic-only Day 18 gate."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported autoencoder smoke schema")
    if payload.get("experiment_id") != "day18-autoencoder-synthetic-smoke-v1":
        raise ValueError("Unreviewed Day 18 experiment identity")
    if payload.get("evidence_type") != "synthetic_software_verification_only":
        raise ValueError("Day 18 cannot be benchmark evidence")
    source = payload.get("source")
    if not isinstance(source, dict) or set(source) != {
        "model_config_path",
        "model_config_sha256",
    }:
        raise ValueError("Day 18 source contract drifted")
    model_path = _repository_path(
        repository_root, source["model_config_path"], "source.model_config_path"
    )
    model_hash = _require_sha256(
        source["model_config_sha256"], "source.model_config_sha256"
    )
    if _sha256_file(model_path) != model_hash:
        raise ValueError("Frozen autoencoder model configuration hash mismatch")
    synthetic = payload.get("synthetic")
    expected_synthetic = {
        "feature_count": 166,
        "latent_dimension": 8,
        "train_normal_count": 512,
        "diagnostic_normal_count": 128,
        "diagnostic_shifted_count": 128,
        "manifold_noise_standard_deviation": 0.05,
        "shifted_feature_count": 24,
        "shift_standard_deviations": 3.0,
        "data_random_seed": 18082026,
    }
    if synthetic != expected_synthetic:
        raise ValueError("Day 18 synthetic fixture contract drifted")
    acceptance = payload.get("acceptance")
    expected_acceptance = {
        "require_exact_repeat_fingerprint": True,
        "require_exact_repeat_scores": True,
        "minimum_shifted_to_normal_mean_score_ratio": 2.0,
        "minimum_synthetic_roc_auc": 0.95,
        "require_finite_loss_curve": True,
        "require_full_fixed_epochs": 50,
    }
    if acceptance != expected_acceptance:
        raise ValueError("Day 18 acceptance contract drifted")
    expected_scope = {
        "generate_synthetic_data": True,
        "load_dataset_manifest": False,
        "load_audio": False,
        "load_feature_cache": False,
        "calculate_mimii_metrics": False,
        "fit_threshold": False,
        "select_architecture": False,
        "select_hyperparameters": False,
        "access_normal_validation": False,
        "access_target_adaptation": False,
        "access_final_source_test": False,
        "access_final_target_test": False,
    }
    if payload.get("scope") != expected_scope:
        raise ValueError("Day 18 scope permissions drifted")
    output = payload.get("output")
    if not isinstance(output, dict) or set(output) != {"report_path"}:
        raise ValueError("Day 18 output contract drifted")
    return AutoencoderSmokeSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        experiment_id=payload["experiment_id"],
        model_config_path=model_path,
        model_config_sha256=model_hash,
        feature_count=synthetic["feature_count"],
        latent_dimension=synthetic["latent_dimension"],
        train_normal_count=synthetic["train_normal_count"],
        diagnostic_normal_count=synthetic["diagnostic_normal_count"],
        diagnostic_shifted_count=synthetic["diagnostic_shifted_count"],
        manifold_noise_standard_deviation=synthetic[
            "manifold_noise_standard_deviation"
        ],
        shifted_feature_count=synthetic["shifted_feature_count"],
        shift_standard_deviations=synthetic["shift_standard_deviations"],
        data_random_seed=synthetic["data_random_seed"],
        minimum_score_ratio=acceptance[
            "minimum_shifted_to_normal_mean_score_ratio"
        ],
        minimum_roc_auc=acceptance["minimum_synthetic_roc_auc"],
        required_epochs=acceptance["require_full_fixed_epochs"],
        report_path=_repository_path(
            repository_root, output["report_path"], "output.report_path"
        ),
    )


def fit_training_standardizer(
    training_normal: np.ndarray, feature_count: int
) -> TrainingStandardizer:
    """Fit population statistics using only the provided normal matrix."""

    matrix = _finite_matrix(training_normal, feature_count, "training normal matrix")
    mean = np.mean(matrix, axis=0, dtype=np.float64)
    observed_scale = np.std(matrix, axis=0, ddof=0, dtype=np.float64)
    zero_mask = observed_scale == 0.0
    scale = observed_scale.copy()
    scale[zero_mask] = 1.0
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
        raise ValueError("Training standardizer produced non-finite statistics")
    return TrainingStandardizer(
        mean=mean,
        scale=scale,
        zero_scale_feature_count=int(np.sum(zero_mask)),
    )


def _array_sha256(name: str, values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def fingerprint_learned_arrays(
    standardizer: TrainingStandardizer,
    coefs: Sequence[np.ndarray],
    intercepts: Sequence[np.ndarray],
    loss_curve: Sequence[float],
) -> tuple[str, str, Mapping[str, str]]:
    """Fingerprint every fitted numeric array without pickle serialization."""

    named_arrays: list[tuple[str, np.ndarray]] = [
        ("standardizer_mean", standardizer.mean),
        ("standardizer_scale", standardizer.scale),
    ]
    named_arrays.extend((f"weight_{index}", value) for index, value in enumerate(coefs))
    named_arrays.extend(
        (f"bias_{index}", value) for index, value in enumerate(intercepts)
    )
    learned_hashes = {name: _array_sha256(name, values) for name, values in named_arrays}
    model_digest = hashlib.sha256()
    for name in sorted(learned_hashes):
        model_digest.update(name.encode("utf-8"))
        model_digest.update(b"=")
        model_digest.update(learned_hashes[name].encode("ascii"))
        model_digest.update(b"\n")
    loss_values = np.asarray(loss_curve, dtype=np.float64)
    if loss_values.ndim != 1 or loss_values.size == 0 or not np.all(
        np.isfinite(loss_values)
    ):
        raise ValueError("Loss curve must be a finite non-empty vector")
    return (
        model_digest.hexdigest(),
        _array_sha256("loss_curve", loss_values),
        learned_hashes,
    )


def train_autoencoder(
    training_normal: np.ndarray, spec: AutoencoderSpec, random_seed: int
) -> TrainedAutoencoder:
    """Fit the reviewed reconstruction MLP using normal vectors only."""

    _exact_runtime()
    matrix = _finite_matrix(training_normal, spec.feature_count, "training normal matrix")
    standardizer = fit_training_standardizer(matrix, spec.feature_count)
    standardized = standardizer.transform(matrix)
    estimator = MLPRegressor(
        loss="squared_error",
        hidden_layer_sizes=spec.hidden_layer_sizes,
        activation=spec.activation,
        solver=spec.solver,
        alpha=spec.alpha,
        batch_size=spec.batch_size,
        learning_rate="constant",
        learning_rate_init=spec.learning_rate_init,
        max_iter=spec.max_iter,
        shuffle=spec.shuffle,
        random_state=random_seed,
        tol=spec.tol,
        warm_start=False,
        early_stopping=False,
        n_iter_no_change=spec.n_iter_no_change,
        beta_1=spec.beta_1,
        beta_2=spec.beta_2,
        epsilon=spec.epsilon,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        estimator.fit(standardized, standardized)
    expected_layer_widths = (spec.feature_count, *spec.hidden_layer_sizes, spec.feature_count)
    expected_weight_shapes = tuple(
        zip(expected_layer_widths[:-1], expected_layer_widths[1:], strict=True)
    )
    observed_weight_shapes = tuple(tuple(values.shape) for values in estimator.coefs_)
    expected_bias_shapes = tuple((width,) for width in expected_layer_widths[1:])
    observed_bias_shapes = tuple(tuple(values.shape) for values in estimator.intercepts_)
    if observed_weight_shapes != expected_weight_shapes:
        raise AssertionError("Autoencoder weight shapes do not match the frozen architecture")
    if observed_bias_shapes != expected_bias_shapes:
        raise AssertionError("Autoencoder bias shapes do not match the frozen architecture")
    if estimator.n_iter_ != spec.max_iter:
        raise AssertionError("Autoencoder did not execute the fixed epoch budget")
    all_arrays = [*estimator.coefs_, *estimator.intercepts_]
    if any(not np.all(np.isfinite(values)) for values in all_arrays):
        raise ValueError("Autoencoder learned non-finite parameters")
    parameter_count = int(sum(values.size for values in all_arrays))
    model_hash, loss_hash, learned_hashes = fingerprint_learned_arrays(
        standardizer, estimator.coefs_, estimator.intercepts_, estimator.loss_curve_
    )
    return TrainedAutoencoder(
        estimator=estimator,
        standardizer=standardizer,
        random_seed=random_seed,
        parameter_count=parameter_count,
        model_fingerprint_sha256=model_hash,
        loss_curve_sha256=loss_hash,
        learned_array_sha256=learned_hashes,
    )


def reconstruction_scores(
    model: TrainedAutoencoder, values: np.ndarray, feature_count: int
) -> np.ndarray:
    """Return per-vector mean squared error in training-standardised space."""

    matrix = _finite_matrix(values, feature_count, "autoencoder scoring matrix")
    standardized = model.standardizer.transform(matrix)
    reconstructed = np.asarray(model.estimator.predict(standardized), dtype=np.float64)
    if reconstructed.shape != standardized.shape or not np.all(np.isfinite(reconstructed)):
        raise ValueError("Autoencoder reconstruction shape or finiteness failed")
    scores = np.mean(np.square(standardized - reconstructed), axis=1, dtype=np.float64)
    if scores.shape != (matrix.shape[0],) or not np.all(np.isfinite(scores)):
        raise ValueError("Autoencoder reconstruction scores are invalid")
    return scores


def generate_synthetic_data(spec: AutoencoderSmokeSpec) -> SyntheticAutoencoderData:
    """Generate a deterministic low-rank normal manifold and shifted diagnostic."""

    rng = np.random.default_rng(spec.data_random_seed)
    projection = rng.normal(
        0.0,
        1.0 / np.sqrt(spec.latent_dimension),
        size=(spec.latent_dimension, spec.feature_count),
    )

    def manifold(count: int) -> np.ndarray:
        latent = rng.normal(size=(count, spec.latent_dimension))
        noise = rng.normal(
            0.0,
            spec.manifold_noise_standard_deviation,
            size=(count, spec.feature_count),
        )
        return latent @ projection + noise

    train_normal = manifold(spec.train_normal_count)
    diagnostic_normal = manifold(spec.diagnostic_normal_count)
    diagnostic_shifted = manifold(spec.diagnostic_shifted_count)
    training_scale = np.std(train_normal, axis=0, ddof=0)
    diagnostic_shifted[:, : spec.shifted_feature_count] += (
        spec.shift_standard_deviations
        * training_scale[: spec.shifted_feature_count]
    )
    return SyntheticAutoencoderData(
        train_normal=train_normal,
        diagnostic_normal=diagnostic_normal,
        diagnostic_shifted=diagnostic_shifted,
        projection=projection,
    )


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/models/autoencoder.py",
        "scripts/validate_autoencoder.py",
        "configs/models/dense_autoencoder_v1.toml",
        "configs/experiments/day18_autoencoder_smoke_v1.toml",
        "docs/autoencoder_protocol.md",
    )
    committed: dict[str, bytes] = {}
    for path in builder_paths:
        process = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repository_root,
            check=False,
            capture_output=True,
        )
        if process.returncode == 0:
            committed[path] = process.stdout
    contained = len(committed) == len(builder_paths)
    match = contained and all(
        (repository_root / path).read_bytes() == committed[path]
        for path in builder_paths
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dirty_paths = sorted(
        line[3:].split(" -> ")[-1] for line in status if len(line) >= 4
    )
    preserved = [path for path in dirty_paths if path == "LICENSE"]
    unexpected = [path for path in dirty_paths if path != "LICENSE"]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day18_builders": contained,
        "day18_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path) for path in builder_paths
        },
    }


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_autoencoder_smoke(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Train twice on synthetic normal data and write Day 18 evidence."""

    smoke = load_smoke_spec(config_path, repository_root)
    model_spec = load_autoencoder_spec(smoke.model_config_path, repository_root)
    if model_spec.feature_count != smoke.feature_count:
        raise ValueError("Smoke and model feature counts disagree")
    data = generate_synthetic_data(smoke)
    training_seed = model_spec.random_seed_base + model_spec.smoke_seed_offset
    first = train_autoencoder(data.train_normal, model_spec, training_seed)
    second = train_autoencoder(data.train_normal, model_spec, training_seed)
    normal_scores = reconstruction_scores(
        first, data.diagnostic_normal, model_spec.feature_count
    )
    shifted_scores = reconstruction_scores(
        first, data.diagnostic_shifted, model_spec.feature_count
    )
    repeated_normal = reconstruction_scores(
        second, data.diagnostic_normal, model_spec.feature_count
    )
    repeated_shifted = reconstruction_scores(
        second, data.diagnostic_shifted, model_spec.feature_count
    )
    exact_fingerprint_repeat = (
        first.model_fingerprint_sha256 == second.model_fingerprint_sha256
        and first.loss_curve_sha256 == second.loss_curve_sha256
        and first.learned_array_sha256 == second.learned_array_sha256
    )
    exact_score_repeat = np.array_equal(normal_scores, repeated_normal) and np.array_equal(
        shifted_scores, repeated_shifted
    )
    normal_mean = float(np.mean(normal_scores))
    shifted_mean = float(np.mean(shifted_scores))
    score_ratio = shifted_mean / normal_mean
    labels = np.r_[
        np.zeros(normal_scores.size, dtype=np.int64),
        np.ones(shifted_scores.size, dtype=np.int64),
    ]
    combined_scores = np.r_[normal_scores, shifted_scores]
    synthetic_auc = roc_auc_binary(labels, combined_scores)
    loss_curve = np.asarray(first.estimator.loss_curve_, dtype=np.float64)
    checks = {
        "exact_repeat_fingerprint": exact_fingerprint_repeat,
        "exact_repeat_scores": exact_score_repeat,
        "finite_loss_curve": bool(np.all(np.isfinite(loss_curve))),
        "full_fixed_epochs": int(first.estimator.n_iter_) == smoke.required_epochs,
        "shifted_to_normal_mean_score_ratio_at_least_minimum": score_ratio
        >= smoke.minimum_score_ratio,
        "synthetic_roc_auc_at_least_minimum": synthetic_auc
        >= smoke.minimum_roc_auc,
    }
    if not all(checks.values()):
        raise AssertionError(f"Day 18 autoencoder smoke acceptance failed: {checks}")
    report: dict[str, object] = {
        "schema_version": 1,
        "experiment_id": smoke.experiment_id,
        "evidence_type": "synthetic_software_verification_only",
        "date": "2026-08-24",
        "question": "Does the frozen B3 training and scoring core execute deterministically before dataset evaluation?",
        "configuration": {
            "experiment_path": _portable_path(smoke.config_path, smoke.repository_root),
            "experiment_sha256": _sha256_file(smoke.config_path),
            "model_path": _portable_path(
                smoke.model_config_path, smoke.repository_root
            ),
            "model_sha256": smoke.model_config_sha256,
        },
        "builder": _git_builder_state(smoke.repository_root),
        "environment": {
            "python": platform.python_version(),
            **EXPECTED_VERSIONS,
        },
        "architecture": {
            "layer_widths": [
                model_spec.feature_count,
                *model_spec.hidden_layer_sizes,
                model_spec.feature_count,
            ],
            "bottleneck_width": model_spec.bottleneck_width,
            "activation": model_spec.activation,
            "output_activation": "identity",
            "parameter_count": first.parameter_count,
            "fixed_epochs": model_spec.max_iter,
            "random_seed": training_seed,
        },
        "synthetic_fixture": {
            "purpose": "software verification; not a machine fault or benchmark",
            "data_random_seed": smoke.data_random_seed,
            "train_normal_shape": list(data.train_normal.shape),
            "diagnostic_normal_shape": list(data.diagnostic_normal.shape),
            "diagnostic_shifted_shape": list(data.diagnostic_shifted.shape),
            "latent_dimension": smoke.latent_dimension,
            "shifted_feature_count": smoke.shifted_feature_count,
            "shift_standard_deviations": smoke.shift_standard_deviations,
            "train_normal_sha256": _array_sha256(
                "train_normal", data.train_normal
            ),
            "diagnostic_normal_sha256": _array_sha256(
                "diagnostic_normal", data.diagnostic_normal
            ),
            "diagnostic_shifted_sha256": _array_sha256(
                "diagnostic_shifted", data.diagnostic_shifted
            ),
            "projection_sha256": _array_sha256("projection", data.projection),
        },
        "training_evidence": {
            "training_role": "synthetic_normal_only",
            "training_vector_count": smoke.train_normal_count,
            "zero_scale_feature_count": first.standardizer.zero_scale_feature_count,
            "epochs_completed": int(first.estimator.n_iter_),
            "initial_half_squared_error_loss": float(loss_curve[0]),
            "final_half_squared_error_loss": float(loss_curve[-1]),
            "minimum_half_squared_error_loss": float(np.min(loss_curve)),
            "loss_curve_sha256": first.loss_curve_sha256,
            "model_fingerprint_sha256": first.model_fingerprint_sha256,
            "learned_array_sha256": dict(first.learned_array_sha256),
        },
        "synthetic_diagnostic": {
            "normal_count": int(normal_scores.size),
            "shifted_count": int(shifted_scores.size),
            "normal_mean_reconstruction_mse": normal_mean,
            "shifted_mean_reconstruction_mse": shifted_mean,
            "shifted_to_normal_mean_score_ratio": score_ratio,
            "synthetic_roc_auc": synthetic_auc,
            "normal_scores_sha256": _array_sha256("normal_scores", normal_scores),
            "shifted_scores_sha256": _array_sha256(
                "shifted_scores", shifted_scores
            ),
        },
        "acceptance": {
            "checks": checks,
            "all_checks_passed": True,
            "minimum_score_ratio": smoke.minimum_score_ratio,
            "minimum_synthetic_roc_auc": smoke.minimum_roc_auc,
        },
        "scope_guard": {
            "synthetic_data_generated": True,
            "dataset_manifest_loaded": False,
            "audio_loaded": False,
            "feature_cache_loaded": False,
            "mimii_metrics_calculated": False,
            "threshold_fitted": False,
            "architecture_selected": False,
            "hyperparameters_selected": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "benchmark_performance_claimed": False,
            "edge_readiness_claimed": False,
        },
        "conclusion": (
            "The fixed feature-autoencoder core passed deterministic synthetic "
            "software verification. No dataset effectiveness conclusion is permitted."
        ),
    }
    _atomic_write_json(smoke.report_path, report)
    return report
