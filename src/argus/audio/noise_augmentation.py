"""Deterministic SNR-controlled waveform mixing and the Day 25 software gate."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tomllib
from typing import Mapping, Sequence
from uuid import uuid4

import numpy as np


EXPECTED_NUMPY_VERSION = "2.3.5"


@dataclass(frozen=True)
class NoiseAugmentationSpec:
    """Prospectively reviewed Day 25 synthetic-gate contract."""

    repository_root: Path
    config_path: Path
    augmentation_id: str
    experiment_id: str
    candidate_snr_db: tuple[float, ...]
    random_snr_min_db: float
    random_snr_max_db: float
    random_snr_draw_count: int
    random_snr_seed: int
    peak_limit: float
    epsilon: float
    remove_noise_mean: bool
    sample_rate_hz: int
    duration_seconds: float
    clean_frequencies_hz: tuple[float, ...]
    clean_amplitudes: tuple[float, ...]
    clean_phases_radians: tuple[float, ...]
    clean_peak: float
    noise_seed: int
    noise_input_peak: float
    maximum_absolute_snr_error_db: float
    measurements_path: Path
    report_path: Path


@dataclass(frozen=True)
class NoiseMixResult:
    """One mixed waveform plus separately retained signal components."""

    mixture: np.ndarray
    clean_component: np.ndarray
    noise_component: np.ndarray
    requested_snr_db: float
    achieved_snr_db: float
    absolute_snr_error_db: float
    clean_rms_before_mix: float
    noise_rms_before_scale: float
    noise_scale_before_shared_gain: float
    shared_post_mix_gain: float
    peak_before_shared_gain: float
    peak_after_shared_gain: float


def _inside_repository(path: Path, repository_root: Path, name: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} must remain inside the repository") from error
    return resolved


def _table(payload: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid [{name}] table")
    return value


def _exact_mapping(
    observed: Mapping[str, object], expected: Mapping[str, object], name: str
) -> None:
    if dict(observed) != dict(expected):
        raise ValueError(f"{name} does not match the reviewed Day 25 contract")


def load_noise_augmentation_spec(
    config_path: Path, repository_root: Path
) -> NoiseAugmentationSpec:
    """Load the exact synthetic gate without authorizing a dataset experiment."""

    root = repository_root.resolve()
    config = _inside_repository(config_path, root, "configuration path")
    with config.open("rb") as stream:
        payload = tomllib.load(stream)
    if payload.get("schema_version") != 1:
        raise ValueError("Day 25 configuration schema_version must be 1")
    if payload.get("augmentation_id") != "argus-additive-waveform-noise-v1":
        raise ValueError("Unexpected augmentation_id")
    if payload.get("experiment_id") != "day25-additive-noise-synthetic-smoke-v1":
        raise ValueError("Unexpected experiment_id")
    if payload.get("evidence_type") != "synthetic_augmentation_software_verification_only":
        raise ValueError("Day 25 evidence must remain synthetic software verification")

    policy = _table(payload, "policy")
    _exact_mapping(
        policy,
        {
            "mixing_domain": "linear_waveform",
            "snr_definition": "20_log10_clean_rms_over_added_noise_rms",
            "remove_noise_mean": True,
            "clipping_prevention": "shared_post_mix_gain",
            "peak_limit": 0.99,
            "epsilon": 1.0e-12,
            "candidate_snr_db": [-6.0, 0.0, 6.0, 12.0],
            "random_snr_min_db": -6.0,
            "random_snr_max_db": 12.0,
            "random_snr_draw_count": 16,
            "random_snr_seed": 25082027,
            "training_input_role": "model_train_source_normal",
            "permitted_noise_source_roles": ["augmentation_noise_train_only"],
            "environmental_noise_source_status": "not_selected",
            "dataset_noise_augmentation_authorized": False,
        },
        "policy",
    )
    fixture = _table(payload, "synthetic_fixture")
    _exact_mapping(
        fixture,
        {
            "sample_rate_hz": 16000,
            "duration_seconds": 2.0,
            "clean_frequencies_hz": [233.0, 677.0],
            "clean_amplitudes": [0.50, 0.20],
            "clean_phases_radians": [0.0, 0.35],
            "clean_peak": 0.70,
            "noise_distribution": "standard_normal_white_noise",
            "noise_seed": 25082026,
            "noise_input_peak": 0.95,
        },
        "synthetic_fixture",
    )
    acceptance = _table(payload, "acceptance")
    _exact_mapping(
        acceptance,
        {
            "maximum_absolute_snr_error_db": 0.00001,
            "require_exact_repeat_fixture": True,
            "require_exact_repeat_mixes": True,
            "require_exact_repeat_random_snr_draws": True,
            "require_all_candidate_levels": True,
            "require_finite_outputs": True,
            "require_peak_at_or_below_limit": True,
            "require_shared_gain_exercised": True,
            "require_environmental_source_unselected": True,
        },
        "acceptance",
    )
    scope = _table(payload, "scope")
    _exact_mapping(
        scope,
        {
            "generate_synthetic_waveforms": True,
            "exercise_augmentation_software": True,
            "load_dataset_manifest": False,
            "load_dataset_audio": False,
            "load_logmel_cache": False,
            "select_environmental_noise_source": False,
            "augment_real_training_data": False,
            "fit_dataset_normalization": False,
            "train_model": False,
            "fit_threshold": False,
            "calculate_mimii_metrics": False,
            "select_snr_policy": False,
            "select_model": False,
            "access_normal_validation": False,
            "access_target_adaptation": False,
            "access_final_source_test": False,
            "access_final_target_test": False,
            "claim_noise_robustness": False,
            "claim_domain_generalisation": False,
            "claim_fault_type": False,
            "claim_edge_readiness": False,
        },
        "scope",
    )
    output = _table(payload, "output")
    if set(output) != {"measurements_path", "report_path"}:
        raise ValueError("Unexpected Day 25 output fields")
    measurements = _inside_repository(
        root / str(output["measurements_path"]), root, "measurements path"
    )
    report = _inside_repository(root / str(output["report_path"]), root, "report path")
    expected_parent = (root / "results/checkpoints/day25_noise_augmentation_smoke_v1").resolve()
    if measurements.parent != expected_parent or report.parent != expected_parent:
        raise ValueError("Day 25 outputs must use the reviewed checkpoint directory")

    return NoiseAugmentationSpec(
        repository_root=root,
        config_path=config,
        augmentation_id=str(payload["augmentation_id"]),
        experiment_id=str(payload["experiment_id"]),
        candidate_snr_db=tuple(float(value) for value in policy["candidate_snr_db"]),
        random_snr_min_db=float(policy["random_snr_min_db"]),
        random_snr_max_db=float(policy["random_snr_max_db"]),
        random_snr_draw_count=int(policy["random_snr_draw_count"]),
        random_snr_seed=int(policy["random_snr_seed"]),
        peak_limit=float(policy["peak_limit"]),
        epsilon=float(policy["epsilon"]),
        remove_noise_mean=bool(policy["remove_noise_mean"]),
        sample_rate_hz=int(fixture["sample_rate_hz"]),
        duration_seconds=float(fixture["duration_seconds"]),
        clean_frequencies_hz=tuple(float(value) for value in fixture["clean_frequencies_hz"]),
        clean_amplitudes=tuple(float(value) for value in fixture["clean_amplitudes"]),
        clean_phases_radians=tuple(float(value) for value in fixture["clean_phases_radians"]),
        clean_peak=float(fixture["clean_peak"]),
        noise_seed=int(fixture["noise_seed"]),
        noise_input_peak=float(fixture["noise_input_peak"]),
        maximum_absolute_snr_error_db=float(
            acceptance["maximum_absolute_snr_error_db"]
        ),
        measurements_path=measurements,
        report_path=report,
    )


def _finite_mono(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional waveform")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if float(np.max(np.abs(array))) > 1.0 + 1.0e-12:
        raise ValueError(f"{name} must be normalized within [-1, 1]")
    return array


def waveform_rms(values: np.ndarray) -> float:
    """Return population RMS using float64 accumulation."""

    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(array), dtype=np.float64)))


def mix_waveforms_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    peak_limit: float = 0.99,
    remove_noise_mean: bool = True,
    epsilon: float = 1.0e-12,
) -> NoiseMixResult:
    """Mix equal-length mono arrays at an exact RMS SNR without clipping.

    One shared post-mix gain is applied to the clean and noise components, so
    clipping prevention does not change their SNR.
    """

    clean_array = _finite_mono(clean, "clean waveform")
    noise_array = _finite_mono(noise, "noise waveform")
    if clean_array.shape != noise_array.shape:
        raise ValueError("clean and noise waveforms must have identical lengths")
    requested = float(snr_db)
    if not math.isfinite(requested):
        raise ValueError("snr_db must be finite")
    if not (0.0 < float(peak_limit) <= 1.0):
        raise ValueError("peak_limit must be in (0, 1]")
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    prepared_noise = noise_array - np.mean(noise_array) if remove_noise_mean else noise_array
    clean_rms = waveform_rms(clean_array)
    noise_rms = waveform_rms(prepared_noise)
    if clean_rms <= epsilon:
        raise ValueError("clean waveform RMS is too small for SNR calibration")
    if noise_rms <= epsilon:
        raise ValueError("noise waveform RMS is too small for SNR calibration")
    target_noise_rms = clean_rms / (10.0 ** (requested / 20.0))
    noise_scale = target_noise_rms / noise_rms
    scaled_noise = prepared_noise * noise_scale
    before = clean_array + scaled_noise
    peak_before = float(np.max(np.abs(before)))
    shared_gain = min(1.0, float(peak_limit) / peak_before) if peak_before else 1.0

    # Float32 is the intended training/deployment representation. Recheck its
    # rounded peak and conservatively tighten the common gain when necessary.
    for _ in range(2):
        clean_component = np.asarray(clean_array * shared_gain, dtype=np.float32)
        noise_component = np.asarray(scaled_noise * shared_gain, dtype=np.float32)
        mixture = np.asarray(clean_component + noise_component, dtype=np.float32)
        output_peak = float(np.max(np.abs(mixture)))
        if output_peak <= peak_limit:
            break
        shared_gain *= (float(peak_limit) / output_peak) * (1.0 - 1.0e-7)
    if not (
        np.all(np.isfinite(clean_component))
        and np.all(np.isfinite(noise_component))
        and np.all(np.isfinite(mixture))
    ):
        raise ValueError("noise mixing produced non-finite values")
    achieved = 20.0 * math.log10(
        waveform_rms(clean_component) / waveform_rms(noise_component)
    )
    return NoiseMixResult(
        mixture=mixture,
        clean_component=clean_component,
        noise_component=noise_component,
        requested_snr_db=requested,
        achieved_snr_db=achieved,
        absolute_snr_error_db=abs(achieved - requested),
        clean_rms_before_mix=clean_rms,
        noise_rms_before_scale=noise_rms,
        noise_scale_before_shared_gain=float(noise_scale),
        shared_post_mix_gain=float(shared_gain),
        peak_before_shared_gain=peak_before,
        peak_after_shared_gain=float(np.max(np.abs(mixture))),
    )


def draw_uniform_snr_db(
    seed: int, minimum_db: float, maximum_db: float, count: int
) -> np.ndarray:
    """Draw a reproducible uniform SNR schedule with a local PCG64 generator."""

    if not math.isfinite(minimum_db) or not math.isfinite(maximum_db):
        raise ValueError("SNR bounds must be finite")
    if minimum_db >= maximum_db:
        raise ValueError("minimum SNR must be lower than maximum SNR")
    if count <= 0:
        raise ValueError("SNR draw count must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    return rng.uniform(float(minimum_db), float(maximum_db), int(count))


def generate_synthetic_waveforms(spec: NoiseAugmentationSpec) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic tones and white noise for software checks only."""

    sample_count = int(round(spec.sample_rate_hz * spec.duration_seconds))
    time = np.arange(sample_count, dtype=np.float64) / spec.sample_rate_hz
    clean = np.zeros(sample_count, dtype=np.float64)
    for frequency, amplitude, phase in zip(
        spec.clean_frequencies_hz,
        spec.clean_amplitudes,
        spec.clean_phases_radians,
        strict=True,
    ):
        clean += amplitude * np.sin(2.0 * np.pi * frequency * time + phase)
    clean *= spec.clean_peak / float(np.max(np.abs(clean)))
    rng = np.random.Generator(np.random.PCG64(spec.noise_seed))
    noise = rng.standard_normal(sample_count)
    noise *= spec.noise_input_peak / float(np.max(np.abs(noise)))
    return clean.astype(np.float32), noise.astype(np.float32)


def _array_sha256(name: str, values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\n")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\n")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\n")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _git_builder_state(repository_root: Path) -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    builder_paths = (
        "src/argus/audio/noise_augmentation.py",
        "scripts/validate_noise_augmentation.py",
        "configs/augmentation/day25_additive_noise_smoke_v1.toml",
        "docs/noise_augmentation_protocol.md",
        "docs/noise_source_registry.md",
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
    expected_day25 = set(builder_paths) | {
        "README.md",
        "configs/README.md",
        "docs/data_card.md",
        "docs/day25_review.md",
        "docs/decision_log.md",
        "docs/definition_of_done.md",
        "docs/issue_tracker.md",
        "project/issues.json",
        "scripts/README.md",
        "tests/audio/test_noise_augmentation.py",
        "tests/test_repository_smoke.py",
        "results/checkpoints/day25_noise_augmentation_smoke_v1/mix_measurements.csv",
        "results/checkpoints/day25_noise_augmentation_smoke_v1/report.json",
    }
    unexpected = [
        path for path in dirty_paths if path != "LICENSE" and path not in expected_day25
    ]
    return {
        "git_commit_at_run": commit,
        "git_commit_contains_all_day25_builders": contained,
        "day25_builders_match_git_commit": match,
        "accepted_committed_builder_rerun": contained and match and not unexpected,
        "preserved_unrelated_dirty_paths": preserved,
        "unexpected_dirty_paths_at_run": unexpected,
        "builder_paths": list(builder_paths),
        "builder_sha256": {
            path: _sha256_file(repository_root / path)
            for path in builder_paths
            if (repository_root / path).exists()
        },
    }


MEASUREMENT_FIELDS = (
    "snr_index",
    "requested_snr_db",
    "achieved_snr_db",
    "absolute_snr_error_db",
    "clean_rms_before_mix",
    "noise_rms_before_scale",
    "noise_scale_before_shared_gain",
    "shared_post_mix_gain",
    "peak_before_shared_gain",
    "peak_after_shared_gain",
    "mixture_sha256",
)


def _measurement_csv(rows: Sequence[Mapping[str, str]]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=MEASUREMENT_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_noise_augmentation_smoke(
    config_path: Path, repository_root: Path
) -> Mapping[str, object]:
    """Exercise Day 25 mixing twice and write deterministic synthetic evidence."""

    spec = load_noise_augmentation_spec(config_path, repository_root)
    if np.__version__ != EXPECTED_NUMPY_VERSION:
        raise RuntimeError(
            f"Day 25 requires NumPy {EXPECTED_NUMPY_VERSION}, observed {np.__version__}"
        )
    first_clean, first_noise = generate_synthetic_waveforms(spec)
    second_clean, second_noise = generate_synthetic_waveforms(spec)
    first_mixes = [
        mix_waveforms_at_snr(
            first_clean,
            first_noise,
            snr,
            peak_limit=spec.peak_limit,
            remove_noise_mean=spec.remove_noise_mean,
            epsilon=spec.epsilon,
        )
        for snr in spec.candidate_snr_db
    ]
    second_mixes = [
        mix_waveforms_at_snr(
            second_clean,
            second_noise,
            snr,
            peak_limit=spec.peak_limit,
            remove_noise_mean=spec.remove_noise_mean,
            epsilon=spec.epsilon,
        )
        for snr in spec.candidate_snr_db
    ]
    first_draws = draw_uniform_snr_db(
        spec.random_snr_seed,
        spec.random_snr_min_db,
        spec.random_snr_max_db,
        spec.random_snr_draw_count,
    )
    second_draws = draw_uniform_snr_db(
        spec.random_snr_seed,
        spec.random_snr_min_db,
        spec.random_snr_max_db,
        spec.random_snr_draw_count,
    )
    rows = []
    for index, result in enumerate(first_mixes):
        rows.append(
            {
                "snr_index": str(index),
                "requested_snr_db": f"{result.requested_snr_db:.6f}",
                "achieved_snr_db": f"{result.achieved_snr_db:.12f}",
                "absolute_snr_error_db": f"{result.absolute_snr_error_db:.12f}",
                "clean_rms_before_mix": f"{result.clean_rms_before_mix:.12f}",
                "noise_rms_before_scale": f"{result.noise_rms_before_scale:.12f}",
                "noise_scale_before_shared_gain": (
                    f"{result.noise_scale_before_shared_gain:.12f}"
                ),
                "shared_post_mix_gain": f"{result.shared_post_mix_gain:.12f}",
                "peak_before_shared_gain": f"{result.peak_before_shared_gain:.12f}",
                "peak_after_shared_gain": f"{result.peak_after_shared_gain:.12f}",
                "mixture_sha256": _array_sha256("mixture", result.mixture),
            }
        )
    csv_bytes = _measurement_csv(rows)
    csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()
    checks = {
        "exact_repeat_fixture": np.array_equal(first_clean, second_clean)
        and np.array_equal(first_noise, second_noise),
        "exact_repeat_mixes": all(
            np.array_equal(first.mixture, second.mixture)
            and np.array_equal(first.clean_component, second.clean_component)
            and np.array_equal(first.noise_component, second.noise_component)
            for first, second in zip(first_mixes, second_mixes, strict=True)
        ),
        "exact_repeat_random_snr_draws": np.array_equal(first_draws, second_draws),
        "all_candidate_levels": tuple(result.requested_snr_db for result in first_mixes)
        == spec.candidate_snr_db,
        "snr_error_within_tolerance": max(
            result.absolute_snr_error_db for result in first_mixes
        )
        <= spec.maximum_absolute_snr_error_db,
        "finite_outputs": all(
            np.all(np.isfinite(result.mixture)) for result in first_mixes
        ),
        "peaks_at_or_below_limit": all(
            result.peak_after_shared_gain <= spec.peak_limit for result in first_mixes
        ),
        "shared_gain_exercised": any(
            result.shared_post_mix_gain < 1.0 for result in first_mixes
        ),
        "random_snr_draws_in_bounds": bool(
            np.all(first_draws >= spec.random_snr_min_db)
            and np.all(first_draws < spec.random_snr_max_db)
        ),
        "environmental_source_remains_unselected": True,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    if not all(checks.values()):
        raise AssertionError(f"Day 25 noise augmentation smoke failed: {checks}")
    _atomic_write_bytes(spec.measurements_path, csv_bytes)
    builder = _git_builder_state(spec.repository_root)
    report: dict[str, object] = {
        "schema_version": 1,
        "experiment_id": spec.experiment_id,
        "augmentation_id": spec.augmentation_id,
        "evidence_type": "synthetic_augmentation_software_verification_only",
        "date": "2026-08-25",
        "run_status": (
            "accepted_committed_builder_rerun"
            if builder["accepted_committed_builder_rerun"]
            else "complete_precommit_software_gate"
        ),
        "question": (
            "Can the proposed additive-noise primitive achieve requested RMS SNRs "
            "deterministically and prevent clipping before any real noise source or "
            "model experiment is authorized?"
        ),
        "configuration": {
            "path": _portable_path(spec.config_path, spec.repository_root),
            "sha256": _sha256_file(spec.config_path),
        },
        "builder": builder,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "dtype": "float32",
            "random_generator": "numpy.random.PCG64",
        },
        "mixing_contract": {
            "domain": "linear_waveform",
            "snr_definition": "20_log10_clean_rms_over_added_noise_rms",
            "remove_noise_mean": spec.remove_noise_mean,
            "clipping_prevention": "shared_post_mix_gain",
            "peak_limit": spec.peak_limit,
            "candidate_snr_db": list(spec.candidate_snr_db),
            "candidate_status": "software_gate_values_not_final_h1_policy",
            "future_training_input_role": "model_train_source_normal",
            "future_permitted_noise_source_roles": ["augmentation_noise_train_only"],
        },
        "synthetic_fixture": {
            "purpose": "software verification; not environmental or machine-fault audio",
            "sample_rate_hz": spec.sample_rate_hz,
            "duration_seconds": spec.duration_seconds,
            "sample_count": int(first_clean.size),
            "clean_source_id": "synthetic_two_tone_clean_v1",
            "noise_source_id": "synthetic_gaussian_white_noise_v1",
            "noise_seed": spec.noise_seed,
            "clean_sha256": _array_sha256("clean", first_clean),
            "noise_sha256": _array_sha256("noise", first_noise),
        },
        "random_snr_software_check": {
            "minimum_db": spec.random_snr_min_db,
            "maximum_db_exclusive": spec.random_snr_max_db,
            "draw_count": spec.random_snr_draw_count,
            "seed": spec.random_snr_seed,
            "draws_sha256": _array_sha256("random_snr_draws", first_draws),
            "minimum_observed_db": float(np.min(first_draws)),
            "maximum_observed_db": float(np.max(first_draws)),
        },
        "measurements": {
            "path": _portable_path(spec.measurements_path, spec.repository_root),
            "sha256": csv_sha256,
            "row_count": len(rows),
            "maximum_absolute_snr_error_db": max(
                result.absolute_snr_error_db for result in first_mixes
            ),
            "shared_gain_exercised_count": sum(
                result.shared_post_mix_gain < 1.0 for result in first_mixes
            ),
            "rows": rows,
        },
        "noise_source_governance": {
            "environmental_noise_source_status": "not_selected",
            "official_source": "unknown",
            "licence": "unknown",
            "version": "unknown",
            "checksum": "unknown",
            "dataset_noise_augmentation_authorized": False,
        },
        "acceptance": {
            "checks": checks,
            "all_checks_passed": True,
            "maximum_absolute_snr_error_db": spec.maximum_absolute_snr_error_db,
        },
        "scope_guard": {
            "synthetic_waveforms_generated": True,
            "augmentation_software_exercised": True,
            "dataset_manifest_loaded": False,
            "dataset_audio_loaded": False,
            "logmel_cache_loaded": False,
            "environmental_noise_source_selected": False,
            "real_training_data_augmented": False,
            "dataset_normalization_fitted": False,
            "model_trained": False,
            "threshold_fitted": False,
            "mimii_metrics_calculated": False,
            "snr_policy_selected": False,
            "model_selected": False,
            "normal_validation_accessed": False,
            "target_adaptation_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
            "noise_robustness_claimed": False,
            "domain_generalisation_claimed": False,
            "fault_type_claimed": False,
            "edge_readiness_claimed": False,
        },
        "conclusion": (
            "The deterministic additive-noise software primitive passed synthetic "
            "SNR and clipping checks. No environmental source, H1 policy, model "
            "training, benchmark performance, domain generalisation, or edge result "
            "has been established."
        ),
    }
    report_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(spec.report_path, report_bytes)
    return report
