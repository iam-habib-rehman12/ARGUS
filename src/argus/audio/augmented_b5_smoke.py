"""Synthetic-only integration gate from SNR mixing through the frozen B5 core.

This verifies plumbing, role separation, shapes and deterministic execution.
It is not a dataset experiment and cannot support anomaly or robustness claims.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import tomllib
from typing import Mapping

import numpy as np
import sklearn
import torch

from argus.audio.augmentation_pipeline import (
    TRAIN_ROLE,
    augment_training_window,
    clean_training_view,
    derive_noisy_evaluation_condition,
    load_noise_pipeline_spec,
    make_synthetic_noise_source,
    serialize_provenance_csv,
    validate_augmentation_provenance,
    waveform_sha256,
)
from argus.features.logmel import extract_window_features, load_feature_spec
from argus.models.compact_cnn import (
    extract_embeddings,
    fit_section_references,
    load_compact_cnn_spec,
    score_known_sections,
    train_compact_cnn,
)


EXPECTED_EXPERIMENT_ID = "day31-synthetic-augmented-b5-integration-smoke-v1"
MODEL_CONFIG_SHA256 = "db73d84fbc43590aa2748f4c33fbf5c8c3fc0210837cf2ee025ba6adbfb0b2ca"
FEATURE_CONFIG_SHA256 = "2b764ffad795e7bb6447126243ed349613bf92435f33aa2cc8661e663832cc11"
_FORBIDDEN_TRUE_SCOPE = {
    "load_dataset_manifest", "load_dataset_audio", "read_demand",
    "read_external_noise", "access_target_adaptation",
    "access_final_source_test", "access_final_target_test",
    "calculate_dataset_metrics", "calculate_roc_auc", "calculate_pauc",
    "calculate_false_alarms_per_hour", "fit_threshold",
    "claim_noise_robustness", "claim_domain_generalisation",
    "claim_model_improvement",
}


def _path(root: Path, value: object, field: str) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must be repository-relative")
    result = (root / candidate).resolve()
    result.relative_to(root.resolve())
    return result


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(name: str, values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, object]) -> bytes:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return payload


def _synthetic_waveform(
    section_index: int, example_index: int, *, seed: int,
    sample_count: int, sample_rate_hz: int, fundamental_hz: float,
) -> np.ndarray:
    """Make a deterministic multi-harmonic fixture; not a machine recording."""
    rng = np.random.default_rng(seed + section_index * 100_003 + example_index)
    time = np.arange(sample_count, dtype=np.float64) / sample_rate_hz
    frequency = fundamental_hz * float(rng.uniform(0.99, 1.01))
    phases = rng.uniform(-np.pi, np.pi, size=3)
    modulation = 1.0 + 0.04 * np.sin(2.0 * np.pi * 2.5 * time + phases[2])
    values = modulation * (
        0.30 * np.sin(2.0 * np.pi * frequency * time + phases[0])
        + 0.12 * np.sin(2.0 * np.pi * frequency * 2.03 * time + phases[1])
    )
    values = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)) or float(np.max(np.abs(values))) >= 0.99:
        raise AssertionError("Synthetic fixture waveform is invalid")
    return values


def _parent(
    waveform: np.ndarray, *, group: str, section: str, index: int,
    role: str, sample_rate_hz: int,
) -> dict[str, object]:
    waveform_hash = waveform_sha256(waveform)
    parent_id = f"day31-synthetic-{group}-section-{section}-{index:03d}"
    return {
        "parent_recording_id": parent_id,
        "parent_recording_sha256": waveform_hash,
        "parent_recording_lineage": f"synthetic/day31/{group}/{parent_id}",
        "split_role": role,
        "window_index": 0,
        "start_sample": 0,
        "end_sample": int(waveform.size),
        "sample_rate_hz": sample_rate_hz,
        "section": section,
    }


def _feature(waveform: np.ndarray, feature_spec: object, *, shape: tuple[int, int]) -> np.ndarray:
    result = np.asarray(extract_window_features(waveform, feature_spec).log_mel_db, dtype=np.float32)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError("Day 31 log-mel output violates the frozen B5 input contract")
    return result


def run_augmented_b5_smoke(config_path: Path, repository_root: Path) -> tuple[Mapping[str, object], bytes, bytes]:
    """Run one clean/augmented synthetic pair through the exact B5 core."""
    root = repository_root.resolve()
    config_file = config_path.resolve()
    config_file.relative_to(root)
    payload = tomllib.loads(config_file.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("experiment_id") != EXPECTED_EXPERIMENT_ID:
        raise ValueError("Unreviewed Day 31 experiment identity")
    if payload.get("evidence_type") != "synthetic_pipeline_integration_only":
        raise ValueError("Day 31 must remain synthetic integration evidence")
    source = payload.get("source")
    if not isinstance(source, dict) or set(source) != {
        "noise_pipeline_config_path", "noise_pipeline_config_sha256",
        "model_config_path", "model_config_sha256",
        "feature_config_path", "feature_config_sha256",
    }:
        raise ValueError("Day 31 source contract drifted")
    noise_path = _path(root, source["noise_pipeline_config_path"], "source.noise_pipeline_config_path")
    if _file_sha256(noise_path) != source["noise_pipeline_config_sha256"]:
        raise ValueError("Day 30 noise pipeline configuration changed")
    noise_spec = load_noise_pipeline_spec(noise_path, root)
    model_path = _path(root, source["model_config_path"], "source.model_config_path")
    feature_path = _path(root, source["feature_config_path"], "source.feature_config_path")
    model_hash = _file_sha256(model_path)
    feature_hash = _file_sha256(feature_path)
    if model_hash != source["model_config_sha256"] or model_hash != MODEL_CONFIG_SHA256 or model_hash != noise_spec.model_config_sha256:
        raise ValueError("Frozen B5 model configuration identity changed")
    if feature_hash != source["feature_config_sha256"] or feature_hash != FEATURE_CONFIG_SHA256 or feature_hash != noise_spec.feature_config_sha256:
        raise ValueError("Frozen log-mel feature configuration identity changed")

    pair = payload.get("pair")
    expected_pair = {
        "conditions": ["clean_training", "snr_augmented_training"],
        "independent_variable": "train-only SNR-controlled additive synthetic noise",
        "same_parent_recordings": True, "same_model_architecture": True,
        "same_features": True, "same_training_seed": True,
        "same_training_schedule": True, "validation": "clean_deterministic_only",
        "evaluation": "same_clean_and_separately_derived_synthetic_development_conditions",
        "primary_test_access": False,
    }
    if pair != expected_pair:
        raise ValueError("Day 31 paired-condition contract drifted")
    scope = payload.get("scope")
    if not isinstance(scope, dict) or any(scope.get(key) is not False for key in _FORBIDDEN_TRUE_SCOPE):
        raise ValueError("Day 31 has a prohibited data-access or claim permission")
    if scope.get("generate_synthetic_waveforms_only") is not True or scope.get("apply_training_augmentation") is not True or scope.get("train_b5_on_synthetic_data_only") is not True or scope.get("access_clean_normal_validation_only") is not True or scope.get("derive_noisy_synthetic_development_conditions") is not True:
        raise ValueError("Day 31 synthetic-only scope contract drifted")

    fixture = payload.get("fixture")
    expected_fixture = {
        "sample_rate_hz": 16_000, "window_sample_count": 32_000,
        "training_examples_per_section": 24,
        "validation_examples_per_section": 2,
        "development_examples_per_section": 3,
        "sections": ["00", "01", "02"],
        "section_fundamental_hz": [411.0, 1710.0, 4560.0],
        "data_seed": 3_102_026,
        "evaluation_snr_db": [-6.0, 0.0, 6.0, 12.0],
    }
    if fixture != expected_fixture:
        raise ValueError("Day 31 synthetic fixture contract drifted")
    training_override = payload.get("synthetic_training_override")
    if training_override != {
        "batch_size": 12,
        "fixed_epochs": 12,
        "purpose": "same smaller-batch execution mode as the accepted synthetic B5 software gate; not a dataset-training schedule change",
    }:
        raise ValueError("Day 31 synthetic-only B5 execution override drifted")
    output = payload.get("output")
    if not isinstance(output, dict) or set(output) != {"provenance_csv_path", "report_json_path"}:
        raise ValueError("Day 31 output contract drifted")
    provenance_path = _path(root, output["provenance_csv_path"], "output.provenance_csv_path")
    report_path = _path(root, output["report_json_path"], "output.report_json_path")

    model_spec = load_compact_cnn_spec(model_path, root)
    feature_spec = load_feature_spec(feature_path, root)
    if noise_spec.training_seed != model_spec.random_seed:
        raise ValueError("Clean and augmented pair must share the frozen B5 training seed")
    if feature_spec.sample_rate_hz != fixture["sample_rate_hz"] or (model_spec.time_frames, model_spec.mel_bins) != (198, 64):
        raise ValueError("Frozen waveform, feature and B5 dimensions do not align")

    train_noise = make_synthetic_noise_source(
        noise_spec.train_noise_source_id, "augmentation_noise_train_only",
        noise_spec.train_noise_seed, noise_spec.sample_rate_hz,
        noise_spec.train_noise_sample_count, 0.95,
    )
    eval_noise = make_synthetic_noise_source(
        noise_spec.test_noise_source_id, "augmentation_noise_test_only",
        noise_spec.test_noise_seed, noise_spec.sample_rate_hz,
        noise_spec.test_noise_sample_count, 0.95,
    )
    if train_noise.sha256 == eval_noise.sha256:
        raise AssertionError("Training and evaluation synthetic noise banks must differ")

    shape = (model_spec.time_frames, model_spec.mel_bins)
    train_clean: list[np.ndarray] = []
    train_augmented: list[np.ndarray] = []
    train_labels: list[int] = []
    train_records: list[dict[str, object]] = []
    provenance: list[Mapping[str, object]] = []
    train_wave_hashes: dict[str, list[str]] = {"clean": [], "augmented": []}
    for section_index, section in enumerate(fixture["sections"]):
        for index in range(fixture["training_examples_per_section"]):
            clean = _synthetic_waveform(
                section_index, index, seed=fixture["data_seed"],
                sample_count=fixture["window_sample_count"],
                sample_rate_hz=fixture["sample_rate_hz"],
                fundamental_hz=fixture["section_fundamental_hz"][section_index],
            )
            record = _parent(
                clean, group="train", section=section, index=index,
                role=TRAIN_ROLE, sample_rate_hz=fixture["sample_rate_hz"],
            )
            clean_view = clean_training_view(clean, record)
            augmented_view = augment_training_window(
                clean, record, train_noise, noise_spec, epoch=0, view_index=0,
            )
            train_clean.append(_feature(clean_view.waveform, feature_spec, shape=shape))
            train_augmented.append(_feature(augmented_view.waveform, feature_spec, shape=shape))
            train_labels.append(section_index)
            train_records.append(record)
            provenance.extend((clean_view.provenance, augmented_view.provenance))
            train_wave_hashes["clean"].append(str(clean_view.provenance["derived_waveform_sha256"]))
            train_wave_hashes["augmented"].append(str(augmented_view.provenance["derived_waveform_sha256"]))

    labels = np.asarray(train_labels, dtype=np.int64)
    clean_matrix = np.asarray(train_clean, dtype=np.float64)
    augmented_matrix = np.asarray(train_augmented, dtype=np.float64)
    if clean_matrix.shape != augmented_matrix.shape or not np.array_equal(labels, np.repeat(np.arange(3), fixture["training_examples_per_section"])):
        raise AssertionError("Paired conditions changed parent ordering or section labels")
    same_parent_sequence = [str(row["parent_recording_id"]) for row in train_records]
    if len(same_parent_sequence) != len(set(same_parent_sequence)):
        raise AssertionError("Synthetic training parents are not unique")

    trained_clean = train_compact_cnn(
        clean_matrix, labels, model_spec,
        batch_size=training_override["batch_size"],
        fixed_epochs=training_override["fixed_epochs"],
    )
    trained_augmented = train_compact_cnn(
        augmented_matrix, labels, model_spec,
        batch_size=training_override["batch_size"],
        fixed_epochs=training_override["fixed_epochs"],
    )
    if trained_clean.parameter_count != trained_augmented.parameter_count or trained_clean.parameter_count != 45_131:
        raise AssertionError("Paired runs did not use the same frozen B5 architecture")
    if trained_clean.loss_curve.size != training_override["fixed_epochs"] or trained_augmented.loss_curve.size != training_override["fixed_epochs"]:
        raise AssertionError("Paired runs did not complete the frozen B5 schedule")

    validation_features: list[np.ndarray] = []
    validation_wave_hashes: list[str] = []
    for section_index, section in enumerate(fixture["sections"]):
        for index in range(fixture["validation_examples_per_section"]):
            clean = _synthetic_waveform(
                section_index, 100 + index, seed=fixture["data_seed"],
                sample_count=fixture["window_sample_count"],
                sample_rate_hz=fixture["sample_rate_hz"],
                fundamental_hz=fixture["section_fundamental_hz"][section_index],
            )
            validation_wave_hashes.append(waveform_sha256(clean))
            validation_features.append(_feature(clean, feature_spec, shape=shape))
    validation_matrix = np.asarray(validation_features, dtype=np.float64)
    validation_labels = np.repeat(np.arange(3), fixture["validation_examples_per_section"])

    development: list[tuple[str, np.ndarray, np.ndarray]] = []
    clean_development: list[np.ndarray] = []
    development_labels = np.repeat(np.arange(3), fixture["development_examples_per_section"])
    for section_index, section in enumerate(fixture["sections"]):
        for index in range(fixture["development_examples_per_section"]):
            clean = _synthetic_waveform(
                section_index, 200 + index, seed=fixture["data_seed"],
                sample_count=fixture["window_sample_count"],
                sample_rate_hz=fixture["sample_rate_hz"],
                fundamental_hz=fixture["section_fundamental_hz"][section_index],
            )
            record = _parent(
                clean, group="development", section=section, index=index,
                role="model_selection_source",
                sample_rate_hz=fixture["sample_rate_hz"],
            )
            clean_development.append(_feature(clean, feature_spec, shape=shape))
            for snr_db in fixture["evaluation_snr_db"]:
                condition_id = f"day31-synthetic-development-{snr_db:g}db"
                derived = derive_noisy_evaluation_condition(
                    clean, record, eval_noise, snr_db, noise_spec,
                    condition_id=condition_id,
                )
                development.append((condition_id, _feature(derived.waveform, feature_spec, shape=shape), np.asarray([section_index], dtype=np.int64)))
                provenance.append(derived.provenance)
    development_clean_matrix = np.asarray(clean_development, dtype=np.float64)

    def score_condition(trained: object, train_data: np.ndarray, eval_data: np.ndarray, eval_labels: np.ndarray, condition: str) -> Mapping[str, object]:
        train_embeddings = extract_embeddings(trained, train_data, model_spec)
        references = fit_section_references(train_embeddings, labels, model_spec.embedding_dimension)
        eval_embeddings = extract_embeddings(trained, eval_data, model_spec)
        scores = score_known_sections(eval_embeddings, eval_labels, references, model_spec.embedding_dimension)
        if not np.all(np.isfinite(scores)):
            raise AssertionError(f"Synthetic diagnostic scores are non-finite: {condition}")
        return {
            "condition_id": condition,
            "example_count": int(scores.size),
            "score_vector_sha256": _array_sha256(f"scores:{condition}", scores),
            "all_scores_finite": bool(np.all(np.isfinite(scores))),
        }

    condition_evidence: list[Mapping[str, object]] = []
    for label, trained, train_data in (
        ("clean_training", trained_clean, clean_matrix),
        ("snr_augmented_training", trained_augmented, augmented_matrix),
    ):
        condition_evidence.append({
            "training_condition": label,
            "model_fingerprint_sha256": trained.model_fingerprint_sha256,
            "loss_curve_sha256": trained.loss_curve_sha256,
            "epochs_completed": int(trained.loss_curve.size),
            "finite_training_loss": bool(np.all(np.isfinite(trained.loss_curve))),
            "section_classification_accuracy_software_diagnostic_only": trained.training_accuracy,
            "all_gradients_finite": bool(trained.gradient_finite),
            "parameter_count": trained.parameter_count,
            "paired_clean_development": score_condition(trained, train_data, development_clean_matrix, development_labels, "clean_development"),
            "clean_validation": score_condition(trained, train_data, validation_matrix, validation_labels, "clean_validation"),
            "derived_noisy_development": [
                score_condition(
                    trained, train_data,
                    np.asarray([entry[1] for entry in development if entry[0] == f"day31-synthetic-development-{snr:g}db"], dtype=np.float64),
                    np.repeat(np.arange(3), fixture["development_examples_per_section"]),
                    f"derived_synthetic_development_{snr:g}db",
                )
                for snr in fixture["evaluation_snr_db"]
            ],
        })

    validation_again = np.asarray([
        _feature(
            _synthetic_waveform(
                section_index, 100 + index, seed=fixture["data_seed"],
                sample_count=fixture["window_sample_count"],
                sample_rate_hz=fixture["sample_rate_hz"],
                fundamental_hz=fixture["section_fundamental_hz"][section_index],
            ),
            feature_spec, shape=shape,
        )
        for section_index in range(3)
        for index in range(fixture["validation_examples_per_section"])
    ], dtype=np.float64)
    if not np.array_equal(validation_matrix, validation_again):
        raise AssertionError("Clean deterministic validation feature generation changed")

    provenance_check = validate_augmentation_provenance(provenance)
    csv_bytes = serialize_provenance_csv(provenance)
    snr_errors = [
        float(row["snr_error_db"]) for row in provenance
        if row["snr_error_db"] != "none"
    ]
    if snr_errors and max(snr_errors) > noise_spec.maximum_snr_error_db:
        raise AssertionError("Synthetic SNR error exceeded the frozen tolerance")
    report: dict[str, object] = {
        "schema_version": 1,
        "experiment_id": EXPECTED_EXPERIMENT_ID,
        "evidence_type": "synthetic_pipeline_integration_only",
        "question": "Does the frozen SNR augmentation pipeline compose with the frozen B5 training, embedding, and scoring code without role, feature, seed, or architecture drift?",
        "configuration": {
            "experiment_config_sha256": _file_sha256(config_file),
            "noise_pipeline_config_sha256": _file_sha256(noise_path),
            "model_config_sha256": model_hash,
            "feature_config_sha256": feature_hash,
            "training_seed": noise_spec.training_seed,
            "augmentation_seed": noise_spec.augmentation_seed,
            "training_noise_seed": noise_spec.train_noise_seed,
            "evaluation_noise_seed": noise_spec.test_noise_seed,
            "synthetic_training_batch_size": training_override["batch_size"],
            "synthetic_training_epochs": training_override["fixed_epochs"],
            "augmentation_probability": noise_spec.train_probability,
            "training_snr_choices_db": list(noise_spec.train_snr_db_choices),
            "development_snr_conditions_db": fixture["evaluation_snr_db"],
            "immutable_input_hashes": {
                "split_csv": noise_spec.split_csv_sha256,
                "split_metadata": noise_spec.split_metadata_sha256,
                "leakage_receipt": noise_spec.leakage_report_sha256,
            },
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "deterministic_algorithms": True,
        },
        "paired_training": {
            "same_parent_sequence": True,
            "parent_count": len(same_parent_sequence),
            "section_labels_sha256": _array_sha256("section_labels", labels),
            "clean_waveforms_sha256": _array_sha256("clean_waveforms", np.asarray(train_wave_hashes["clean"], dtype="S64")),
            "augmented_waveforms_sha256": _array_sha256("augmented_waveforms", np.asarray(train_wave_hashes["augmented"], dtype="S64")),
            "clean_logmel_sha256": _array_sha256("clean_logmel", clean_matrix),
            "augmented_logmel_sha256": _array_sha256("augmented_logmel", augmented_matrix),
            "model_architecture_changed": False,
            "feature_configuration_changed": False,
            "synthetic_role_assignment_changed": False,
            "training_seed_changed": False,
            "only_declared_training_variable": "synthetic train-only SNR-controlled noise augmentation",
            "conditions": condition_evidence,
        },
        "preprocessing": {
            "sample_rate_hz": fixture["sample_rate_hz"],
            "window_sample_count": fixture["window_sample_count"],
            "logmel_shape_per_window": list(shape),
            "training_example_count": int(clean_matrix.shape[0]),
            "clean_validation_example_count": int(validation_matrix.shape[0]),
            "development_clean_example_count": int(development_clean_matrix.shape[0]),
            "clean_validation_waveform_hashes": validation_wave_hashes,
            "clean_validation_feature_sha256": _array_sha256("clean_validation", validation_matrix),
            "clean_validation_regeneration_exact": True,
            "evaluation_noise_source_sha256": eval_noise.sha256,
            "training_noise_source_sha256": train_noise.sha256,
            "train_eval_noise_banks_distinct": train_noise.sha256 != eval_noise.sha256,
        },
        "augmentation_provenance": {
            "row_count": len(provenance),
            "validation": provenance_check,
            "maximum_observed_snr_error_db": max(snr_errors, default=0.0),
            "noise_segment_policy": "seeded uniform contiguous crop without wrap",
        },
        "scope_guard": {
            "dataset_manifest_loaded": False,
            "dataset_audio_loaded": False,
            "original_split_rows_loaded": False,
            "original_split_membership_changed": False,
            "demand_read": False,
            "external_noise_read": False,
            "synthetic_waveforms_only": True,
            "b5_trained_on_synthetic_data_only": True,
            "validation_clean_and_deterministic": True,
            "target_adaptation_accessed": False,
            "primary_final_test_accessed": False,
            "dataset_roc_auc_or_pauc_calculated": False,
            "false_alarms_per_hour_calculated": False,
            "threshold_fitted": False,
            "benchmark_claim_made": False,
            "noise_robustness_claim_made": False,
            "domain_generalisation_claim_made": False,
            "augmentation_superiority_claim_made": False,
            "real_data_experiment_authorized": False,
            "source_recording_session_lineage_resolved": False,
        },
        "conclusion": "The paired clean/augmented synthetic workflow passes composition-level checks through the frozen B5 encoder and score path. Synthetic diagnostic scores are software plumbing evidence only; no MIMII experiment, AUC/pAUC, false-alarm result, or augmentation-effect conclusion is produced.",
    }
    _atomic_json(report_path, report)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = provenance_path.with_suffix(provenance_path.suffix + ".tmp")
    temporary_csv.write_bytes(csv_bytes)
    temporary_csv.replace(provenance_path)
    return report, csv_bytes, json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"


__all__ = ["run_augmented_b5_smoke"]
