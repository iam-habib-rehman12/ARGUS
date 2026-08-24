"""Known-answer and contamination tests for the Day 12 OCSVM baseline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from argus.data.leakage import RecordingIdentity
from argus.features.logmel import extract_window_features, load_feature_spec
from argus.models.ocsvm import (
    EXPECTED_VERSIONS,
    FeatureCache,
    _deterministic_npz_bytes,
    _feature_kernel,
    aggregate_recording_scores,
    apply_standardizer,
    evaluate_candidate,
    extract_feature_vector_fast,
    fit_section_models,
    fit_standardizer,
    load_experiment_spec,
    load_model_spec,
    score_role_recordings,
    select_candidate,
    validate_development_recordings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/handcrafted_ocsvm_v1.toml"
EXPERIMENT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/day12_ocsvm_development_v1.toml"
)


def _identity(
    file_id: str,
    *,
    role: str = "model_train_source_normal",
    condition: str = "normal",
    domain: str = "source",
) -> RecordingIdentity:
    return RecordingIdentity(
        file_id=file_id,
        relative_path=f"pump/source_train/{file_id}.wav",
        file_sha256="a" * 64,
        section="00",
        domain=domain,
        provided_partition="train",
        task_role="train",
        condition_label=condition,
        parent_recording_lineage="unknown",
        exact_duplicate_group_id="none",
        split_role=role,
        access_class="fit",
    )


def _synthetic_cache() -> FeatureCache:
    rng = np.random.default_rng(1201)
    features: list[np.ndarray] = []
    artifact_ids: list[str] = []
    file_ids: list[str] = []
    file_hashes: list[str] = []
    lineages: list[str] = []
    roles: list[str] = []
    access: list[str] = []
    sections: list[str] = []
    domains: list[str] = []
    conditions: list[str] = []
    labels: list[int] = []
    window_indices: list[int] = []
    for section_index, section in enumerate(("00", "01", "02")):
        center = float(section_index) * 0.25
        for index in range(24):
            features.append(rng.normal(center, 0.15, 166))
            artifact_ids.append(f"train-{section}-{index}")
            file_ids.append(f"train-file-{section}-{index // 2}")
            file_hashes.append(f"{section_index + 1:x}" * 64)
            lineages.append("unknown")
            roles.append("model_train_source_normal")
            access.append("fit")
            sections.append(section)
            domains.append("source")
            conditions.append("normal")
            labels.append(0)
            window_indices.append(index % 2)
        for condition, shift in (("normal", 0.0), ("anomaly", 3.0)):
            for index in range(4):
                features.append(rng.normal(center + shift, 0.1, 166))
                artifact_ids.append(f"selection-{section}-{condition}-{index}")
                file_ids.append(f"selection-file-{section}-{condition}-{index}")
                file_hashes.append(f"{section_index + 4:x}" * 64)
                lineages.append("unknown")
                roles.append("model_selection_source")
                access.append("development")
                sections.append(section)
                domains.append("source")
                conditions.append(condition)
                labels.append(1 if condition == "anomaly" else 0)
                window_indices.append(0)
    return FeatureCache(
        features=np.vstack(features),
        feature_names=tuple(f"feature_{index:03d}" for index in range(166)),
        artifact_ids=np.asarray(artifact_ids),
        file_ids=np.asarray(file_ids),
        file_sha256s=np.asarray(file_hashes),
        lineages=np.asarray(lineages),
        roles=np.asarray(roles),
        access_classes=np.asarray(access),
        sections=np.asarray(sections),
        domains=np.asarray(domains),
        conditions=np.asarray(conditions),
        labels=np.asarray(labels, dtype=np.int64),
        window_indices=np.asarray(window_indices, dtype=np.int64),
    )


class OCSVMTest(unittest.TestCase):
    def test_reviewed_configs_and_runtime_are_exact(self) -> None:
        model = load_model_spec(MODEL_CONFIG, PROJECT_ROOT)
        experiment = load_experiment_spec(EXPERIMENT_CONFIG, PROJECT_ROOT)
        self.assertEqual(model.nu_values, (0.01, 0.05, 0.1))
        self.assertEqual(model.gamma_multipliers, (0.5, 1.0, 2.0))
        self.assertEqual(model.feature_count, 166)
        self.assertEqual(experiment.sections, ("00", "01", "02"))
        self.assertEqual(
            EXPECTED_VERSIONS,
            {"numpy": "2.3.5", "scipy": "1.18.1", "scikit_learn": "1.9.0"},
        )

    def test_config_rejects_final_access_or_role_contamination(self) -> None:
        model_text = MODEL_CONFIG.read_text(encoding="utf-8").replace(
            "access_final_test = false", "access_final_test = true"
        )
        experiment_text = EXPERIMENT_CONFIG.read_text(encoding="utf-8").replace(
            'model_fit = ["model_train_source_normal"]',
            'model_fit = ["model_train_source_normal", "final_source_test"]',
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.toml"
            experiment_path = root / "experiment.toml"
            model_path.write_text(model_text, encoding="utf-8")
            experiment_path.write_text(experiment_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scope violation"):
                load_model_spec(model_path, PROJECT_ROOT)
            with self.assertRaisesRegex(ValueError, "role assignment"):
                load_experiment_spec(experiment_path, PROJECT_ROOT)

    def test_development_selection_rejects_final_target_or_anomaly_fit(self) -> None:
        validate_development_recordings((_identity("safe"),))
        final = replace(
            _identity("final"),
            split_role="final_source_test",
            access_class="final_test",
        )
        with self.assertRaisesRegex(ValueError, "Protected role"):
            validate_development_recordings((_identity("safe"), final))
        target = replace(_identity("target"), domain="target")
        with self.assertRaisesRegex(ValueError, "source-only"):
            validate_development_recordings((target,))
        anomaly = replace(_identity("anomaly"), condition_label="anomaly")
        with self.assertRaisesRegex(ValueError, "Anomaly"):
            validate_development_recordings((anomaly,))

    def test_fast_feature_path_matches_frozen_day_nine_implementation(self) -> None:
        spec = load_feature_spec(
            PROJECT_ROOT / "configs/preprocessing/mimii_due_pump_features_v1.toml",
            PROJECT_ROOT,
        )
        time = np.arange(32_000, dtype=np.float64) / 16_000.0
        samples = 0.25 * np.sin(2.0 * np.pi * 1_000.0 * time)
        official = extract_window_features(samples, spec)
        names, fast = extract_feature_vector_fast(samples, spec, _feature_kernel(spec))
        self.assertEqual(names, official.feature_names)
        np.testing.assert_allclose(fast, official.feature_vector, rtol=0.0, atol=1e-12)

    def test_standardizer_and_recording_aggregation_have_known_answers(self) -> None:
        training = np.asarray([[1.0, 3.0, 5.0], [3.0, 3.0, 9.0]])
        mean, scale = fit_standardizer(training)
        np.testing.assert_array_equal(mean, [2.0, 3.0, 7.0])
        np.testing.assert_array_equal(scale, [1.0, 1.0, 2.0])
        np.testing.assert_array_equal(
            apply_standardizer(training, mean, scale),
            [[-1.0, 0.0, -1.0], [1.0, 0.0, 1.0]],
        )
        self.assertEqual(
            aggregate_recording_scores(["b", "a", "b", "a"], [1.0, 2.0, 3.0, 4.0]),
            {"a": 3.0, "b": 2.0},
        )

    def test_candidate_tie_break_is_frozen(self) -> None:
        candidates = [
            {
                "nu": 0.05,
                "gamma_multiplier": 2.0,
                "macro_section_roc_auc": 0.9,
                "macro_section_standardized_pauc": 0.7,
            },
            {
                "nu": 0.01,
                "gamma_multiplier": 1.0,
                "macro_section_roc_auc": 0.9,
                "macro_section_standardized_pauc": 0.7,
            },
            {
                "nu": 0.1,
                "gamma_multiplier": 0.5,
                "macro_section_roc_auc": 0.8,
                "macro_section_standardized_pauc": 1.0,
            },
        ]
        selected = select_candidate(candidates)
        self.assertEqual(selected["nu"], 0.01)
        self.assertEqual(selected["gamma_multiplier"], 1.0)

    def test_synthetic_ocsvm_ranks_shifted_anomalies(self) -> None:
        cache = _synthetic_cache()
        spec = load_model_spec(MODEL_CONFIG, PROJECT_ROOT)
        models = fit_section_models(cache, spec, nu=0.05, gamma_multiplier=1.0)
        scores = score_role_recordings(
            cache, models, role="model_selection_source"
        )
        result = evaluate_candidate(
            scores,
            nu=0.05,
            gamma_multiplier=1.0,
            maximum_fpr=0.1,
        )
        self.assertEqual(len(scores), 24)
        self.assertEqual(result["macro_section_roc_auc"], 1.0)
        self.assertEqual(result["overall_descriptive"]["roc_auc"], 1.0)

    def test_deterministic_npz_has_stable_bytes_and_rejects_pickle_need(self) -> None:
        arrays = {
            "features": np.asarray([[1.0, 2.0]], dtype=np.float64),
            "ids": np.asarray(["record-1"]),
        }
        first = _deterministic_npz_bytes(arrays)
        second = _deterministic_npz_bytes(dict(reversed(tuple(arrays.items()))))
        self.assertEqual(first, second)
        self.assertTrue(first.startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
