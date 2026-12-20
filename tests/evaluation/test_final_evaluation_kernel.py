"""Synthetic verification of the final-evaluation kernel and metric layer.

No dataset, waveform, manifest, split row, cache or checkpoint is opened. All
cohorts are generated in memory.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from argus.edge.onnx_int8_deployment import (
    QuantizedNormalNeighborBank,
    calibrate_and_quantize_encoder_static_int8,
)
from argus.evaluation.final_evaluation_kernel import (
    EvaluationWindow,
    require_matched_arms,
    score_arm,
    score_arm_cosine_knn,
)
from argus.evaluation.final_evaluation_metrics import (
    domain_gap,
    evaluate_arm,
    evaluate_cell,
    paired_delta,
)
from argus.models.b5_cosine_knn import NormalNeighborBank
from argus.models.compact_cnn import (
    CompactSectionEncoder,
    CompactCnnSpec,
    SectionReference,
    SpectralStandardizer,
    load_compact_cnn_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = PROJECT_ROOT / "configs/models/compact_cnn_v1.toml"
SECTIONS = ("00", "01", "02")


@pytest.fixture(scope="module")
def spec() -> CompactCnnSpec:
    return replace(load_compact_cnn_spec(MODEL_CONFIG, PROJECT_ROOT), batch_size=8)


def build_windows(records_per_section: int) -> list[EvaluationWindow]:
    windows: list[EvaluationWindow] = []
    for section in SECTIONS:
        for index in range(records_per_section):
            record_id = f"{section}-rec-{index:03d}"
            label = index % 2
            for window_index in range(5):
                windows.append(
                    EvaluationWindow(
                        record_id=record_id,
                        section=section,
                        window_index=window_index,
                        label=label,
                    )
                )
    return windows


def build_features(count: int, spec: CompactCnnSpec, seed: int = 7) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(count, spec.time_frames, spec.mel_bins))


def build_state(spec: CompactCnnSpec, seed: int = 3):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = CompactSectionEncoder(spec)
    model.eval()
    standardizer = SpectralStandardizer(
        mean=np.zeros(spec.mel_bins, dtype=np.float64),
        scale=np.ones(spec.mel_bins, dtype=np.float64),
        zero_scale_mel_count=0,
    )
    references = tuple(
        SectionReference(
            section=section,
            class_index=index,
            center=np.zeros(spec.embedding_dimension, dtype=np.float64),
            precision=np.eye(spec.embedding_dimension, dtype=np.float64),
            training_embedding_count=16,
        )
        for index, section in enumerate(SECTIONS)
    )
    return model, standardizer, references


class TestKernel:
    def test_scores_all_arms_on_a_complete_cohort(self, spec):
        windows = build_windows(2)
        features = build_features(len(windows), spec)
        model, standardizer, references = build_state(spec)

        summary = score_arm(
            model=model,
            standardizer=standardizer,
            references=references,
            spec=spec,
            windows=windows,
            features=features,
        )

        assert len(summary.record_ids) == 6
        assert summary.scores.shape == (6,)
        assert np.all(np.isfinite(summary.scores))
        assert np.all(summary.scores >= 0.0)
        assert len(set(summary.sections)) == 3
        assert set(summary.labels) <= {0, 1}

    def test_recording_score_is_the_mean_of_its_five_windows(self, spec):
        windows = build_windows(1)
        features = build_features(len(windows), spec)
        model, standardizer, references = build_state(spec)

        summary = score_arm(
            model=model,
            standardizer=standardizer,
            references=references,
            spec=spec,
            windows=windows,
            features=features,
        )
        assert summary.scores.shape == (3,)

        repeated = score_arm(
            model=model,
            standardizer=standardizer,
            references=references,
            spec=spec,
            windows=windows,
            features=features,
        )
        np.testing.assert_array_equal(summary.scores, repeated.scores)

    def test_incomplete_window_set_is_rejected(self, spec):
        windows = build_windows(1)[:-1]
        features = build_features(len(windows), spec)
        model, standardizer, references = build_state(spec)
        with pytest.raises(ValueError, match="does not have exactly windows"):
            score_arm(
                model=model,
                standardizer=standardizer,
                references=references,
                spec=spec,
                windows=windows,
                features=features,
            )

    def test_non_finite_features_are_rejected(self, spec):
        windows = build_windows(1)
        features = build_features(len(windows), spec)
        features[0, 0, 0] = np.nan
        model, standardizer, references = build_state(spec)
        with pytest.raises(ValueError, match="non-finite"):
            score_arm(
                model=model,
                standardizer=standardizer,
                references=references,
                spec=spec,
                windows=windows,
                features=features,
            )

    def test_unknown_section_is_rejected(self, spec):
        windows = build_windows(1)
        windows[0] = replace(windows[0], section="99")
        features = build_features(len(windows), spec)
        model, standardizer, references = build_state(spec)
        with pytest.raises(ValueError, match="Unknown section"):
            score_arm(
                model=model,
                standardizer=standardizer,
                references=references,
                spec=spec,
                windows=windows,
                features=features,
            )

    def test_feature_count_must_match_window_metadata(self, spec):
        windows = build_windows(1)
        features = build_features(len(windows) - 1, spec)
        model, standardizer, references = build_state(spec)
        with pytest.raises(ValueError, match="count differs"):
            score_arm(
                model=model,
                standardizer=standardizer,
                references=references,
                spec=spec,
                windows=windows,
                features=features,
            )

    def test_unsupported_aggregation_is_rejected(self, spec):
        windows = build_windows(1)
        features = build_features(len(windows), spec)
        model, standardizer, references = build_state(spec)
        with pytest.raises(ValueError, match="Unsupported aggregation"):
            score_arm(
                model=model,
                standardizer=standardizer,
                references=references,
                spec=spec,
                windows=windows,
                features=features,
                aggregation="max",
            )

    def test_cosine_knn_fp32_and_static_int8_score_matched_cohorts(self, spec):
        windows = build_windows(2)
        features = build_features(len(windows), spec, seed=19)
        model, standardizer, _ = build_state(spec, seed=11)

        rng = np.random.default_rng(29)
        blocks = []
        for _ in SECTIONS:
            block = rng.normal(size=(6, 5, spec.embedding_dimension)).astype(np.float32)
            block /= np.linalg.norm(block, axis=2, keepdims=True)
            blocks.append(block)
        fp32_bank = NormalNeighborBank(tuple(blocks))
        int8_bank = QuantizedNormalNeighborBank.from_fp32_bank(fp32_bank)

        cal_std = standardizer.transform(
            build_features(10, spec, seed=31), spec.time_frames, spec.mel_bins
        )
        int8_encoder, _, _ = calibrate_and_quantize_encoder_static_int8(
            model,
            cal_std,
            calibration_split_roles=["model_train_source_normal"] * 10,
        )

        fp32_summary = score_arm_cosine_knn(
            model=model,
            standardizer=standardizer,
            neighbor_bank=fp32_bank,
            spec=spec,
            windows=windows,
            features=features,
        )
        int8_summary = score_arm_cosine_knn(
            model=int8_encoder,
            standardizer=standardizer,
            neighbor_bank=int8_bank,
            spec=spec,
            windows=windows,
            features=features,
        )

        require_matched_arms(fp32_summary, int8_summary)
        assert np.all(np.isfinite(fp32_summary.scores))
        assert np.all(np.isfinite(int8_summary.scores))
        assert np.all((fp32_summary.scores >= 0.0) & (fp32_summary.scores <= 2.0))
        assert np.max(np.abs(fp32_summary.scores - int8_summary.scores)) < 0.05

    def test_cosine_knn_supports_external_embed_fn_and_rejects_ambiguous_encoder(self, spec):
        windows = build_windows(1)
        features = build_features(len(windows), spec)
        model, standardizer, _ = build_state(spec)
        rng = np.random.default_rng(41)
        block = rng.normal(size=(5, 5, spec.embedding_dimension)).astype(np.float32)
        block /= np.linalg.norm(block, axis=2, keepdims=True)
        bank = NormalNeighborBank((block, block, block))

        with pytest.raises(ValueError, match="exactly one"):
            score_arm_cosine_knn(
                standardizer=standardizer,
                neighbor_bank=bank,
                spec=spec,
                windows=windows,
                features=features,
            )

        def external_embed(standardized: np.ndarray, batch_size: int) -> np.ndarray:
            with torch.no_grad():
                _, emb = model(torch.from_numpy(standardized))
                return emb.numpy().astype(np.float64)

        via_fn = score_arm_cosine_knn(
            embed_fn=external_embed,
            standardizer=standardizer,
            neighbor_bank=bank,
            spec=spec,
            windows=windows,
            features=features,
        )
        via_model = score_arm_cosine_knn(
            model=model,
            standardizer=standardizer,
            neighbor_bank=bank,
            spec=spec,
            windows=windows,
            features=features,
        )
        np.testing.assert_allclose(via_fn.scores, via_model.scores, rtol=1e-12, atol=1e-12)


class TestMetricLayer:
    def _summary(self, counts=(4, 4, 4), shift=0.0):
        record_ids, sections, labels, scores = [], [], [], []
        for section_index, section in enumerate(SECTIONS):
            for index in range(counts[section_index]):
                record_ids.append(f"{section}-{index}")
                sections.append(section)
                label = index % 2
                labels.append(label)
                scores.append(float(label) + 0.1 * section_index + shift)
        return (
            list(record_ids),
            list(sections),
            list(labels),
            np.asarray(scores, dtype=np.float64),
        )

    def _arm(self, counts=(4, 4, 4), shift=0.0):
        from argus.evaluation.final_evaluation_kernel import ArmScoreSummary

        record_ids, sections, labels, scores = self._summary(counts, shift)
        return ArmScoreSummary(
            record_ids=tuple(record_ids),
            sections=tuple(sections),
            labels=tuple(labels),
            scores=scores,
        )

    def test_perfect_separation_yields_maximum_ranking_metrics(self):
        from argus.evaluation.final_evaluation_kernel import ArmScoreSummary

        labels = [0, 0, 1, 1] * 3
        scores = np.asarray([0.0, 0.1, 1.0, 1.1] * 3, dtype=np.float64)
        summary = ArmScoreSummary(
            record_ids=tuple(f"r{i}" for i in range(12)),
            sections=tuple("00" for _ in range(4))
            + tuple("01" for _ in range(4))
            + tuple("02" for _ in range(4)),
            labels=tuple(labels),
            scores=scores,
        )
        cell = evaluate_cell(
            arm_id="control", cohort="final_source_test", summary=summary, section=None, threshold=0.5
        )
        assert cell.roc_auc == pytest.approx(1.0)
        assert cell.recall == pytest.approx(1.0)
        assert cell.observed_fpr == pytest.approx(0.0)
        assert cell.confusion["true_positive"] == 6
        assert cell.confusion["false_positive"] == 0

    def test_single_class_cell_is_undefined_not_zero(self):
        from argus.evaluation.final_evaluation_kernel import ArmScoreSummary

        summary = ArmScoreSummary(
            record_ids=("a", "b"),
            sections=("00", "00"),
            labels=(0, 0),
            scores=np.asarray([1.0, 2.0]),
        )
        cell = evaluate_cell(
            arm_id="control", cohort="final", summary=summary, section=None, threshold=1.0
        )
        assert cell.roc_auc is None
        assert cell.standardized_pauc is None
        assert cell.undefined_reason == "cell_missing_required_class"
        assert cell.confusion is None

    def test_macro_average_refuses_to_drop_undefined_sections(self):
        from argus.evaluation.final_evaluation_kernel import ArmScoreSummary

        record_ids, sections, labels = [], [], []
        scores = []
        for index, section in enumerate(SECTIONS):
            for position in range(2):
                record_ids.append(f"{section}-{position}")
                sections.append(section)
                labels.append(0 if section != "02" else 0)
                scores.append(float(position))
        summary = ArmScoreSummary(
            record_ids=tuple(record_ids),
            sections=tuple(sections),
            labels=tuple(labels),
            scores=np.asarray(scores, dtype=np.float64),
        )
        with pytest.raises(ValueError, match="undefined"):
            evaluate_arm(
                summary, arm_id="control", cohort="final", threshold=0.5
            )

    def test_paired_delta_requires_identical_cohorts(self):
        left = self._arm()
        right = self._arm(shift=0.5)
        require_matched_arms(left, right)

        mutated = replace(right, record_ids=tuple(reversed(right.record_ids)))
        with pytest.raises(ValueError, match="identities"):
            require_matched_arms(left, mutated)

    def test_paired_delta_is_treatment_minus_control(self):
        control = evaluate_arm(
            self._arm(), arm_id="control", cohort="final", threshold=0.5
        )
        treatment = evaluate_arm(
            self._arm(shift=0.5), arm_id="treatment", cohort="final", threshold=0.5
        )
        delta = paired_delta(control, treatment, cohort="final")
        assert delta["cohort"] == "final"
        assert len(delta["sections"]) == 3
        for section in delta["sections"]:
            assert section["roc_auc_delta"] == pytest.approx(0.0, abs=1e-12)

    def test_domain_gap_is_source_minus_target(self):
        gap = domain_gap({"roc_auc": 0.72}, {"roc_auc": 0.58}, metric="roc_auc")
        assert gap["source_minus_target"] == pytest.approx(0.14)

    def test_domain_gap_rejects_unknown_metric_and_non_finite(self):
        with pytest.raises(ValueError, match="Unsupported"):
            domain_gap({"roc_auc": 0.5}, {"roc_auc": 0.5}, metric="accuracy")
        with pytest.raises(ValueError, match="finite"):
            domain_gap({"roc_auc": float("nan")}, {"roc_auc": 0.5}, metric="roc_auc")
        with pytest.raises(ValueError, match="absent"):
            domain_gap({"roc_auc": 0.5}, {"other": 0.5}, metric="roc_auc")
