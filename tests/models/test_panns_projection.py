"""Leakage and fit checks for the PCA weights using generated matrices."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from argus.data.leakage import RecordingIdentity, load_leakage_spec
from argus.models.panns_projection import fit_panns_projection


@pytest.fixture
def training_inputs():
    root = Path(__file__).resolve().parents[2]
    policy = load_leakage_spec(root / "configs/leakage/mimii_due_pump_development_v2.toml", root)
    identity = RecordingIdentity(
        "synthetic:panns", "generated-in-memory", "a" * 64, "00", "source", "synthetic",
        "synthetic", "normal", "synthetic:parent", "none", "model_train_source_normal", "fit",
    )
    values = np.random.default_rng(8).normal(size=(10, 8))
    ids = [identity.file_id] * len(values)
    return policy, identity, values, ids


def test_fit_returns_frozen_projection_with_aligned_parent_provenance(training_inputs):
    policy, identity, values, ids = training_inputs
    projection, receipt = fit_panns_projection(values, ids, {identity.file_id: identity}, policy, dimension=3)
    assert receipt["role_counts"] == {"model_train_source_normal": 1}
    assert projection.weights.shape == (3, 8)
    assert not projection.weights.flags.writeable
    np.testing.assert_allclose(projection.weights @ projection.weights.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(projection.transform(values).mean(axis=0), np.zeros(3), atol=1e-12)


@pytest.mark.parametrize("change", [
    {"split_role": "model_selection_source"},
    {"split_role": "threshold_calibration_source"},
    {"split_role": "normal_validation_source"},
    {"split_role": "reserved_target_adaptation_normal"},
    {"split_role": "final_source_test"},
    {"split_role": "final_target_test"},
    {"condition_label": "anomaly"},
    {"domain": "target"},
])
def test_fit_rejects_disallowed_parent_before_converting_embeddings(training_inputs, change):
    policy, identity, _, ids = training_inputs
    blocked = replace(identity, **change)

    class UnreadableMatrix:
        def __array__(self, *args, **kwargs):
            pytest.fail("Rejected parent must not reach embedding conversion")

    with pytest.raises(ValueError, match="forbidden"):
        fit_panns_projection(UnreadableMatrix(), ids, {identity.file_id: blocked}, policy, dimension=3)


def test_fit_rejects_row_mismatch_and_rank_deficiency(training_inputs):
    policy, identity, values, ids = training_inputs
    parents = {identity.file_id: identity}
    with pytest.raises(ValueError, match="aligned parent ID"):
        fit_panns_projection(values, ids[:-1], parents, policy, dimension=3)
    with pytest.raises(ValueError, match="insufficient rank"):
        fit_panns_projection(np.repeat(values[:, :1], 8, axis=1), ids, parents, policy, dimension=3)
