"""Generated witnesses for parent-distinct reference scoring and admission."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from argus.data.leakage import RecordingIdentity, load_leakage_spec
from argus.models.b5_cosine_knn import fit_normal_neighbor_bank
from argus.models.matched_reference_augmentation import _parent_rows


@pytest.fixture
def bank_inputs():
    root = Path(__file__).resolve().parents[2]
    policy = load_leakage_spec(root / "configs/leakage/mimii_due_pump_development_v2.toml", root)
    parents, rows = {}, []
    embeddings = []
    for section in ("00", "01", "02"):
        for item, value in enumerate((1.0, 0.8, 0.6, 0.4, 0.2, 0.0)):
            key = f"synthetic:{section}:{item}"
            parent = RecordingIdentity(key, key, sha256(key.encode()).hexdigest(), section, "source", "synthetic",
                                       "synthetic", "normal", key, "none", "model_train_source_normal", "fit")
            parents[key] = parent
            rows.extend({**row, "parent_sample_count": 160000} for row in _parent_rows(parent))
            vector = [value, np.sqrt(1.0 - value**2)] if section == "00" else [-1.0, 0.0]
            embeddings.extend([vector] * 5)
    return policy, parents, rows, np.array(embeddings)


def test_selects_five_distinct_parents_and_only_queries_the_requested_section(bank_inputs):
    bank = fit_normal_neighbor_bank(*bank_inputs)
    np.testing.assert_allclose(bank.scores([[1, 0], [1, 0]], [0, 1]), [0.4, 2.0], atol=1e-7)
    assert all(not values.flags.writeable for values in bank.by_section)


def test_requires_recording_geometry_and_rejects_duplicate_parent_bytes(bank_inputs):
    policy, parents, rows, values = bank_inputs
    with pytest.raises(ValueError, match="all five windows"):
        fit_normal_neighbor_bank(policy, parents, rows[1:], values[1:])
    with pytest.raises(ValueError, match="window lineage or geometry"):
        fit_normal_neighbor_bank(policy, parents, [{**rows[0], "parent_sample_count": 159999}, *rows[1:]], values)
    first, second = tuple(parents)[:2]
    parents[second] = replace(parents[second], file_sha256=parents[first].file_sha256)
    matching = [{**row, "parent_file_sha256": parents[second].file_sha256} if row["parent_file_id"] == second else row
                for row in rows]
    with pytest.raises(ValueError, match="repeats parent bytes"):
        fit_normal_neighbor_bank(policy, parents, matching, values)


@pytest.mark.parametrize("role", ["threshold_calibration_source", "model_selection_source", "final_target_test"])
def test_rejects_nontraining_parent_before_accessing_embeddings(bank_inputs, role):
    policy, parents, rows, _ = bank_inputs
    key = next(iter(parents))
    parents[key] = replace(parents[key], split_role=role)

    class Unreadable:
        def __array__(self, *args, **kwargs):
            pytest.fail("Unapproved role reached the embedding matrix")

    with pytest.raises(ValueError, match="forbidden"):
        fit_normal_neighbor_bank(policy, parents, rows, Unreadable())
