"""Generated group/vector mechanics, not bootstrap coverage or research results."""

from copy import deepcopy
from dataclasses import replace
import hashlib

import numpy as np
import pytest

from argus.evaluation import paired_recording_resampling as resampling


def generated_inputs():
    parents = [(group, section, label) for group in (0, 1) for section in ("00", "01", "02") for label in (0, 1)]
    ids = [f"synthetic:parent:{group}:{section}:{label}" for group, section, label in parents]
    return {"record_ids": ids, "parent_hashes": [hashlib.sha256(value.encode()).hexdigest() for value in ids],
            "sections": [section for _, section, _ in parents], "labels": [label for _, _, label in parents],
            "known_lineages": [f"synthetic:session:{group}" for group, _, _ in parents],
            "unit_ids": [f"synthetic:unit:{group}" for group, _, _ in parents],
            "split_roles": ["model_selection_source"] * len(parents), "domains": ["source"] * len(parents),
            "scores": np.arange(len(parents) * 30, dtype=np.float64).reshape(len(parents), 3, 5, 2)}


def test_every_full_vector_in_a_cross_section_mixed_class_group_gets_the_same_draw_weight():
    panel = resampling.make_generated_score_panel(**generated_inputs())
    draws = resampling.draw_whole_generated_units(panel, replicates=40, seed=17)
    assert draws.recording_multiplicities.shape == (40, 12)
    assert np.all(draws.unit_multiplicities.sum(axis=1) == 2)
    for index, unit in enumerate(draws.unit_ids):
        mask = [value == unit for value in panel.unit_ids]
        assert np.all(draws.recording_multiplicities[:, mask] == draws.unit_multiplicities[:, index, None])
    assert panel.scores.shape == (12, 3, 5, 2)
    report = resampling.validate_sampled_class_coverage(panel, draws)
    assert report["sampling_units"] == 2
    assert report["confidence_intervals_computed"] is False
    assert report["replicates_discarded_or_redrawn"] == 0


def test_draws_repeat_without_changing_global_numpy_rng_and_snapshots_are_copied():
    inputs = generated_inputs()
    panel = resampling.make_generated_score_panel(**inputs)
    inputs["scores"][:] = -123.0
    inputs["unit_ids"][0] = "synthetic:unit:changed"
    state = np.random.get_state()
    left = resampling.draw_whole_generated_units(panel, replicates=20, seed=23)
    right = resampling.draw_whole_generated_units(panel, replicates=20, seed=23)
    assert left.draws_sha256 == right.draws_sha256
    assert np.array_equal(left.recording_multiplicities, right.recording_multiplicities)
    assert np.array_equal(state[1], np.random.get_state()[1])
    assert not panel.scores.flags.writeable and not left.recording_multiplicities.flags.writeable


@pytest.mark.parametrize("change", ["unknown_unit", "unknown_lineage", "split_session", "real_id", "duplicate_parent",
                                   "protected_role", "target_domain"])
def test_bad_metadata_is_rejected_before_score_access(change):
    inputs = generated_inputs()
    class UnreadableScores:
        def __array__(self, *args, **kwargs):
            raise AssertionError("Scores accessed before valid metadata")
    inputs["scores"] = UnreadableScores()
    if change == "unknown_unit":
        inputs["unit_ids"][0] = "unknown"
    elif change == "unknown_lineage":
        inputs["known_lineages"][0] = "unknown"
    elif change == "split_session":
        inputs["unit_ids"][0] = "synthetic:unit:different"
    elif change == "real_id":
        inputs["record_ids"][0] = "machine.wav"
    elif change == "duplicate_parent":
        inputs["parent_hashes"][0] = inputs["parent_hashes"][1]
    elif change == "protected_role":
        inputs["split_roles"][0] = "normal_validation_source"
    elif change == "target_domain":
        inputs["domains"][0] = "target"
    with pytest.raises(ValueError):
        resampling.make_generated_score_panel(**inputs)


@pytest.mark.parametrize("replicates,seed", [(True, 1), (0, 1), (2, True), (2, -1)])
def test_replicates_and_rng_are_explicit_integers(replicates, seed):
    with pytest.raises(ValueError):
        resampling.draw_whole_generated_units(resampling.make_generated_score_panel(**generated_inputs()),
                                              replicates=replicates, seed=seed)


def test_missing_class_in_any_draw_stops_the_analysis_without_retrying():
    inputs = generated_inputs()
    inputs["unit_ids"] = [f"synthetic:unit:label:{label}" for label in inputs["labels"]]
    inputs["known_lineages"] = [f"synthetic:session:label:{label}" for label in inputs["labels"]]
    panel = resampling.make_generated_score_panel(**inputs)
    draws = resampling.draw_whole_generated_units(panel, replicates=100, seed=7)
    snapshot = draws.recording_multiplicities.copy()
    with pytest.raises(ValueError, match="abort without redraw"):
        resampling.validate_sampled_class_coverage(panel, draws)
    assert len(draws.recording_multiplicities) == 100
    assert np.array_equal(snapshot, draws.recording_multiplicities)


def test_changed_panel_or_draws_and_newly_hashed_invalid_counts_are_rejected():
    panel = resampling.make_generated_score_panel(**generated_inputs())
    draws = resampling.draw_whole_generated_units(panel, replicates=10, seed=3)
    changed = panel.scores.copy()
    changed.flat[0] += 1
    with pytest.raises(ValueError, match="snapshot changed"):
        resampling.draw_whole_generated_units(replace(panel, scores=changed), replicates=10, seed=3)
    counts = draws.unit_multiplicities.copy()
    counts[0, 0] = -1
    malformed = replace(draws, unit_multiplicities=counts,
        draws_sha256=resampling._draw_hash(draws.panel_sha256, draws.seed, draws.unit_ids, counts, draws.recording_multiplicities))
    with pytest.raises(ValueError, match="multiplicities"):
        resampling.validate_sampled_class_coverage(panel, malformed)


def test_one_unit_or_bad_score_shape_cannot_be_resampled():
    inputs = generated_inputs()
    inputs["unit_ids"] = ["synthetic:unit:single"] * 12
    with pytest.raises(ValueError, match="One sampling unit"):
        resampling.draw_whole_generated_units(resampling.make_generated_score_panel(**inputs), replicates=2, seed=4)
    inputs = generated_inputs()
    inputs["scores"] = np.zeros((12, 30), dtype=np.float64)
    with pytest.raises(ValueError, match="parent/seed/condition/arm"):
        resampling.make_generated_score_panel(**inputs)


def test_newly_hashed_boolean_rng_cannot_pass_draw_validation():
    panel = resampling.make_generated_score_panel(**generated_inputs())
    draws = resampling.draw_whole_generated_units(panel, replicates=5, seed=3)
    changed = replace(draws, seed=True, draws_sha256=resampling._draw_hash(draws.panel_sha256, True,
        draws.unit_ids, draws.unit_multiplicities, draws.recording_multiplicities))
    with pytest.raises(ValueError, match="multiplicities"):
        resampling.validate_sampled_class_coverage(panel, changed)
