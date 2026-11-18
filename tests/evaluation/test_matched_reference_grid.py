"""Known-answer generated score grids; no archived research scores are loaded."""

from copy import deepcopy
import hashlib
from unittest.mock import patch

import pytest

from argus.evaluation.matched_reference_grid import (
    ARMS, CONDITIONS, SEEDS, SECTIONS, summarize_generated_selection_grid,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def generated_scores():
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            for condition in CONDITIONS:
                for section in SECTIONS:
                    for label in (0, 1):
                        parent = f"synthetic:grid:{section}:{label}"
                        # Control ranks both labels equally; treatment ranks them correctly.
                        rows.append({"parent_file_id": parent, "parent_file_sha256": digest(parent),
                            "parent_recording_lineage": parent + ":session", "inherited_split_role": "model_selection_source",
                            "domain": "source", "section": section, "label": label,
                            "condition_label": "normal" if label == 0 else "anomaly", "model_seed": seed,
                            "arm_id": arm, "evaluation_condition": condition, "score": float(label if arm == "treatment" else 0.5),
                            "threshold": 2.0, "window_count": 5, "aggregation": "mean", "score_standardization": "none",
                            "model_sha256": digest(f"model:{seed}:{arm}"), "reference_sha256": digest(f"reference:{seed}:{arm}"),
                            "threshold_sha256": digest(f"threshold:{seed}:{arm}"),
                            "view_features_sha256": digest(condition + ":features"), "view_lineage_sha256": digest(condition + ":lineage"),
                            "calibration_membership_sha256": digest("generated:calibration")})
    return rows


def test_complete_known_answer_grid_uses_equal_weights_and_preserves_undefined_secondary_values():
    report = summarize_generated_selection_grid(generated_scores())
    assert len(report["metric_cells"]) == 90
    assert len(report["paired_difference_cells"]) == 45
    assert report["unique_selection_parent_count"] == 6
    assert report["noisy_equal_weight_delta"] == {"roc_auc": 0.5, "standardized_pauc_max_fpr_0.1": 0.5}
    assert all(cell["secondary"]["precision"] is None for cell in report["metric_cells"])
    assert report["scientific_acceptance_evaluated"] is False
    assert report["uncertainty"]["exact_method_adopted"] is False


@pytest.mark.parametrize("change", ["missing", "duplicate", "unequal_membership", "nonfinite", "changed_threshold",
                                   "changed_model", "unequal_view", "changed_parent", "protected_role"])
def test_invalid_grid_is_rejected_before_metrics(change):
    rows = generated_scores()
    if change == "missing":
        rows = [row for row in rows if not (row["section"] == "02" and row["model_seed"] == SEEDS[-1])]
    elif change == "duplicate":
        rows.append(deepcopy(rows[0]))
    else:
        key, value = {"unequal_membership": ("parent_file_id", "synthetic:different"),
                      "nonfinite": ("score", float("nan")), "changed_threshold": ("threshold", 1.0),
                      "changed_model": ("model_sha256", digest("changed")),
                      "unequal_view": ("view_features_sha256", digest("different view")),
                      "changed_parent": ("parent_file_sha256", digest("changed parent")),
                      "protected_role": ("inherited_split_role", "final_source_test")}[change]
        rows[0][key] = value
    with patch("argus.evaluation.matched_reference_grid.roc_auc_binary", side_effect=AssertionError("Metrics before complete validation")), pytest.raises(ValueError):
        summarize_generated_selection_grid(rows)


def test_class_missing_from_all_paired_cells_stops_instead_of_dropping_or_renormalizing():
    rows = [row for row in generated_scores() if not (row["section"] == "02" and row["label"] == 1)]
    with pytest.raises(ValueError, match="lacks a class"):
        summarize_generated_selection_grid(rows)


def test_negative_differences_are_preserved():
    rows = generated_scores()
    for row in rows:
        if row["arm_id"] == "treatment":
            row["score"] = 1.0 - row["label"]
    assert summarize_generated_selection_grid(rows)["noisy_equal_weight_delta"]["roc_auc"] == -0.5


def test_unequal_section_sizes_do_not_change_equal_section_weights_or_clean_section_reports():
    rows = generated_scores()
    additional = []
    for row in rows:
        if row["arm_id"] == "treatment":
            row["score"] = {"00": float(row["label"]), "01": 0.5, "02": 1.0 - row["label"]}[row["section"]]
        if row["section"] == "00":
            for index in range(4):
                extra = deepcopy(row)
                parent = row["parent_file_id"] + f":extra:{index}"
                extra.update(parent_file_id=parent, parent_file_sha256=digest(parent), parent_recording_lineage=parent + ":session")
                additional.append(extra)
    report = summarize_generated_selection_grid(rows + additional)
    assert report["noisy_equal_weight_delta"]["roc_auc"] == 0.0
    assert {section: cell["roc_auc"] for section, cell in report["clean_section_seed_mean_delta"].items()} == {"00": 0.5, "01": 0.0, "02": -0.5}
