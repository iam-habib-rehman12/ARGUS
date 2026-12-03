"""Complete paired B5 selection-grid summaries; no inference or pass/fail rule."""

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

from argus.data.leakage import HASH_PATTERN
from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary, threshold_metrics_binary

SEEDS = (22082026, 22082027, 22082028)
CONDITIONS = ("clean", "demand_snr_+12db", "demand_snr_+6db", "demand_snr_+0db", "demand_snr_-6db")
SECTIONS = ("00", "01", "02")
ARMS = ("control", "treatment")
ENDPOINTS = ("roc_auc", "standardized_pauc_max_fpr_0.1")


def summarize_generated_selection_grid(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return _summarize(rows, expected_parent_ids=None)


def summarize_bound_selection_grid(
    rows: Sequence[Mapping[str, object]], *, expected_parent_ids: frozenset[str],
) -> dict[str, object]:
    """Require the admitted panel and match noisy views within each fixed seed."""
    if not expected_parent_ids:
        raise ValueError("Bound selection grid requires an admitted parent set")
    return _summarize(rows, expected_parent_ids=expected_parent_ids)


def summarize_bound_clean_selection_grid(rows, *, expected_parent_ids):
    """Require only the complete clean seed, arm and section grid."""
    if not expected_parent_ids:
        raise ValueError("Bound clean selection grid requires an admitted parent set")
    return _summarize(rows, expected_parent_ids=expected_parent_ids, conditions=("clean",))


def _summarize(rows, *, expected_parent_ids, conditions=CONDITIONS):
    """Validate paired identities before any metric, then use fixed equal weights.

    A missing class/cell stops the summary. Windows, seeds and reused mixtures
    are not counted as independent samples. Uncertainty remains pending.
    """
    generated = expected_parent_ids is None
    cells = defaultdict(dict)
    parents, frozen_arms, frozen_views = {}, {}, {}
    for row in rows:
        seed, arm, condition, section, parent = (row[key] for key in
            ("model_seed", "arm_id", "evaluation_condition", "section", "parent_file_id"))
        if (type(seed) is not int or seed not in SEEDS or arm not in ARMS
                or condition not in conditions or section not in SECTIONS
                or not isinstance(parent, str)
                or (generated and not parent.startswith("synthetic:"))
                or (not generated and parent not in expected_parent_ids)
                or row["inherited_split_role"] != "model_selection_source" or row["domain"] != "source"
                or type(row["label"]) is not int or row["label"] not in (0, 1)
                or row["condition_label"] != ("normal" if row["label"] == 0 else "anomaly")
                or not math.isfinite(row["score"]) or not math.isfinite(row["threshold"])
                or row["window_count"] != 5 or row["aggregation"] != "mean"
                or row["score_standardization"] != "none"):
            raise ValueError("Invalid selection-grid identity or value")
        for key in ("parent_file_sha256", "model_sha256", "reference_sha256", "threshold_sha256",
                    "view_features_sha256", "view_lineage_sha256", "calibration_membership_sha256"):
            if not isinstance(row[key], str) or not HASH_PATTERN.fullmatch(row[key]):
                raise ValueError(f"Selection grid needs {key}")
        identity = tuple(row[key] for key in ("parent_file_sha256", "parent_recording_lineage",
                                             "section", "domain", "condition_label", "label"))
        if parent in parents and parents[parent] != identity:
            raise ValueError("Selection parent identity changed across arms/seeds/conditions")
        parents[parent] = identity
        arm_state = tuple(row[key] for key in ("model_sha256", "reference_sha256", "threshold_sha256",
                                               "threshold", "calibration_membership_sha256"))
        if (seed, arm) in frozen_arms and frozen_arms[seed, arm] != arm_state:
            raise ValueError("Model/reference/threshold state changed across evaluation conditions")
        frozen_arms[seed, arm] = arm_state
        view_state = tuple(row[key] for key in ("view_features_sha256", "view_lineage_sha256"))
        view_key = condition if generated or condition == "clean" else (seed, condition)
        if view_key in frozen_views and frozen_views[view_key] != view_state:
            raise ValueError("Evaluation inputs differ within a matched view")
        frozen_views[view_key] = view_state
        cell = cells[seed, arm, condition, section]
        if parent in cell:
            raise ValueError("Duplicate recording in selection-grid cell")
        cell[parent] = row
    expected = {(seed, arm, condition, section) for seed in SEEDS for arm in ARMS
                for condition in conditions for section in SECTIONS}
    if set(cells) != expected:
        raise ValueError("Selection grid is incomplete; no cell dropping or renormalization")
    if not generated and parents.keys() != expected_parent_ids:
        raise ValueError("Selection grid is missing admitted parents")
    for section in SECTIONS:
        membership = set(cells[SEEDS[0], ARMS[0], CONDITIONS[0], section])
        for seed in SEEDS:
            if frozen_arms[seed, "control"][-1] != frozen_arms[seed, "treatment"][-1]:
                raise ValueError("Arms used different calibration parent memberships")
            for arm in ARMS:
                for condition in conditions:
                    cell = cells[seed, arm, condition, section]
                    if set(cell) != membership:
                        raise ValueError("Selection recording membership differs across paired cells")
                    if {row["label"] for row in cell.values()} != {0, 1}:
                        raise ValueError("Required metric cell lacks a class; sparse rule unresolved")
    results, metrics = [], {}
    for key in sorted(expected):
        values = [cells[key][parent] for parent in sorted(cells[key])]
        labels, scores = [row["label"] for row in values], [row["score"] for row in values]
        threshold = values[0]["threshold"]
        endpoints = {"roc_auc": roc_auc_binary(labels, scores),
                     "standardized_pauc_max_fpr_0.1": partial_roc_auc_binary(labels, scores, 0.1)["standardized_area"]}
        metrics[key] = endpoints
        results.append({"model_seed": key[0], "arm_id": key[1], "evaluation_condition": key[2],
                        "section": key[3], "recording_count": len(values), **endpoints,
                        "secondary": dict(threshold_metrics_binary(labels, scores, threshold))})
    differences = [{"model_seed": seed, "evaluation_condition": condition, "section": section,
                    **{endpoint: metrics[seed, "treatment", condition, section][endpoint]
                       - metrics[seed, "control", condition, section][endpoint] for endpoint in ENDPOINTS}}
                   for seed in SEEDS for condition in conditions for section in SECTIONS]
    noisy_differences = [row for row in differences if row["evaluation_condition"] != "clean"]
    noisy = {endpoint: float(np.mean([row[endpoint] for row in noisy_differences]))
             for endpoint in ENDPOINTS} if noisy_differences else None
    clean = {section: {endpoint: float(np.mean([row[endpoint] for row in differences
                if row["evaluation_condition"] == "clean" and row["section"] == section])) for endpoint in ENDPOINTS}
             for section in SECTIONS}
    return {"metric_cells": results, "paired_difference_cells": differences,
            "noisy_equal_weight_delta": noisy, "clean_section_seed_mean_delta": clean,
            "unique_selection_parent_count": len(parents), "pooled_section_scores": False,
            "uncertainty": {"status": "PENDING_RESEARCH_CONTRACT" if generated else "DESCRIPTIVE_ONLY", "exact_method_adopted": False,
                            "target": "fixed_trained_models_and_realized_noise_mixtures"},
            "scientific_acceptance_evaluated": False}
