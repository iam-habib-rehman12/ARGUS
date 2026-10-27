"""General paired stratified recording-level bootstrap confidence intervals for AAD evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from argus.evaluation.metrics import partial_roc_auc_binary, roc_auc_binary


def _percentile_interval(values: np.ndarray, confidence_level: float) -> tuple[float, float]:
    """Calculate central two-sided percentile confidence interval."""
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Bootstrap distribution must be a non-empty 1-D finite array")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie in (0, 1)")
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(values, 100.0 * alpha))
    upper = float(np.percentile(values, 100.0 * (1.0 - alpha)))
    return lower, upper


def paired_stratified_bootstrap(
    labels: Sequence[int] | np.ndarray,
    candidate_scores: Sequence[float] | np.ndarray,
    reference_scores: Sequence[float] | np.ndarray,
    strata: Sequence[str | int] | np.ndarray,
    replicates: int = 5000,
    seed: int = 20260340,
    confidence_level: float = 0.95,
    max_fpr: float = 0.10,
) -> Mapping[str, Mapping[str, Any]]:
    """Compute paired stratified bootstrap confidence intervals for ROC-AUC and pAUC@max_fpr.

    Parameters
    ----------
    labels : binary ground-truth labels (0=normal, 1=anomaly).
    candidate_scores : anomaly scores from candidate model.
    reference_scores : anomaly scores from reference model.
    strata : stratification labels (e.g. 'section_label' strings).
    replicates : number of bootstrap replicates (default 5000).
    seed : RNG seed for reproducibility.
    confidence_level : confidence level for two-sided interval (default 0.95).
    max_fpr : maximum false positive rate for partial AUC (default 0.10).

    Returns
    -------
    Dictionary mapping metric name ('roc_auc', 'standardized_pauc_at_0_1') to:
      - candidate_point_estimate
      - reference_point_estimate
      - observed_delta
      - delta_confidence_interval: {"lower": ..., "upper": ...}
      - candidate_confidence_interval: {"lower": ..., "upper": ...}
      - reference_confidence_interval: {"lower": ..., "upper": ...}
    """
    y = np.asarray(labels, dtype=np.int64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    ref = np.asarray(reference_scores, dtype=np.float64)
    strat = np.asarray(strata)

    n = y.size
    if n == 0 or cand.size != n or ref.size != n or strat.size != n:
        raise ValueError("Input arrays must be non-empty and of equal length")
    if set(np.unique(y)).difference({0, 1}):
        raise ValueError("labels must contain only binary values {0, 1}")
    if np.sum(y == 0) == 0 or np.sum(y == 1) == 0:
        raise ValueError("Dataset must contain both positive and negative classes")
    if replicates <= 0:
        raise ValueError("replicates must be positive")

    # Point estimates on full sample
    cand_auc_point = roc_auc_binary(y.tolist(), cand.tolist())
    ref_auc_point = roc_auc_binary(y.tolist(), ref.tolist())
    delta_auc_point = cand_auc_point - ref_auc_point

    cand_pauc_point = float(partial_roc_auc_binary(y.tolist(), cand.tolist(), max_fpr)["standardized_area"])
    ref_pauc_point = float(partial_roc_auc_binary(y.tolist(), ref.tolist(), max_fpr)["standardized_area"])
    delta_pauc_point = cand_pauc_point - ref_pauc_point

    # Stratified grouping
    unique_strata = np.unique(strat)
    strata_indices: list[np.ndarray] = []
    for s in unique_strata:
        idx = np.flatnonzero(strat == s)
        if idx.size == 0:
            raise ValueError(f"Stratum {s!r} is empty")
        strata_indices.append(idx)

    rng = np.random.default_rng(seed)

    cand_aucs = np.empty(replicates, dtype=np.float64)
    ref_aucs = np.empty(replicates, dtype=np.float64)
    delta_aucs = np.empty(replicates, dtype=np.float64)

    cand_paucs = np.empty(replicates, dtype=np.float64)
    ref_paucs = np.empty(replicates, dtype=np.float64)
    delta_paucs = np.empty(replicates, dtype=np.float64)

    for rep in range(replicates):
        sampled_parts = [
            group[rng.integers(0, group.size, size=group.size)]
            for group in strata_indices
        ]
        sample_idx = np.concatenate(sampled_parts)

        y_boot = y[sample_idx]
        cand_boot = cand[sample_idx]
        ref_boot = ref[sample_idx]

        c_auc = roc_auc_binary(y_boot.tolist(), cand_boot.tolist())
        r_auc = roc_auc_binary(y_boot.tolist(), ref_boot.tolist())
        c_pauc = float(partial_roc_auc_binary(y_boot.tolist(), cand_boot.tolist(), max_fpr)["standardized_area"])
        r_pauc = float(partial_roc_auc_binary(y_boot.tolist(), ref_boot.tolist(), max_fpr)["standardized_area"])

        cand_aucs[rep] = c_auc
        ref_aucs[rep] = r_auc
        delta_aucs[rep] = c_auc - r_auc

        cand_paucs[rep] = c_pauc
        ref_paucs[rep] = r_pauc
        delta_paucs[rep] = c_pauc - r_pauc

    d_auc_low, d_auc_high = _percentile_interval(delta_aucs, confidence_level)
    c_auc_low, c_auc_high = _percentile_interval(cand_aucs, confidence_level)
    r_auc_low, r_auc_high = _percentile_interval(ref_aucs, confidence_level)

    d_pauc_low, d_pauc_high = _percentile_interval(delta_paucs, confidence_level)
    c_pauc_low, c_pauc_high = _percentile_interval(cand_paucs, confidence_level)
    r_pauc_low, r_pauc_high = _percentile_interval(ref_paucs, confidence_level)

    return {
        "roc_auc": {
            "candidate_point_estimate": cand_auc_point,
            "reference_point_estimate": ref_auc_point,
            "observed_delta": delta_auc_point,
            "delta_confidence_interval": {"lower": d_auc_low, "upper": d_auc_high},
            "candidate_confidence_interval": {"lower": c_auc_low, "upper": c_auc_high},
            "reference_confidence_interval": {"lower": r_auc_low, "upper": r_auc_high},
        },
        "standardized_pauc_at_0_1": {
            "candidate_point_estimate": cand_pauc_point,
            "reference_point_estimate": ref_pauc_point,
            "observed_delta": delta_pauc_point,
            "delta_confidence_interval": {"lower": d_pauc_low, "upper": d_pauc_high},
            "candidate_confidence_interval": {"lower": c_pauc_low, "upper": c_pauc_high},
            "reference_confidence_interval": {"lower": r_pauc_low, "upper": r_pauc_high},
        },
    }


__all__ = ["paired_stratified_bootstrap"]
