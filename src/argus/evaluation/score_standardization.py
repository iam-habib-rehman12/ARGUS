"""Production per-section anomaly score standardization for multi-section calibration.

Addresses the Section 02 global threshold collapse by fitting affine location-scale
parameters strictly on `model_train_source_normal` scores before cross-section
threshold calibration or score pooling:

- Method A (z-score):
    s_std = (s - mu_section) / (sigma_section + epsilon)
- Method B (Robust IQR):
    s_std = (s - median_section) / (IQR_section + epsilon)

Because (scale + epsilon) > 0 for all epsilon > 0, the transformation is a strictly
increasing affine map within each section—preserving within-section ROC-AUC and pAUC
monotonically while eliminating inter-section scale and dispersion skew.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping, Sequence, TypeVar, overload

import numpy as np

from argus.evaluation.diagnostic_analysis import DiagnosticScoreRecord
from argus.evaluation.metrics import ScoreRecord


FIT_SCORE_ROLE = "model_train_source_normal"
CALIBRATION_FIT_SCORE_ROLE = "threshold_calibration_source"
PERMITTED_STANDARDIZER_FIT_ROLES = frozenset(
    {
        FIT_SCORE_ROLE,
        CALIBRATION_FIT_SCORE_ROLE,
    }
)
SUPPORTED_METHODS = frozenset({"zscore", "iqr"})

FORBIDDEN_FIT_ROLES = frozenset(
    {
        "model_selection_source",
        "threshold_calibration_source",
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)

PROTECTED_HOLD_OUT_ROLES = frozenset(
    {
        "normal_validation_source",
        "reserved_target_adaptation_normal",
        "final_source_test",
        "final_target_test",
    }
)


class ScoreStandardizationLeakageError(ValueError):
    """Raised when non-training or anomalous records are passed to standardizer fitting."""


@dataclass(frozen=True)
class SectionScaleMoments:
    """Fitted affine location and scale moments for a single machine section."""

    section: str
    method: str
    center: float
    scale: float
    epsilon: float
    sample_count: int
    near_zero_scale: bool

    @property
    def effective_denominator(self) -> float:
        return float(self.scale + self.epsilon)


@dataclass(frozen=True)
class SectionScoreStandardizer:
    """Frozen per-section score standardizer fitted strictly on training normals."""

    method: str
    epsilon: float
    fit_role: str
    moments_by_section: Mapping[str, SectionScaleMoments]
    standardizer_sha256: str

    def transform_value(self, section: str, score: float) -> float:
        """Apply the frozen section-specific affine transformation to a scalar score."""
        if not math.isfinite(score):
            raise ValueError(f"Cannot standardize non-finite score: {score}")
        if section not in self.moments_by_section:
            raise KeyError(
                f"Section {section!r} is not present in fitted SectionScoreStandardizer "
                f"(available: {sorted(self.moments_by_section.keys())})"
            )
        moments = self.moments_by_section[section]
        return float((score - moments.center) / (moments.scale + self.epsilon))

    def to_dict(self) -> dict[str, Any]:
        """Serialize standardizer parameters for reproducible experiment reports."""
        return {
            "method": self.method,
            "epsilon": self.epsilon,
            "fit_role": self.fit_role,
            "standardizer_sha256": self.standardizer_sha256,
            "sections": {
                sec: asdict(moments)
                for sec, moments in sorted(self.moments_by_section.items())
            },
        }


def _extract_record_fields(
    item: ScoreRecord | DiagnosticScoreRecord | Mapping[str, Any],
) -> tuple[str, str, str, int, str, float]:
    """Extract (record_id, section, condition_label, label, role, score) from supported types."""
    if isinstance(item, ScoreRecord):
        return (
            item.record_id,
            item.section,
            item.condition_label,
            int(item.label),
            item.data_role,
            float(item.score),
        )
    if isinstance(item, DiagnosticScoreRecord):
        return (
            item.record_id,
            item.section,
            item.condition_label,
            int(item.label),
            item.split_role,
            float(item.score),
        )
    if isinstance(item, Mapping):
        record_id = str(item.get("record_id", ""))
        section = str(item["section"])
        condition_label = str(item.get("condition_label", "normal"))
        label = int(item.get("label", 0))
        role = str(item.get("split_role") or item.get("data_role") or "")
        score = float(item["score"])
        return (record_id, section, condition_label, label, role, score)
    raise TypeError(f"Unsupported score record type: {type(item)!r}")


def _compute_standardizer_hash(
    method: str,
    epsilon: float,
    fit_role: str,
    moments_by_section: Mapping[str, SectionScaleMoments],
) -> str:
    payload = {
        "method": method,
        "epsilon": epsilon,
        "fit_role": fit_role,
        "sections": {
            sec: asdict(moments)
            for sec, moments in sorted(moments_by_section.items())
        },
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def fit_section_score_standardizer(
    train_scores: Sequence[ScoreRecord | DiagnosticScoreRecord | Mapping[str, Any]],
    method: str = "zscore",
    epsilon: float = 1e-8,
    *,
    fit_role: str = FIT_SCORE_ROLE,
) -> SectionScoreStandardizer:
    """Fit per-section affine standardization strictly on normal records of `fit_role`.

    Parameters
    ----------
    train_scores:
        Sequence of normal score records originating strictly from `fit_role`.
    method:
        Either `"zscore"` (mean / standard deviation) or `"iqr"` (median / interquartile range).
    epsilon:
        Strictly positive additive constant in the denominator `(scale + epsilon)` for
        numerical stability under near-zero variance.
    fit_role:
        Governance role permitted for fitting location/scale moments (`"model_train_source_normal"`
        by default per ADR-001 Option A, or `"threshold_calibration_source"` per ADR-001 Option B / PSD §14).
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported standardization method {method!r}; expected one of {sorted(SUPPORTED_METHODS)}"
        )
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(f"epsilon must be finite and strictly positive, got {epsilon}")
    if fit_role not in PERMITTED_STANDARDIZER_FIT_ROLES or fit_role in PROTECTED_HOLD_OUT_ROLES:
        raise ScoreStandardizationLeakageError(
            f"Zero-leakage violation: fit_role {fit_role!r} is not permitted for "
            f"SectionScoreStandardizer (permitted: {sorted(PERMITTED_STANDARDIZER_FIT_ROLES)})."
        )
    if not train_scores:
        raise ValueError("train_scores cannot be empty when fitting SectionScoreStandardizer")

    grouped: dict[str, list[float]] = {}
    for item in train_scores:
        record_id, section, condition_label, label, role, score = _extract_record_fields(item)
        if role in PROTECTED_HOLD_OUT_ROLES or role != fit_role:
            raise ScoreStandardizationLeakageError(
                f"Zero-leakage violation: record {record_id!r} has role {role!r}. "
                f"SectionScoreStandardizer must be fitted strictly on {fit_role!r}."
            )
        if label != 0 or condition_label != "normal":
            raise ScoreStandardizationLeakageError(
                f"Zero-leakage violation: record {record_id!r} has label={label}, "
                f"condition_label={condition_label!r}. Only normal records are permitted."
            )
        if not math.isfinite(score):
            raise ValueError(f"Training record {record_id!r} has non-finite score {score}")
        grouped.setdefault(section, []).append(score)

    moments_by_section: dict[str, SectionScaleMoments] = {}
    for section in sorted(grouped.keys()):
        values = np.asarray(grouped[section], dtype=np.float64)
        if values.size < 2:
            raise ValueError(
                f"Section {section!r} requires at least 2 training normal scores to fit scale, got {values.size}"
            )
        if method == "zscore":
            center = float(np.mean(values))
            scale = float(np.std(values, ddof=0))
        else:
            q25, median, q75 = np.percentile(values, [25.0, 50.0, 75.0])
            center = float(median)
            scale = float(q75 - q25)

        near_zero = bool(scale < 1e-9)
        moments_by_section[section] = SectionScaleMoments(
            section=section,
            method=method,
            center=center,
            scale=scale,
            epsilon=float(epsilon),
            sample_count=int(values.size),
            near_zero_scale=near_zero,
        )

    digest = _compute_standardizer_hash(method, float(epsilon), fit_role, moments_by_section)
    return SectionScoreStandardizer(
        method=method,
        epsilon=float(epsilon),
        fit_role=fit_role,
        moments_by_section=moments_by_section,
        standardizer_sha256=digest,
    )


TScoreItem = TypeVar("TScoreItem", ScoreRecord, DiagnosticScoreRecord, Mapping[str, Any])


@overload
def standardize_scores(
    scores: Sequence[ScoreRecord],
    standardizer: SectionScoreStandardizer,
    *,
    allow_protected_roles: bool = False,
) -> tuple[ScoreRecord, ...]: ...


@overload
def standardize_scores(
    scores: Sequence[DiagnosticScoreRecord],
    standardizer: SectionScoreStandardizer,
    *,
    allow_protected_roles: bool = False,
) -> tuple[DiagnosticScoreRecord, ...]: ...


@overload
def standardize_scores(
    scores: Sequence[Mapping[str, Any]],
    standardizer: SectionScoreStandardizer,
    *,
    allow_protected_roles: bool = False,
) -> tuple[dict[str, Any], ...]: ...


def standardize_scores(
    scores: Sequence[ScoreRecord | DiagnosticScoreRecord | Mapping[str, Any]],
    standardizer: SectionScoreStandardizer,
    *,
    allow_protected_roles: bool = False,
) -> tuple[Any, ...]:
    """Transform a sequence of score records using a frozen `SectionScoreStandardizer`."""
    transformed: list[Any] = []
    for item in scores:
        record_id, section, _, _, role, raw_score = _extract_record_fields(item)
        if not allow_protected_roles and role in PROTECTED_HOLD_OUT_ROLES:
            raise ScoreStandardizationLeakageError(
                f"Protected role {role!r} on record {record_id!r} cannot be transformed "
                "during development without explicit Gate 6 authorization."
            )
        std_score = standardizer.transform_value(section, raw_score)
        if isinstance(item, ScoreRecord):
            transformed.append(replace(item, score=std_score))
        elif isinstance(item, DiagnosticScoreRecord):
            transformed.append(replace(item, score=std_score))
        elif isinstance(item, Mapping):
            updated = dict(item)
            updated["raw_score"] = raw_score
            updated["score"] = std_score
            transformed.append(updated)
        else:
            raise TypeError(f"Unsupported score record type: {type(item)!r}")
    return tuple(transformed)


def aggregate_training_recording_scores(
    lineage_rows: Sequence[Mapping[str, Any]],
    training_indices: Sequence[int] | np.ndarray,
    window_scores: Sequence[float] | np.ndarray,
    expected_windows: int = 5,
) -> tuple[ScoreRecord, ...]:
    """Aggregate window-level training scores into recording-level `ScoreRecord` objects.

    Enforces that all indexed rows belong strictly to `model_train_source_normal`
    and have normal condition (`label == 0`).
    """
    indices = np.asarray(training_indices, dtype=np.int64)
    scores = np.asarray(window_scores, dtype=np.float64)
    if indices.ndim != 1 or scores.shape != (indices.size,) or not np.all(np.isfinite(scores)):
        raise ValueError("Training window scores do not align with training_indices or contain non-finite values")
    if expected_windows <= 0:
        raise ValueError("expected_windows must be positive")

    grouped: dict[str, list[tuple[Mapping[str, Any], float]]] = {}
    for idx, score in zip(indices.tolist(), scores.tolist(), strict=True):
        row = lineage_rows[int(idx)]
        role = str(row.get("inherited_split_role") or row.get("split_role") or "")
        label = int(row.get("label", 0))
        cond = str(row.get("condition_label", "normal"))
        rec_id = str(row["parent_file_id"])
        if role != FIT_SCORE_ROLE or label != 0 or cond != "normal":
            raise ScoreStandardizationLeakageError(
                f"Zero-leakage violation in training score aggregation for {rec_id!r}: "
                f"role={role!r}, label={label}, condition_label={cond!r}"
            )
        grouped.setdefault(rec_id, []).append((row, float(score)))

    records: list[ScoreRecord] = []
    for record_id in sorted(grouped.keys()):
        members = grouped[record_id]
        if len(members) != expected_windows:
            raise ValueError(
                f"Training recording {record_id!r} has {len(members)} windows, expected {expected_windows}"
            )
        first = members[0][0]
        mean_score = float(np.mean([val for _, val in members]))
        records.append(
            ScoreRecord(
                record_id=record_id,
                fixture_partition="train_normal",
                domain=str(first.get("domain", "source")),
                section=str(first["section"]),
                condition_label="normal",
                label=0,
                score=mean_score,
                data_role=FIT_SCORE_ROLE,
            )
        )
    return tuple(records)


__all__ = [
    "CALIBRATION_FIT_SCORE_ROLE",
    "FIT_SCORE_ROLE",
    "FORBIDDEN_FIT_ROLES",
    "PERMITTED_STANDARDIZER_FIT_ROLES",
    "PROTECTED_HOLD_OUT_ROLES",
    "SUPPORTED_METHODS",
    "ScoreStandardizationLeakageError",
    "SectionScaleMoments",
    "SectionScoreStandardizer",
    "aggregate_training_recording_scores",
    "fit_section_score_standardizer",
    "standardize_scores",
]
