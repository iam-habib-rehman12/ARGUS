"""Frozen-state inference core for the single-shot final evaluation.

This module performs **no** file discovery, role selection or data access. It
receives an already-restored frozen arm state and a caller-supplied feature
matrix plus its recording identities, and returns recording-level scores. Every
access decision, digest check and execution gate lives in the caller so this
kernel can be verified with synthetic fixtures alone.

Nothing here reads a waveform, manifest, split row, cache, checkpoint or
protected artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

from argus.models.compact_cnn import SECTION_TO_CLASS, CompactCnnSpec, SectionReference
from argus.models.compact_cnn import score_known_sections, SpectralStandardizer

WINDOWS_PER_RECORDING = 5
SUPPORTED_AGGREGATIONS = ("mean",)


@dataclass(frozen=True)
class EvaluationWindow:
    """One identity-bearing evaluation window."""

    record_id: str
    section: str
    window_index: int
    label: int


@dataclass(frozen=True)
class ArmScoreSummary:
    """Recording-level scores for one frozen arm on one cohort."""

    record_ids: tuple[str, ...]
    sections: tuple[str, ...]
    labels: tuple[int, ...]
    scores: np.ndarray


def _validate_windows(
    windows: Sequence[EvaluationWindow], features: np.ndarray, spec: CompactCnnSpec
) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 3 or matrix.shape[1:] != (spec.time_frames, spec.mel_bins):
        raise ValueError(
            f"Evaluation features must have shape (n, {spec.time_frames}, {spec.mel_bins})"
        )
    if windows and len(windows) != matrix.shape[0]:
        raise ValueError("Window metadata count differs from the feature matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Evaluation features contain non-finite values")
    return matrix


def _group_records(
    windows: Sequence[EvaluationWindow],
) -> tuple[tuple[str, ...], dict[str, tuple[EvaluationWindow, ...]]]:
    """Require complete, ordered five-window recordings with consistent identity."""

    if not windows:
        raise ValueError("Evaluation cohort is empty")
    by_record: dict[str, list[EvaluationWindow]] = {}
    for window in windows:
        if window.section not in SECTION_TO_CLASS:
            raise ValueError(f"Unknown section: {window.section!r}")
        if window.label not in (0, 1):
            raise ValueError("Evaluation labels must be binary")
        by_record.setdefault(window.record_id, []).append(window)
    for record_id, items in by_record.items():
        indices = sorted(window.window_index for window in items)
        if indices != list(range(WINDOWS_PER_RECORDING)):
            raise ValueError(
                f"Recording {record_id} does not have exactly windows 0-{WINDOWS_PER_RECORDING - 1}"
            )
        sections = {window.section for window in items}
        labels = {window.label for window in items}
        if len(sections) != 1 or len(labels) != 1:
            raise ValueError(f"Recording {record_id} has inconsistent section or label")
    order = tuple(sorted(by_record))
    return order, {record_id: tuple(by_record[record_id]) for record_id in order}


def score_arm(
    *,
    model: torch.nn.Module,
    standardizer: SpectralStandardizer,
    references: Sequence[SectionReference],
    spec: CompactCnnSpec,
    windows: Sequence[EvaluationWindow],
    features: np.ndarray,
    aggregation: str = "mean",
) -> ArmScoreSummary:
    """Score one frozen arm and average its five window distances per recording."""

    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation: {aggregation!r}")
    matrix = _validate_windows(windows, features, spec)
    record_order, grouped = _group_records(windows)

    sections = np.asarray([SECTION_TO_CLASS[window.section] for window in windows], dtype=np.int64)
    standardized = standardizer.transform(matrix, spec.time_frames, spec.mel_bins)

    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        model.eval()
        embeddings: list[np.ndarray] = []
        with torch.no_grad():
            tensor = torch.from_numpy(standardized)
            for start in range(0, tensor.shape[0], spec.batch_size):
                _, embedding = model(tensor[start : start + spec.batch_size])
                embeddings.append(embedding.detach().cpu().numpy().astype(np.float64))
        stacked = np.concatenate(embeddings, axis=0)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)

    if stacked.shape != (matrix.shape[0], spec.embedding_dimension):
        raise ValueError("Encoder produced an unexpected embedding shape")
    if not np.all(np.isfinite(stacked)):
        raise ValueError("Encoder produced non-finite embeddings")

    window_scores = score_known_sections(
        stacked, sections, references, spec.embedding_dimension
    )

    position = {
        (window.record_id, window.window_index): index
        for index, window in enumerate(windows)
    }
    recording_scores = np.empty(len(record_order), dtype=np.float64)
    recording_sections: list[str] = []
    recording_labels: list[int] = []
    for row_index, record_id in enumerate(record_order):
        items = grouped[record_id]
        ordered = sorted(items, key=lambda window: window.window_index)
        values = np.asarray(
            [window_scores[position[(record_id, window.window_index)]] for window in ordered],
            dtype=np.float64,
        )
        recording_scores[row_index] = float(np.mean(values))
        recording_sections.append(ordered[0].section)
        recording_labels.append(ordered[0].label)

    if not np.all(np.isfinite(recording_scores)):
        raise ValueError("Recording scores contain non-finite values")

    return ArmScoreSummary(
        record_ids=record_order,
        sections=tuple(recording_sections),
        labels=tuple(recording_labels),
        scores=recording_scores,
    )


def require_matched_arms(
    control: ArmScoreSummary, treatment: ArmScoreSummary
) -> None:
    """Both arms must describe the identical ordered cohort before any delta."""

    if control.record_ids != treatment.record_ids:
        raise ValueError("Arms do not share the same recording identities")
    if control.sections != treatment.sections:
        raise ValueError("Arms do not share the same section assignment")
    if control.labels != treatment.labels:
        raise ValueError("Arms do not share the same labels")
    if control.scores.shape != treatment.scores.shape:
        raise ValueError("Arms produced different score vector lengths")


def section_metric_rows(
    summary: ArmScoreSummary, metric: Mapping[str, float] | None = None
) -> Mapping[str, tuple[float, ...]]:
    """Return the ordered section labels present in a scored cohort."""

    observed: dict[str, list[float]] = {}
    for index, section in enumerate(summary.sections):
        observed.setdefault(section, []).append(float(summary.scores[index]))
    return {section: tuple(values) for section, values in sorted(observed.items())}
