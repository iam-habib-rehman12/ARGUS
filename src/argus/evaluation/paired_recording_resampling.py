"""Generated-only whole-unit resampling mechanics; no confidence intervals.

Unit labels describe synthetic fixtures, not verified real recording sessions.
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import numpy as np

from argus.data.leakage import HASH_PATTERN
from argus.evaluation.matched_reference_grid import ARMS, CONDITIONS, SEEDS, SECTIONS


@dataclass(frozen=True)
class GeneratedScorePanel:
    record_ids: tuple[str, ...]
    parent_hashes: tuple[str, ...]
    sections: tuple[str, ...]
    labels: tuple[int, ...]
    known_lineages: tuple[str, ...]
    unit_ids: tuple[str, ...]
    split_roles: tuple[str, ...]
    domains: tuple[str, ...]
    scores: np.ndarray  # parent x fixed seed x condition x arm
    identity_sha256: str


@dataclass(frozen=True)
class WholeUnitDraws:
    panel_sha256: str
    seed: int
    unit_ids: tuple[str, ...]
    unit_multiplicities: np.ndarray
    recording_multiplicities: np.ndarray
    draws_sha256: str


def _panel_hash(metadata, scores):
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    digest.update(str(scores.shape).encode())
    digest.update(np.asarray(scores, dtype="<f8").tobytes())
    return digest.hexdigest()


def make_generated_score_panel(*, record_ids: Sequence[str], parent_hashes: Sequence[str],
                               sections: Sequence[str], labels: Sequence[int],
                               known_lineages: Sequence[str], unit_ids: Sequence[str],
                               split_roles: Sequence[str], domains: Sequence[str], scores) -> GeneratedScorePanel:
    """Reject unsupported/unknown identities before inspecting score values."""
    columns = [tuple(values) for values in (record_ids, parent_hashes, sections, labels, known_lineages, unit_ids, split_roles, domains)]
    n = len(columns[0])
    if not n or any(len(values) != n for values in columns):
        raise ValueError("Resampling metadata columns must be non-empty and equal in length")
    record_ids, parent_hashes, sections, labels, known_lineages, unit_ids, split_roles, domains = columns
    if len(set(record_ids)) != n or len(set(parent_hashes)) != n:
        raise ValueError("Generated panel has duplicate parent IDs or byte hashes")
    lineage_units = {}
    for record, parent_hash, section, label, lineage, unit, role, domain in zip(*columns):
        if (not isinstance(record, str) or not record.startswith("synthetic:")
                or not isinstance(parent_hash, str) or not HASH_PATTERN.fullmatch(parent_hash)
                or section not in SECTIONS or type(label) is not int or label not in (0, 1)
                or not isinstance(lineage, str) or not lineage.startswith("synthetic:")
                or not isinstance(unit, str) or not unit.startswith("synthetic:unit:")
                or role != "model_selection_source" or domain != "source"):
            raise ValueError("Only generated parents with explicit known grouping are supported")
        if lineage in lineage_units and lineage_units[lineage] != unit:
            raise ValueError("A known recording/session lineage cannot be split between sampling units")
        lineage_units[lineage] = unit
    if any({label for section, label in zip(sections, labels) if section == required} != {0, 1} for required in SECTIONS):
        raise ValueError("Each original section requires both classes")
    matrix = np.asarray(scores)
    shape = (n, len(SEEDS), len(CONDITIONS), len(ARMS))
    if matrix.shape != shape or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
        raise ValueError("Generated panel requires finite float64 parent/seed/condition/arm scores")
    matrix = matrix.copy()
    matrix.setflags(write=False)
    identity = _panel_hash(columns, matrix)
    return GeneratedScorePanel(*columns, matrix, identity)


def _check_panel(panel):
    metadata = (panel.record_ids, panel.parent_hashes, panel.sections, panel.labels, panel.known_lineages, panel.unit_ids,
                panel.split_roles, panel.domains)
    if _panel_hash(metadata, panel.scores) != panel.identity_sha256 or not np.isfinite(panel.scores).all():
        raise ValueError("Generated score panel snapshot changed")


def _draw_hash(panel_hash, seed, units, unit_counts, record_counts):
    digest = hashlib.sha256(json.dumps([panel_hash, seed, units], separators=(",", ":")).encode())
    for values in (unit_counts, record_counts):
        digest.update(str(values.shape).encode())
        digest.update(np.asarray(values, dtype="<i8").tobytes())
    return digest.hexdigest()


def draw_whole_generated_units(panel: GeneratedScorePanel, *, replicates: int, seed: int) -> WholeUnitDraws:
    """Draw whole units globally; one multiplicity applies to every parent vector.

    Groups may span sections/classes. No window, arm, seed or condition is
    independently sampled. Counts and RNG must be supplied explicitly.
    """
    _check_panel(panel)
    if type(replicates) is not int or replicates <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Resampling requires a positive replicate count and nonnegative integer RNG seed")
    units = tuple(sorted(set(panel.unit_ids)))
    if len(units) < 2:
        raise ValueError("One sampling unit cannot support this resampling witness")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(units), size=(replicates, len(units)))
    unit_counts = np.stack([np.bincount(row, minlength=len(units)) for row in indices]).astype(np.int64)
    unit_index = {unit: index for index, unit in enumerate(units)}
    record_counts = unit_counts[:, [unit_index[unit] for unit in panel.unit_ids]].copy()
    _check_panel(panel)
    digest = _draw_hash(panel.identity_sha256, seed, units, unit_counts, record_counts)
    unit_counts.setflags(write=False)
    record_counts.setflags(write=False)
    return WholeUnitDraws(panel.identity_sha256, seed, units, unit_counts, record_counts, digest)


def validate_sampled_class_coverage(panel: GeneratedScorePanel, draws: WholeUnitDraws) -> dict[str, object]:
    """Stop on any missing required class; never discard or redraw replicates."""
    _check_panel(panel)
    if (draws.panel_sha256 != panel.identity_sha256
            or _draw_hash(draws.panel_sha256, draws.seed, draws.unit_ids, draws.unit_multiplicities,
                          draws.recording_multiplicities) != draws.draws_sha256):
        raise ValueError("Resampling draw snapshot changed or belongs to a different panel")
    units = tuple(sorted(set(panel.unit_ids)))
    if (len(units) < 2 or type(draws.seed) is not int or draws.seed < 0
            or draws.unit_ids != units or draws.unit_multiplicities.ndim != 2 or not len(draws.unit_multiplicities)
            or draws.unit_multiplicities.shape[1] != len(units)
            or draws.recording_multiplicities.shape != (len(draws.unit_multiplicities), len(panel.record_ids))
            or draws.unit_multiplicities.dtype != np.int64 or draws.recording_multiplicities.dtype != np.int64
            or np.any(draws.unit_multiplicities < 0) or np.any(draws.recording_multiplicities < 0)
            or np.any(draws.unit_multiplicities.sum(axis=1) != len(units))):
        raise ValueError("Invalid resampling unit identities, count shape or multiplicities")
    expected = draws.unit_multiplicities[:, [draws.unit_ids.index(unit) for unit in panel.unit_ids]]
    if not np.array_equal(expected, draws.recording_multiplicities):
        raise ValueError("Sampling unit was split across recording vectors")
    for section in SECTIONS:
        for label in (0, 1):
            mask = [s == section and y == label for s, y in zip(panel.sections, panel.labels)]
            missing = np.flatnonzero(draws.recording_multiplicities[:, mask].sum(axis=1) == 0)
            if len(missing):
                raise ValueError(f"Undefined required cell: replicate {int(missing[0])}, section {section}, label {label}; abort without redraw")
    return {"evidence_kind": "generated_group_resampling_mechanics_only", "replicates": len(expected),
            "sampling_units": len(draws.unit_ids), "original_recording_count": len(panel.record_ids),
            "full_paired_vectors_preserved": True, "replicates_discarded_or_redrawn": 0,
            "confidence_intervals_computed": False, "research_method_adopted": False}
