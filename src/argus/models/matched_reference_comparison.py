"""Synthetic comparison orchestration with three-cohort preflight.

No real-data loader, encoder training or scientific acceptance rule is provided.
The fixtures contain generated matrices and identifier bytes, not decoded audio.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import tomllib

import numpy as np
import torch
from torch import nn

from argus.data.leakage import HASH_PATTERN, RecordingIdentity
from argus.models.compact_cnn import CompactSectionEncoder, SECTION_TO_CLASS
from argus.models.matched_reference_b5 import (
    FIT_ROLE,
    CleanWindowBatch,
    MatchedReferenceContract,
    MatchedReferencePair,
    PairedRecordingScores,
    _check_batch,
    _check_pair_state,
    clean_feature_sha256,
    fit_matched_clean_references,
    fit_matched_normal_thresholds,
    load_matched_reference_contract,
    score_matched_clean_windows,
    validate_clean_window_batch,
)


COHORT_ROLES = {
    "training": FIT_ROLE,
    "calibration": "threshold_calibration_source",
    "selection": "model_selection_source",
}
SOURCE_PATHS = {
    "contract": "configs/experiments/b5_matched_reference_contract_v1.toml",
    "component": "src/argus/models/matched_reference_b5.py",
}


@dataclass(frozen=True)
class ComparisonSmokeSpec:
    check_id: str
    contract: MatchedReferenceContract
    random_seed: int
    source_hashes: Mapping[str, str]
    configuration_sha256: str


@dataclass(frozen=True)
class ComparisonCohorts:
    training: CleanWindowBatch
    calibration: CleanWindowBatch
    selection: CleanWindowBatch


@dataclass(frozen=True)
class CohortIdentity:
    name: str
    role: str
    parent_ids: frozenset[str]
    parent_hashes: frozenset[str]
    known_lineages: frozenset[str]
    window_count: int
    features_sha256: str
    lineage_sha256: str


@dataclass(frozen=True)
class MatchedComparison:
    pair: MatchedReferencePair
    cohorts: tuple[CohortIdentity, ...]
    calibration_scores: PairedRecordingScores
    thresholds: tuple[Mapping[str, object], ...]
    selection_scores: PairedRecordingScores


def load_comparison_smoke_spec(path: Path, root: Path) -> ComparisonSmokeSpec:
    """Validate source bindings and synthetic scope before generating fixtures."""
    resolved = path.resolve()
    if resolved.suffix.lower() != ".toml" or any(
        resolved.is_relative_to((root / directory).resolve())
        for directory in ("data", "results", "outputs")
    ):
        raise ValueError("Smoke configuration must be a TOML source outside data/results/outputs")
    raw = path.read_bytes()
    payload = tomllib.loads(raw.decode("utf-8"))
    if (
        type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
        or payload.get("check_id") != "b5-matched-reference-comparison-smoke-v1"
        or set(payload) != {"schema_version", "check_id", "scope", "sources", "fixture"}
        or payload["scope"] != {
            "mode": "synthetic_comparison_only",
            "real_data_execution_enabled": False,
            "train_encoders": False,
        }
        or payload["scope"]["real_data_execution_enabled"] is not False
        or payload["scope"]["train_encoders"] is not False
    ):
        raise ValueError("Comparison smoke scope drifted")
    fixture = payload["fixture"]
    if (
        set(fixture) != {"random_seed", "parents_per_section_and_class", "selection_conditions"}
        or type(fixture["random_seed"]) is not int
        or fixture["random_seed"] < 0
        or type(fixture["parents_per_section_and_class"]) is not int
        or fixture["parents_per_section_and_class"] != 1
        or fixture["selection_conditions"] != ["normal", "anomaly"]
    ):
        raise ValueError("Comparison fixture contract drifted")
    sources = payload["sources"]
    if set(sources) != {f"{name}_{suffix}" for name in SOURCE_PATHS for suffix in ("path", "sha256")}:
        raise ValueError("Unexpected comparison source bindings")
    hashes = {}
    for name, expected_path in SOURCE_PATHS.items():
        if sources[f"{name}_path"] != expected_path:
            raise ValueError("Comparison source paths must name reviewed code/configuration")
        source = (root / expected_path).resolve()
        if not source.is_relative_to(root.resolve()):
            raise ValueError("Comparison source escapes the repository")
        expected = sources[f"{name}_sha256"]
        if not isinstance(expected, str) or not HASH_PATTERN.fullmatch(expected):
            raise ValueError("Comparison source requires a SHA-256 binding")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Comparison source SHA-256 mismatch")
        hashes[expected_path] = expected
    return ComparisonSmokeSpec(
        payload["check_id"],
        load_matched_reference_contract(root / SOURCE_PATHS["contract"], root),
        fixture["random_seed"], MappingProxyType(hashes), hashlib.sha256(raw).hexdigest(),
    )


def _cohort_identity(
    contract: MatchedReferenceContract, name: str, batch: CleanWindowBatch,
) -> CohortIdentity:
    """Check roles before feature access; derive identity from bound lineage rows."""
    role = COHORT_ROLES[name]
    if not batch.rows or any(row.get("inherited_split_role") != role for row in batch.rows):
        raise ValueError(f"{name} cohort must contain {role} only")
    by_parent = {}
    for row in batch.rows:
        if row.get("domain") != "source" or row.get("input_condition") != "clean" or row.get("augmentation_applied") is not False:
            raise ValueError(f"{name} cohort requires clean source windows")
        label, condition = row.get("label"), row.get("condition_label")
        if type(label) is not int or condition not in {"normal", "anomaly"} or label != (condition == "anomaly"):
            raise ValueError(f"{name} cohort has inconsistent class metadata")
        if name != "selection" and label != 0:
            raise ValueError(f"{name} cohort must contain normals only")
        if row.get("section") not in SECTION_TO_CLASS:
            raise ValueError(f"{name} cohort has an unknown section")
        parent_id, parent_hash = row.get("parent_file_id"), row.get("parent_file_sha256")
        lineage = row.get("parent_recording_lineage")
        if (not isinstance(parent_id, str) or not parent_id.startswith("synthetic:")
                or not isinstance(parent_hash, str) or not HASH_PATTERN.fullmatch(parent_hash)
                or not isinstance(lineage, str) or not lineage.strip()):
            raise ValueError(f"{name} cohort has invalid parent identity")
        identity = (
            parent_hash, lineage, row["section"], row["domain"], condition,
            label, row.get("inherited_access_class"), row.get("parent_sample_count"),
        )
        if parent_id in by_parent and by_parent[parent_id] != identity:
            raise ValueError(f"{name} cohort has inconsistent sibling-window metadata")
        by_parent[parent_id] = identity
    ids = frozenset(by_parent)
    hashes = frozenset(identity[0] for identity in by_parent.values())
    known = frozenset(identity[1] for identity in by_parent.values()) - contract.leakage.unknown_lineage_values
    if ids != batch.parent_ids or hashes != batch.parent_hashes or known != batch.known_parent_lineages:
        raise ValueError(f"{name} cohort identity index differs from lineage rows")
    if len(hashes) != len(ids):
        raise ValueError(f"{name} cohort has duplicate byte identities")
    _check_batch(batch)
    return CohortIdentity(
        name, role, ids, hashes, known, len(batch.rows),
        batch.features_sha256, batch.lineage_sha256,
    )


def validate_comparison_cohorts(
    contract: MatchedReferenceContract, cohorts: ComparisonCohorts,
) -> tuple[CohortIdentity, ...]:
    """Reject pairwise ID, byte-hash and known-session overlap before fitting."""
    identities = tuple(
        _cohort_identity(contract, name, getattr(cohorts, name))
        for name in COHORT_ROLES
    )
    for left, right in combinations(identities, 2):
        for label, field in (
            ("parent ID", "parent_ids"), ("parent SHA-256", "parent_hashes"),
            ("known recording lineage", "known_lineages"),
        ):
            if getattr(left, field) & getattr(right, field):
                raise ValueError(f"{left.name}/{right.name} {label} overlap")
    return identities


def compare_matched_reference_cohorts(
    contract: MatchedReferenceContract, cohorts: ComparisonCohorts,
    control: nn.Module, treatment: nn.Module,
) -> MatchedComparison:
    """Orchestrate references, paired clean calibration and selection scoring."""
    identities = validate_comparison_cohorts(contract, cohorts)
    pair = fit_matched_clean_references(contract, cohorts.training, control, treatment)
    calibration = score_matched_clean_windows(pair, cohorts.calibration)
    if validate_comparison_cohorts(contract, cohorts) != identities:
        raise ValueError("Comparison cohort bindings changed before calibration")
    thresholds = fit_matched_normal_thresholds(calibration)
    selection = score_matched_clean_windows(pair, cohorts.selection)
    if validate_comparison_cohorts(contract, cohorts) != identities:
        raise ValueError("Comparison cohort bindings changed during scoring")
    _check_pair_state(pair)
    return MatchedComparison(pair, identities, calibration, thresholds, selection)


def generate_comparison_fixtures(spec: ComparisonSmokeSpec) -> ComparisonCohorts:
    """Generate matrices and identifier-byte evidence; never decode/load audio."""
    rng = np.random.default_rng(spec.random_seed)
    batches = {}
    for name, role in COHORT_ROLES.items():
        conditions = ("normal", "anomaly") if name == "selection" else ("normal",)
        parents, payloads, sample_counts, rows = {}, {}, {}, []
        for section in SECTION_TO_CLASS:
            for condition in conditions:
                parent_id = f"synthetic:{name}:{section}:{condition}"
                payload = parent_id.encode("ascii")  # Identifier bytes, not PCM or WAV.
                parent_hash = hashlib.sha256(payload).hexdigest()
                lineage = f"synthetic-session:{name}:{section}:{condition}"
                access = "fit" if name == "training" else "development"
                parents[parent_id] = RecordingIdentity(
                    parent_id, f"{name}-{section}-{condition}.fixture", parent_hash,
                    section, "source", "synthetic", "synthetic", condition,
                    lineage, "none", role, access,
                )
                payloads[parent_id], sample_counts[parent_id] = payload, 160000
                for window in range(5):
                    rows.append({
                        "artifact_id": f"{parent_id}:window:{window}", "artifact_kind": "window",
                        "parent_file_id": parent_id, "parent_file_sha256": parent_hash,
                        "parent_recording_lineage": lineage, "inherited_split_role": role,
                        "inherited_access_class": access, "section": section, "domain": "source",
                        "condition_label": condition, "label": int(condition == "anomaly"),
                        "window_index": window, "start_sample": window * 32000,
                        "end_sample": (window + 1) * 32000, "input_condition": "clean",
                        "augmentation_applied": False,
                    })
        features = rng.normal(size=(len(rows), spec.contract.model.time_frames, spec.contract.model.mel_bins)).astype(np.float32)
        batches[name] = validate_clean_window_batch(
            spec.contract, features, rows, parents=parents, parent_bytes=payloads,
            parent_sample_counts=sample_counts, expected_features_sha256=clean_feature_sha256(features),
        )
    return ComparisonCohorts(**batches)


def run_comparison_smoke(spec: ComparisonSmokeSpec) -> dict[str, object]:
    """Run untrained configured encoders; return software-mechanics evidence."""
    cohorts = generate_comparison_fixtures(spec)
    with torch.random.fork_rng():
        torch.manual_seed(spec.contract.synthetic_seeds["control_initialization_seed"])
        control = CompactSectionEncoder(spec.contract.model)
        torch.manual_seed(spec.contract.synthetic_seeds["treatment_initialization_seed"])
        treatment = CompactSectionEncoder(spec.contract.model)
    comparison = compare_matched_reference_cohorts(spec.contract, cohorts, control, treatment)
    return {
        "schema_version": 1,
        "check_id": spec.check_id,
        "evidence_kind": "synthetic_software_mechanics_only",
        "status": "SYNTHETIC_CHECK_COMPLETED",
        "encoder_origin": "deterministic_random_initialization_fixture_only",
        "encoder_training_performed": False,
        "real_data_execution_enabled": False,
        "scientific_acceptance_evaluated": False,
        "gate0_passed": False,
        "configuration_sha256": spec.configuration_sha256,
        "source_hashes": dict(spec.source_hashes),
        "cohorts": [
            {
                "name": identity.name, "role": identity.role,
                "synthetic_parent_count": len(identity.parent_ids),
                "synthetic_window_count": identity.window_count,
                "features_sha256": identity.features_sha256,
                "lineage_sha256": identity.lineage_sha256,
                "window_lineage": [
                    dict(row) for row in getattr(cohorts, identity.name).rows
                ],
            }
            for identity in comparison.cohorts
        ],
        "arms": [
            {
                "arm_id": arm.arm_id, "model_sha256": arm.model_sha256,
                "reference_sha256": arm.references_sha256,
                "calibration": dict(threshold),
                "selection_recording_scores": [
                    {**dict(row), "score_exceeds_clean_calibration_threshold": row["score"] >= threshold["threshold"]}
                    for row in rows
                ],
            }
            for arm, threshold, rows in zip(
                comparison.pair.arms, comparison.thresholds,
                comparison.selection_scores.rows_by_arm, strict=True,
            )
        ],
    }
