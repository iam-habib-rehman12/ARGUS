"""In-memory, synthetic-only matched-clean-reference B5 contract.

No dataset loader, training loop, augmentation provider, artifact writer or
experimental decision is exposed. Parent bytes and clean-feature hashes are
supplied by the fixture caller; this boundary is not a real-data admission gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
import tomllib

import numpy as np
import torch
from torch import nn

from argus.data.leakage import (
    HASH_PATTERN, STRICT_DG, LeakageSpec, RecordingIdentity,
    authorize_operation, load_leakage_spec, validate_derivative_records,
)
from argus.evaluation.metrics import ScoreRecord, fit_conservative_normal_threshold
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings
from argus.models.compact_cnn import (
    SECTION_TO_CLASS, CompactCnnSpec, SectionReference, SpectralStandardizer,
    _array_sha256, _exact_runtime, _fingerprint_model, _reference_fingerprint,
    fit_section_references, fit_spectral_standardizer, load_compact_cnn_spec,
    score_known_sections,
)


FIT_ROLE = "model_train_source_normal"
SCORE_ROLES = frozenset(("threshold_calibration_source", "model_selection_source"))
SOURCE_CONFIG_PATHS = {
    "model_config": "configs/models/compact_cnn_v1.toml",
    "leakage_config": "configs/leakage/mimii_due_pump_development_v2.toml",
}
POLICY = {
    "input_condition": "clean", "reference_fit_role": FIT_ROLE,
    "reference_estimator": "section_conditional_ledoit_wolf",
    "reference_fit_unit": "training_window_embedding", "recording_windows": 5,
    "window_samples": 32000, "aggregation": "mean", "score_standardization": "none",
    "maximum_calibration_normal_fpr": 0.1,
}


@dataclass(frozen=True)
class MatchedReferenceContract:
    contract_id: str
    model: CompactCnnSpec
    leakage: LeakageSpec
    synthetic_seeds: Mapping[str, int]


@dataclass(frozen=True)
class CleanWindowBatch:
    features: np.ndarray
    rows: tuple[Mapping[str, object], ...]
    features_sha256: str
    lineage_sha256: str
    parent_ids: frozenset[str]
    parent_hashes: frozenset[str]
    known_parent_lineages: frozenset[str]


@dataclass(frozen=True)
class ReferenceArm:
    arm_id: str
    model: nn.Module
    model_sha256: str
    references: tuple[SectionReference, ...]
    references_sha256: str


@dataclass(frozen=True)
class MatchedReferencePair:
    contract: MatchedReferenceContract
    training: CleanWindowBatch
    standardizer: SpectralStandardizer
    arms: tuple[ReferenceArm, ReferenceArm]


@dataclass(frozen=True)
class PairedRecordingScores:
    pair: MatchedReferencePair
    batch: CleanWindowBatch
    rows_by_arm: tuple[tuple[Mapping[str, object], ...], ...]
    records_by_arm: tuple[tuple[ScoreRecord, ...], ...]


def load_matched_reference_contract(path: Path, root: Path) -> MatchedReferenceContract:
    """Read pinned source policies only; never open their declared data paths."""
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    if (type(payload.get("schema_version")) is not int or payload.get("schema_version") != 1
            or payload.get("contract_id") != "b5-matched-reference-contract-v1"
            or set(payload) != {"schema_version", "contract_id", "scope", "sources", "policy", "synthetic"}
            or payload["scope"] != {"mode": "synthetic_contract_only", "real_data_execution_enabled": False}
            or payload["scope"]["real_data_execution_enabled"] is not False
            or payload["policy"] != POLICY):
        raise ValueError("Matched-reference synthetic scope or fixed policy drifted")
    sources = payload["sources"]
    expected_source_keys = {f"{name}_{suffix}" for name in ("model_config", "leakage_config") for suffix in ("path", "sha256")}
    if set(sources) != expected_source_keys:
        raise ValueError("Only model and leakage source configurations are permitted")
    paths: dict[str, Path] = {}
    for name in ("model_config", "leakage_config"):
        if sources[f"{name}_path"] != SOURCE_CONFIG_PATHS[name]:
            raise ValueError("Source paths must name the reviewed model and leakage policies")
        relative = Path(sources[f"{name}_path"])
        resolved = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not resolved.is_relative_to(root.resolve()):
            raise ValueError("Source configuration must remain inside the repository")
        expected = sources[f"{name}_sha256"]
        if not isinstance(expected, str) or not HASH_PATTERN.fullmatch(expected):
            raise ValueError("Source configuration requires a SHA-256 binding")
        if hashlib.sha256(resolved.read_bytes()).hexdigest() != expected:
            raise ValueError("Source configuration SHA-256 mismatch")
        paths[name] = resolved
    seeds = payload["synthetic"]
    if set(seeds) != {"data_seed", "control_initialization_seed", "treatment_initialization_seed"} or any(type(seed) is not int or seed < 0 for seed in seeds.values()):
        raise ValueError("Synthetic seeds must be explicit non-negative integers")
    return MatchedReferenceContract(
        payload["contract_id"], load_compact_cnn_spec(paths["model_config"], root),
        load_leakage_spec(paths["leakage_config"], root), MappingProxyType(dict(seeds)),
    )


def clean_feature_sha256(features: np.ndarray) -> str:
    """Canonical shape-aware float32 feature hash, separate from parent-file SHA."""
    return _array_sha256("clean_logmel_windows", features, "<f4")


def _lineage_sha256(rows: Sequence[Mapping[str, object]]) -> str:
    return hashlib.sha256(json.dumps([dict(row) for row in rows], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_clean_window_batch(
    contract: MatchedReferenceContract, features: np.ndarray,
    rows: Sequence[Mapping[str, object]], *,
    parents: Mapping[str, RecordingIdentity], parent_bytes: Mapping[str, bytes],
    parent_sample_counts: Mapping[str, int], expected_features_sha256: str,
) -> CleanWindowBatch:
    """Validate synthetic parent lineage before reading/copying feature values.

    Sample counts and the expected clean-feature hash are upstream evidence,
    not inferred by decoding the supplied bytes. No new feature is extracted.
    """
    snapshots = tuple(dict(row) for row in rows)
    if not snapshots or set(parents) != {row.get("parent_file_id") for row in snapshots}:
        raise ValueError("Batch must contain exactly its declared parent identities")
    if set(parent_bytes) != set(parents) or set(parent_sample_counts) != set(parents):
        raise ValueError("Every parent needs byte evidence and a sample count")
    groups: dict[str, list[int]] = {}
    lineage_roles: dict[str, set[str]] = {}
    for row in snapshots:
        parent = parents[row["parent_file_id"]]
        if parent.file_id != row["parent_file_id"] or not parent.file_id.startswith("synthetic:"):
            raise ValueError("Only explicitly identified synthetic fixture parents are supported")
        if parent.split_role not in {FIT_ROLE, *SCORE_ROLES} or parent.domain != "source":
            raise ValueError("Forbidden role or domain in matched-reference input")
        if parent.section not in SECTION_TO_CLASS or parent.condition_label not in {"normal", "anomaly"}:
            raise ValueError("Invalid parent section or condition")
        if parent.split_role == FIT_ROLE and parent.condition_label != "normal":
            raise ValueError("Reference fitting requires training normals")
        if not isinstance(parent.parent_recording_lineage, str) or not parent.parent_recording_lineage.strip():
            raise ValueError("Parent recording lineage must be explicit, including unknown")
        if parent.parent_recording_lineage not in contract.leakage.unknown_lineage_values:
            lineage_roles.setdefault(parent.parent_recording_lineage, set()).add(parent.split_role)
        if not isinstance(parent.file_sha256, str) or not HASH_PATTERN.fullmatch(parent.file_sha256):
            raise ValueError("Parent requires a byte-level SHA-256")
        if (row.get("artifact_kind") != "window" or row.get("input_condition") != "clean"
                or row.get("augmentation_applied") is not False):
            raise ValueError("Only clean, unaugmented window provenance is permitted")
        label = 0 if parent.condition_label == "normal" else 1
        for name, expected in {"section": parent.section, "domain": parent.domain, "condition_label": parent.condition_label, "label": label}.items():
            if row.get(name) != expected or (name == "label" and type(row[name]) is not int):
                raise ValueError(f"Window does not inherit {name}")
        count = parent_sample_counts[parent.file_id]
        index, start, end = (row.get(name) for name in ("window_index", "start_sample", "end_sample"))
        if (any(type(value) is not int for value in (count, index, start, end))
                or count <= 0 or not 0 <= index < 5 or start != index * 32000
                or end != start + 32000 or end > count):
            raise ValueError("Invalid or out-of-parent sample bounds")
        groups.setdefault(parent.file_id, []).append(index)
        row["parent_sample_count"] = count
    if any(sorted(indices) != list(range(5)) for indices in groups.values()):
        raise ValueError("Every parent needs exactly five unique windows")
    if any(len(roles) != 1 for roles in lineage_roles.values()):
        raise ValueError("Known parent recording lineage spans multiple roles")
    validate_derivative_records(
        contract.leakage, parents, snapshots,
        operation="development_cache_write", protocol_family=STRICT_DG,
    )
    if len({parent.file_sha256 for parent in parents.values()}) != len(parents):
        raise ValueError("Duplicate parent byte identities are forbidden")
    for file_id, parent in parents.items():
        if not isinstance(parent_bytes[file_id], bytes) or hashlib.sha256(parent_bytes[file_id]).hexdigest() != parent.file_sha256:
            raise ValueError("Parent byte-level SHA-256 mismatch")
    if not isinstance(expected_features_sha256, str) or not HASH_PATTERN.fullmatch(expected_features_sha256):
        raise ValueError("Clean features require an upstream SHA-256 binding")
    matrix = np.asarray(features)
    expected_shape = (len(snapshots), contract.model.time_frames, contract.model.mel_bins)
    if matrix.shape != expected_shape or matrix.dtype != np.dtype("float32") or not np.all(np.isfinite(matrix)):
        raise ValueError("Clean features have invalid shape, dtype or non-finite values")
    matrix = matrix.copy()
    if clean_feature_sha256(matrix) != expected_features_sha256:
        raise ValueError("Clean-feature SHA-256 mismatch")
    matrix.setflags(write=False)
    frozen_rows = tuple(MappingProxyType(row) for row in snapshots)
    return CleanWindowBatch(
        matrix, frozen_rows, expected_features_sha256, _lineage_sha256(frozen_rows),
        frozenset(parents), frozenset(parent.file_sha256 for parent in parents.values()),
        frozenset(parent.parent_recording_lineage for parent in parents.values()) - contract.leakage.unknown_lineage_values,
    )


def _check_batch(batch: CleanWindowBatch) -> None:
    if not np.all(np.isfinite(batch.features)) or clean_feature_sha256(batch.features) != batch.features_sha256:
        raise ValueError("Clean feature snapshot changed or became non-finite")
    if _lineage_sha256(batch.rows) != batch.lineage_sha256:
        raise ValueError("Window lineage snapshot changed")


def authorize_batch_operation(contract: MatchedReferenceContract, batch: CleanWindowBatch,
                              operation: str) -> Mapping[str, object]:
    """Recheck the shared policy at each fitting boundary using frozen lineage."""
    parents = {}
    for row in batch.rows:
        parent_id = row["parent_file_id"]
        parents[parent_id] = RecordingIdentity(
            parent_id, "synthetic.fixture", row["parent_file_sha256"],
            row["section"], row["domain"], "synthetic", "synthetic",
            row["condition_label"], row["parent_recording_lineage"], "none",
            row["inherited_split_role"], row["inherited_access_class"],
        )
    return authorize_operation(contract.leakage, parents, operation=operation,
                               protocol_family=STRICT_DG, input_file_ids=sorted(parents))


def _model_hash(model: nn.Module, standardizer: SpectralStandardizer) -> str:
    if any(value.device.type != "cpu" or not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Encoder state must be finite and CPU-only")
    return _fingerprint_model(model, standardizer, np.empty(0))[0]


def _state_storage(model: nn.Module) -> set[int]:
    return {
        value.untyped_storage().data_ptr()
        for value in model.state_dict().values() if value.numel()
    }


def _check_pair_state(pair: MatchedReferencePair) -> None:
    authorize_batch_operation(pair.contract, pair.training, "reference_fitting")
    _check_batch(pair.training)
    if tuple(arm.arm_id for arm in pair.arms) != ("control", "treatment"):
        raise ValueError("Frozen pair requires distinct control and treatment arms")
    for arm in pair.arms:
        if (_model_hash(arm.model, pair.standardizer) != arm.model_sha256
                or _reference_fingerprint(arm.references) != arm.references_sha256):
            raise ValueError("Frozen encoder, normalizer or reference state changed")
        if tuple((ref.section, ref.class_index, ref.training_embedding_count) for ref in arm.references) != tuple(
            (section, class_index, sum(row["section"] == section for row in pair.training.rows))
            for section, class_index in SECTION_TO_CLASS.items()
        ):
            raise ValueError("Reference section identity or fitting-unit counts changed")


def _embed(model: nn.Module, batch: CleanWindowBatch, standardizer: SpectralStandardizer, spec: CompactCnnSpec) -> np.ndarray:
    model.eval()
    standardized = standardizer.transform(batch.features, spec.time_frames, spec.mel_bins)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(batch.rows), spec.batch_size):
            _, embedding = model(torch.from_numpy(standardized[start:start + spec.batch_size]))
            outputs.append(embedding.detach().cpu().numpy().astype(np.float64))
    embeddings = np.concatenate(outputs)
    if embeddings.shape != (len(batch.rows), spec.embedding_dimension) or not np.all(np.isfinite(embeddings)):
        raise ValueError("Encoder embeddings have invalid shape or non-finite values")
    return embeddings


def fit_matched_clean_references(
    contract: MatchedReferenceContract, training: CleanWindowBatch,
    control: nn.Module, treatment: nn.Module,
) -> MatchedReferencePair:
    """Embed one clean cohort through two own encoders and fit separate references."""
    if {row["inherited_split_role"] for row in training.rows} != {FIT_ROLE} or any(row["label"] != 0 for row in training.rows):
        raise ValueError("References require model_train_source_normal only")
    authorize_batch_operation(contract, training, "reference_fitting")
    authorize_batch_operation(contract, training, "normalization_fitting")
    _check_batch(training)
    if {row["section"] for row in training.rows} != set(SECTION_TO_CLASS):
        raise ValueError("References require all three known sections")
    if control is treatment or _state_storage(control).intersection(_state_storage(treatment)):
        raise ValueError("Each arm requires its own encoder state")
    _exact_runtime()
    standardizer = fit_spectral_standardizer(training.features, contract.model.time_frames, contract.model.mel_bins)
    standardizer.mean.setflags(write=False)
    standardizer.scale.setflags(write=False)
    labels = np.asarray([SECTION_TO_CLASS[row["section"]] for row in training.rows])
    hashes = tuple(_model_hash(model, standardizer) for model in (control, treatment))
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(contract.model.cpu_threads)
        torch.use_deterministic_algorithms(True)
        arms = []
        for name, model, before in zip(("control", "treatment"), (control, treatment), hashes, strict=True):
            embeddings = _embed(model, training, standardizer, contract.model)
            if _model_hash(model, standardizer) != before:
                raise ValueError("Reference inference changed encoder state")
            references = fit_section_references(embeddings, labels, contract.model.embedding_dimension)
            for reference in references:
                reference.center.setflags(write=False)
                reference.precision.setflags(write=False)
            arms.append(ReferenceArm(name, model, before, references, _reference_fingerprint(references)))
        pair = MatchedReferencePair(contract, training, standardizer, tuple(arms))
        _check_pair_state(pair)
        return pair
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)


def score_matched_clean_windows(pair: MatchedReferencePair, batch: CleanWindowBatch) -> PairedRecordingScores:
    """Score the same clean development windows, then average five window distances."""
    _check_pair_state(pair)
    if not {row["inherited_split_role"] for row in batch.rows}.issubset(SCORE_ROLES):
        raise ValueError("Scoring requires calibration or selection development roles")
    authorize_batch_operation(pair.contract, batch, "development_cache_write")
    _check_batch(batch)
    if (pair.training.parent_ids & batch.parent_ids or pair.training.parent_hashes & batch.parent_hashes
            or pair.training.known_parent_lineages & batch.known_parent_lineages):
        raise ValueError("Training and scoring parent identities overlap")
    labels = np.asarray([SECTION_TO_CLASS[row["section"]] for row in batch.rows])
    csv_groups, record_groups = [], []
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(pair.contract.model.cpu_threads)
        torch.use_deterministic_algorithms(True)
        for arm in pair.arms:
            embeddings = _embed(arm.model, batch, pair.standardizer, pair.contract.model)
            scores = score_known_sections(embeddings, labels, arm.references, pair.contract.model.embedding_dimension)
            if _model_hash(arm.model, pair.standardizer) != arm.model_sha256:
                raise ValueError("Scoring inference changed encoder state")
            rows, records = aggregate_windows_to_recordings(
                batch.rows, np.arange(len(batch.rows)), scores,
                method="mean", method_id=f"{pair.contract.contract_id}:{arm.arm_id}",
                expected_windows_per_recording=5,
            )
            enriched = tuple(MappingProxyType({**row, "score": record.score, "arm_id": arm.arm_id, "evaluation_condition": "clean", "score_standardization": "none", "reference_fit_role": FIT_ROLE, "reference_input_condition": "clean", "reference_training_lineage_sha256": pair.training.lineage_sha256, "model_sha256": arm.model_sha256, "reference_sha256": arm.references_sha256}) for row, record in zip(rows, records, strict=True))
            csv_groups.append(enriched)
            record_groups.append(records)
        _check_batch(batch)
        _check_pair_state(pair)
        return PairedRecordingScores(pair, batch, tuple(csv_groups), tuple(record_groups))
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)


def fit_matched_normal_thresholds(scores: PairedRecordingScores) -> tuple[Mapping[str, object], ...]:
    """Fit each arm's own scalar threshold from the same clean calibration normals."""
    _check_pair_state(scores.pair)
    if {row["inherited_split_role"] for row in scores.batch.rows} != {"threshold_calibration_source"} or any(row["label"] != 0 for row in scores.batch.rows):
        raise ValueError("Threshold fitting requires clean calibration normals only")
    authorize_batch_operation(scores.pair.contract, scores.batch, "normal_only_threshold_fitting")
    _check_batch(scores.batch)
    if len(scores.records_by_arm) != 2:
        raise ValueError("Threshold fitting requires both arms")
    memberships = [tuple((row.record_id, row.domain, row.section, row.condition_label, row.label, row.data_role, row.fixture_partition) for row in records) for records in scores.records_by_arm]
    expected = tuple(sorted({(row["parent_file_id"], row["domain"], row["section"], row["condition_label"], row["label"], row["inherited_split_role"], "threshold_calibration") for row in scores.batch.rows}))
    if any(membership != expected for membership in memberships):
        raise ValueError("Calibration parent pairing or metadata mismatch")
    return tuple(MappingProxyType({**fit_conservative_normal_threshold(records, maximum_normal_false_positive_rate=0.1), "arm_id": arm.arm_id, "input_condition": "clean", "reference_sha256": arm.references_sha256}) for arm, records in zip(scores.pair.arms, scores.records_by_arm, strict=True))
