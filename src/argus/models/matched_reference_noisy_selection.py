"""Generated-only paired noisy selection with fixed clean references/thresholds."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import tomllib

import numpy as np
import torch

from argus.data.leakage import HASH_PATTERN, STRICT_DG, validate_derivative_records
from argus.evaluation.matched_reference_grid import CONDITIONS, SEEDS, summarize_generated_selection_grid
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings
from argus.features.logmel_cache import extract_logmel_matrix, make_logmel_kernel
from argus.models.compact_cnn import SECTION_TO_CLASS, score_known_sections
from argus.models.matched_reference_b5 import _check_batch, _check_pair_state, clean_feature_sha256
from argus.models.matched_reference_comparison import _cohort_identity, validate_comparison_cohorts
from argus.models import matched_reference_augmentation as bridge
from argus.models.matched_reference_preflight import inspect_b5_software_preflight
from argus.governance.b5_contract import CONTRACT_PATH, load_and_assess_review_contract

CHECK_ID = "b5-generated-noisy-selection-v1"
SCOPE = {"mode": "generated_noisy_selection_only", "real_data_execution_enabled": False,
         "train_generated_encoders": True, "evaluate_generated_selection": True,
         "scientific_acceptance_evaluated": False}
SOURCE_PATHS = {
    "bridge_config": "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml",
    "decision": "docs/audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json",
    "component": "src/argus/models/matched_reference_noisy_selection.py",
    "grid_component": "src/argus/evaluation/matched_reference_grid.py",
    "cli": "scripts/run_matched_reference_noisy_selection_smoke.py",
}
SNR_BY_CONDITION = dict(zip(CONDITIONS[1:], (12.0, 6.0, 0.0, -6.0)))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class NoisySelectionSpec:
    bridge: bridge.AugmentationBridgeSpec
    mixture_seed: int
    source_hashes: Mapping[str, str]
    configuration_sha256: str


@dataclass(frozen=True)
class SelectionView:
    condition: str
    selection: object
    features: np.ndarray
    features_sha256: str
    parent_mixtures: tuple[Mapping[str, object], ...]
    lineage_sha256: str


@dataclass(frozen=True)
class FrozenSelectionState:
    comparison: object
    threshold_hashes: tuple[str, ...]


def load_noisy_selection_spec(path: Path, root: Path) -> NoisySelectionSpec:
    resolved = path.resolve()
    if resolved.suffix != ".toml" or any(resolved.is_relative_to((root / name).resolve())
                                          for name in ("data", "results", "outputs")):
        raise ValueError("Noisy selection configuration must be source TOML outside data/results/outputs")
    raw = path.read_bytes()
    payload = tomllib.loads(raw.decode())
    recipe = {"paired_seeds": list(SEEDS), "evaluation_conditions": list(CONDITIONS),
              "aggregation": "mean", "score_standardization": "none", "refit_at_evaluation": False}
    if (set(payload) != {"schema_version", "check_id", "scope", "recipe", "fixture", "sources"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or payload["check_id"] != CHECK_ID or payload["scope"] != SCOPE
            or any(type(payload["scope"][key]) is not bool for key in SCOPE if key != "mode")
            or payload["recipe"] != recipe or payload["recipe"]["refit_at_evaluation"] is not False
            or any(type(seed) is not int for seed in payload["recipe"]["paired_seeds"])
            or payload["fixture"] != {"mixture_seed": 20261114}
            or type(payload["fixture"]["mixture_seed"]) is not int):
        raise ValueError("Generated noisy selection scope or recipe drifted")
    sources = payload["sources"]
    if set(sources) != {f"{key}_{suffix}" for key in SOURCE_PATHS for suffix in ("path", "sha256")}:
        raise ValueError("Unexpected noisy-selection source bindings")
    hashes = {}
    for key, relative in SOURCE_PATHS.items():
        source = (root / relative).resolve()
        if (sources[f"{key}_path"] != relative or not source.is_relative_to(root.resolve())
                or hashlib.sha256(source.read_bytes()).hexdigest() != sources[f"{key}_sha256"]):
            raise ValueError("Noisy selection source path or SHA-256 mismatch")
        hashes[relative] = sources[f"{key}_sha256"]
    adopted = json.loads((root / SOURCE_PATHS["decision"]).read_text(encoding="utf-8"))["adopted"]
    if (adopted["recipe"]["evaluation_conditions"] != list(CONDITIONS)
            or adopted["recipe"]["paired_seeds"] != list(SEEDS)
            or adopted["recipe"]["retained_scoring_rule"] != "mean:none"
            or adopted["uncertainty_target"]["exact_method_adopted"] is not False):
        raise ValueError("Bound adopted recipe or unresolved uncertainty state changed")
    return NoisySelectionSpec(bridge.load_augmentation_bridge_spec(root / SOURCE_PATHS["bridge_config"], root),
                              payload["fixture"]["mixture_seed"], MappingProxyType(hashes), hashlib.sha256(raw).hexdigest())


def _view_lineage(condition, selection, mixtures):
    return _digest({"condition": condition, "selection_lineage_sha256": selection.lineage_sha256,
                    "selection_features_sha256": selection.features_sha256,
                    "parent_mixtures": [dict(row) for row in mixtures]})


def audit_generated_noise_lineage(fixtures) -> dict[str, object]:
    """Record generated parent isolation and byte integrity before training/framing."""
    training, evaluation = fixtures.training_noise, fixtures.reserved_noise
    for parent, role in ((training, "augmentation_noise_train_only"), (evaluation, "augmentation_noise_eval_only")):
        identity = parent.identity
        if (identity.assigned_role != role or not identity.noise_id.startswith("synthetic:noise:")
                or not identity.archive_group_id.startswith("synthetic:archive:")
                or identity.sample_rate_hz != 16000 or identity.total_samples != 320000):
            raise ValueError("Noise lineage audit requires the generated role/format contract")
    for field in ("noise_id", "file_sha256", "archive_group_id"):
        if getattr(training.identity, field) == getattr(evaluation.identity, field):
            raise ValueError("Generated noise parent ID/hash/archive overlap before windowing")
    for parent in (training, evaluation):
        if hashlib.sha256(parent.wav_bytes).hexdigest() != parent.identity.file_sha256:
            raise ValueError("Generated noise parent bytes differ from the audit identity")
    return {"evidence_kind": "generated_noise_parent_lineage_only", "stage": "before_windowing_and_model_training",
            "training_parent": {"id": training.identity.noise_id, "sha256": training.identity.file_sha256,
                                "archive_id": training.identity.archive_group_id, "role": training.identity.assigned_role},
            "evaluation_parent": {"id": evaluation.identity.noise_id, "sha256": evaluation.identity.file_sha256,
                                  "archive_id": evaluation.identity.archive_group_id, "role": evaluation.identity.assigned_role},
            "parent_id_overlap_count": 0, "parent_hash_overlap_count": 0, "archive_overlap_count": 0,
            "real_noise_admission_audited": False}


def prepare_generated_selection_views(spec, cohorts, fixtures, waveforms) -> tuple[SelectionView, ...]:
    """Mix verified full generated parents; reuse each realized view across arms/seeds."""
    # This validates both noise roles and their disjoint parent/archive/hash sets
    # before decoding. It never reads a real evaluation-noise manifest.
    audit_generated_noise_lineage(fixtures)
    checked, checked_waveforms, _ = bridge.prepare_waveform_cohorts(spec.bridge, fixtures)
    if validate_comparison_cohorts(spec.bridge.comparison.contract, checked) != validate_comparison_cohorts(spec.bridge.comparison.contract, cohorts):
        raise ValueError("Supplied cohorts differ from verified generated fixtures")
    if set(waveforms) != set(checked_waveforms) or any(not np.array_equal(waveforms[key], checked_waveforms[key]) for key in waveforms):
        raise ValueError("Supplied waveform snapshots differ from verified parent bytes")
    selection = cohorts.selection
    parents = fixtures.cohorts["selection"]
    index = {parent.identity.file_id: parent.identity for parent in parents}
    validate_derivative_records(spec.bridge.comparison.contract.leakage, index, selection.rows,
                                operation="development_cache_write", protocol_family=STRICT_DG)
    noise_parent = fixtures.reserved_noise.identity
    noise = bridge._decode(fixtures.reserved_noise.wav_bytes, noise_parent.file_sha256, noise_parent.total_samples)
    kernel = make_logmel_kernel(spec.bridge.features)
    views = []
    for condition in CONDITIONS:
        features = selection.features.copy()
        mixtures = []
        for parent in parents:
            item = parent.identity
            waveform = waveforms[item.file_id]
            row = {"parent_file_id": item.file_id, "parent_file_sha256": item.file_sha256,
                   "parent_recording_lineage": item.parent_recording_lineage,
                   "inherited_split_role": item.split_role, "evaluation_condition": condition,
                   "noise_parent_id": None, "noise_parent_sha256": None, "noise_archive_id": None,
                   "noise_inherited_role": None, "noise_parent_sample_count": None,
                   "noise_start_sample": None, "noise_end_sample": None,
                   "requested_snr_db": None, "achieved_snr_db": None,
                   "absolute_snr_error_db": None, "shared_gain": None, "peak_after_mix": None}
            if condition != "clean":
                digest = hashlib.sha256(f"{spec.mixture_seed}:{item.file_id}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                start = int(rng.integers(0, len(noise) - len(waveform) + 1))
                mixed = bridge.mix_at_snr(waveform, noise[start:start + len(waveform)], SNR_BY_CONDITION[condition])
                waveform = mixed.mixture
                row.update(noise_parent_id=noise_parent.noise_id, noise_parent_sha256=noise_parent.file_sha256,
                           noise_archive_id=noise_parent.archive_group_id, noise_inherited_role=noise_parent.assigned_role,
                           noise_parent_sample_count=noise_parent.total_samples, noise_start_sample=start,
                           noise_end_sample=start + len(waveform), requested_snr_db=mixed.requested_snr_db,
                           achieved_snr_db=mixed.achieved_snr_db, absolute_snr_error_db=mixed.absolute_snr_error_db,
                           shared_gain=mixed.shared_post_mix_gain, peak_after_mix=mixed.peak_after_shared_gain)
                for position, window in enumerate(selection.rows):
                    if window["parent_file_id"] == item.file_id:
                        features[position] = extract_logmel_matrix(waveform[window["start_sample"]:window["end_sample"]],
                                                                  spec.bridge.features, kernel).astype(np.float32)
            row["view_waveform_sha256"] = bridge._array_sha256("selection_view", waveform, "<f4")
            mixtures.append(MappingProxyType(row))
        features.setflags(write=False)
        view = SelectionView(condition, selection, features, clean_feature_sha256(features), tuple(mixtures),
                             _view_lineage(condition, selection, mixtures))
        check_selection_view(spec.bridge.comparison.contract, view)
        views.append(view)
    return tuple(views)


def check_selection_view(contract, view):
    _cohort_identity(contract, "selection", view.selection)  # Role checks precede values.
    if view.condition not in CONDITIONS or view.features.shape != view.selection.features.shape:
        raise ValueError("Invalid selection view condition or shape")
    if view.features.dtype != np.float32 or not np.isfinite(view.features).all() or clean_feature_sha256(view.features) != view.features_sha256:
        raise ValueError("Selection view feature snapshot changed or became non-finite")
    if _view_lineage(view.condition, view.selection, view.parent_mixtures) != view.lineage_sha256:
        raise ValueError("Selection view mixture lineage changed")
    mixtures = {row["parent_file_id"]: row for row in view.parent_mixtures}
    if len(mixtures) != len(view.parent_mixtures) or set(mixtures) != view.selection.parent_ids:
        raise ValueError("Selection mixture parent coverage is incomplete or duplicated")
    for window in view.selection.rows:
        row = mixtures[window["parent_file_id"]]
        if (row["parent_file_sha256"] != window["parent_file_sha256"]
                or row["parent_recording_lineage"] != window["parent_recording_lineage"]
                or row["inherited_split_role"] != "model_selection_source" or row["evaluation_condition"] != view.condition):
            raise ValueError("Selection mixture parent identity or role mismatch")
        if not isinstance(row["view_waveform_sha256"], str) or not HASH_PATTERN.fullmatch(row["view_waveform_sha256"]):
            raise ValueError("Selection view needs a waveform SHA-256")
        if view.condition == "clean":
            if any(row[key] is not None for key in row if key.startswith("noise_") or key in
                   ("requested_snr_db", "achieved_snr_db", "absolute_snr_error_db", "shared_gain", "peak_after_mix")):
                raise ValueError("Clean view must not carry noise provenance")
            if view.features_sha256 != view.selection.features_sha256:
                raise ValueError("Clean selection view differs from clean cohort")
        elif (row["noise_inherited_role"] != "augmentation_noise_eval_only"
              or not isinstance(row["noise_parent_id"], str) or not row["noise_parent_id"].startswith("synthetic:noise:")
              or not isinstance(row["noise_archive_id"], str) or not row["noise_archive_id"].startswith("synthetic:archive:")
              or not isinstance(row["noise_parent_sha256"], str) or not HASH_PATTERN.fullmatch(row["noise_parent_sha256"])
              or any(type(row[key]) is not int for key in ("noise_start_sample", "noise_end_sample", "noise_parent_sample_count"))
              or row["noise_start_sample"] < 0 or row["noise_end_sample"] - row["noise_start_sample"] != 160000
              or row["noise_end_sample"] > row["noise_parent_sample_count"]
              or row["requested_snr_db"] != SNR_BY_CONDITION[view.condition]
              or any(not math.isfinite(row[key]) for key in ("achieved_snr_db", "absolute_snr_error_db", "shared_gain", "peak_after_mix"))
              or abs(row["achieved_snr_db"] - row["requested_snr_db"]) > 1e-5
              or not 0 <= row["absolute_snr_error_db"] <= 1e-5 or not 0 < row["shared_gain"] <= 1
              or not 0 <= row["peak_after_mix"] <= 0.99):
            raise ValueError("Invalid evaluation-noise lineage, bounds or SNR")


def freeze_selection_state(comparison) -> FrozenSelectionState:
    _check_pair_state(comparison.pair)
    _check_batch(comparison.calibration_scores.batch)
    if len(comparison.thresholds) != 2:
        raise ValueError("Selection requires two frozen thresholds")
    for arm, threshold in zip(comparison.pair.arms, comparison.thresholds):
        if (threshold["arm_id"] != arm.arm_id or threshold["reference_sha256"] != arm.references_sha256
                or threshold["input_condition"] != "clean" or not math.isfinite(threshold["threshold"])):
            raise ValueError("Invalid frozen clean calibration threshold")
    return FrozenSelectionState(comparison, tuple(_digest(dict(row)) for row in comparison.thresholds))


def score_selection_view(state: FrozenSelectionState, view: SelectionView, seed: int) -> tuple[dict, ...]:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Selection requires a fixed paired seed")
    comparison, pair = state.comparison, state.comparison.pair
    def checkpoint():
        _check_pair_state(pair)
        check_selection_view(pair.contract, view)
        if view.selection.lineage_sha256 != comparison.selection_scores.batch.lineage_sha256:
            raise ValueError("Selection view belongs to a different frozen cohort")
        if tuple(_digest(dict(row)) for row in comparison.thresholds) != state.threshold_hashes:
            raise ValueError("Frozen selection threshold changed")
    checkpoint()
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    rows = []
    try:
        torch.set_num_threads(pair.contract.model.cpu_threads)
        torch.use_deterministic_algorithms(True)
        labels = np.asarray([SECTION_TO_CLASS[row["section"]] for row in view.selection.rows])
        values = pair.standardizer.transform(view.features, pair.contract.model.time_frames, pair.contract.model.mel_bins)
        mixtures = {row["parent_file_id"]: dict(row) for row in view.parent_mixtures}
        for arm, threshold, threshold_hash in zip(pair.arms, comparison.thresholds, state.threshold_hashes):
            arm.model.eval()
            embeddings = []
            with torch.no_grad():
                for start in range(0, len(values), pair.contract.model.batch_size):
                    _, embedding = arm.model(torch.from_numpy(values[start:start + pair.contract.model.batch_size]))
                    embeddings.append(embedding.detach().numpy().astype(np.float64))
            embeddings = np.concatenate(embeddings)
            if embeddings.shape != (len(view.selection.rows), pair.contract.model.embedding_dimension) or not np.isfinite(embeddings).all():
                raise ValueError("Selection embeddings are invalid")
            scores = score_known_sections(embeddings, labels, arm.references, pair.contract.model.embedding_dimension)
            aggregated, records = aggregate_windows_to_recordings(view.selection.rows, np.arange(len(scores)), scores,
                method="mean", method_id=CHECK_ID, expected_windows_per_recording=5)
            for row, record in zip(aggregated, records):
                rows.append({**row, **mixtures[record.record_id], "score": record.score,
                             "arm_id": arm.arm_id, "model_seed": seed, "aggregation": "mean",
                             "input_condition": "clean" if view.condition == "clean" else "noise_mixed",
                             "score_standardization": "none", "reference_input_condition": "clean",
                             "reference_fit_role": "model_train_source_normal", "model_sha256": arm.model_sha256,
                             "reference_sha256": arm.references_sha256, "threshold_sha256": threshold_hash,
                             "threshold": threshold["threshold"], "calibration_membership_sha256": threshold["input_record_ids_sha256"],
                             "view_features_sha256": view.features_sha256, "view_lineage_sha256": view.lineage_sha256})
            checkpoint()
        return tuple(rows)
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)


def run_generated_noisy_selection(spec: NoisySelectionSpec) -> dict[str, object]:
    root = spec.bridge.comparison.contract.leakage.repository_root
    preflight = inspect_b5_software_preflight(root)
    contract_review = load_and_assess_review_contract(root / CONTRACT_PATH, root)
    fixtures = bridge.generate_waveform_fixtures()
    noise_lineage_audit = audit_generated_noise_lineage(fixtures)
    cohorts, waveforms, noise = bridge.prepare_waveform_cohorts(spec.bridge, fixtures)
    views = prepare_generated_selection_views(spec, cohorts, fixtures, waveforms)
    scores, checks = [], []
    for seed in SEEDS:
        receipt, comparison = bridge.train_generated_pair(spec.bridge, cohorts, fixtures, waveforms, noise, seed,
                                                         return_comparison=True)
        state = freeze_selection_state(comparison)
        for view in views:
            scores.extend(score_selection_view(state, view, seed))
        checks.append(receipt)
    summary = summarize_generated_selection_grid(scores)
    return {"schema_version": 1, "check_id": CHECK_ID, "status": "GENERATED_NOISY_SELECTION_COMPLETED",
            "evidence_kind": "generated_waveform_software_mechanics_only", "scope": SCOPE,
            "source_hashes": dict(spec.source_hashes), "configuration_sha256": spec.configuration_sha256,
            "software_preflight": preflight, "paired_training_checks": checks,
            "noise_lineage_audit": noise_lineage_audit,
            "selection_recording_scores": scores, "summary": summary,
            "real_data_query_count": 0, "gate0_passed": False,
            "noise_dependence": {"generated_evaluation_parent_count": 1, "reused_across_recordings_conditions_seeds": True,
                                 "independent_environment_claimed": False},
            "uncertainty_contract": contract_review}
