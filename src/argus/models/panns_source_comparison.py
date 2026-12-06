"""Compare three fixed PANNs representations from caller-authorized PCM buffers."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from statistics import mean

import numpy as np
from scipy.signal import resample_poly
import torch

from argus.audio.matched_reference_waveform_buffers import RECORDING_WINDOWS, verify_machine_waveform_buffer
from argus.data.leakage import (
    HASH_PATTERN, STRICT_DG, authorize_operation, membership_sha256,
    validate_derivative_records, validate_known_lineage_exclusivity,
)
from argus.evaluation.metrics import (
    ScoreRecord, fit_conservative_normal_threshold, partial_roc_auc_binary,
    roc_auc_binary, threshold_metrics_binary,
)
from argus.models.compact_cnn import SECTIONS
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_fit_runner import _pcm
from argus.models.panns_projection import fit_panns_projection
from argus.models.pretrained_embeddings import fit_pretrained_section_references, score_pretrained_embeddings


TRAIN = "model_train_source_normal"
CALIBRATION = "threshold_calibration_source"
SELECTION = "model_selection_source"
OPERATIONS = {TRAIN: "reference_fitting", CALIBRATION: "normal_only_threshold_fitting", SELECTION: "model_comparison"}


@dataclass(frozen=True)
class SourcePanel:
    training_count: int
    calibration_per_section: int
    selection_per_section_label: int
    calibration_membership: str
    selection: dict[str, tuple[str, int, str]]


def _validate_panel(policy, packages, panel):
    parents = sorted(packages.machine_parents, key=lambda parent: parent.identity.file_id)
    index = {parent.identity.file_id: parent.identity for parent in parents}
    if (len(index) != len(parents) or len({row.file_sha256 for row in index.values()}) != len(index)
            or any(not HASH_PATTERN.fullmatch(row.file_sha256) for row in index.values())
            or len({parent.repository_relative_path.casefold() for parent in parents}) != len(parents)):
        raise ValueError("Duplicate or invalid parent identity, path or SHA-256")
    validate_known_lineage_exclusivity(index.values(), policy.unknown_lineage_values)
    cohorts = {role: [] for role in OPERATIONS}
    for parent in parents:
        role = parent.identity.split_role
        if role not in cohorts or parent.identity.section not in SECTIONS:
            raise ValueError("Parent role or section falls outside the source-only comparison")
        cohorts[role].append(parent)
    authorizations = {
        role: authorize_operation(policy, index, operation=operation, protocol_family=STRICT_DG,
                                  input_file_ids=[parent.identity.file_id for parent in cohorts[role]])
        for role, operation in OPERATIONS.items()
    }
    training, calibration, selection = ([parent.identity for parent in cohorts[role]] for role in OPERATIONS)
    selected = {row.file_id: (row.section, int(row.condition_label == "anomaly"), row.file_sha256)
                for row in selection}
    if (len(training) != panel.training_count or set(row.section for row in training) != set(SECTIONS)
            or Counter(row.section for row in calibration) != dict.fromkeys(SECTIONS, panel.calibration_per_section)
            or membership_sha256(row.file_id for row in calibration) != panel.calibration_membership
            or selected != panel.selection
            or Counter((section, label) for section, label, _ in selected.values())
            != {(section, label): panel.selection_per_section_label for section in SECTIONS for label in (0, 1)}):
        raise ValueError("Parent panel differs from the pinned training, calibration or selection scope")
    windows = tuple(row for parent in parents for row in _parent_rows(parent.identity))
    lineage = validate_derivative_records(policy, index, windows, operation="development_cache_write", protocol_family=STRICT_DG)
    return index, cohorts, authorizations, lineage, windows


@torch.inference_mode()
def _extract(packages, parents, operation, read_machine, encoders, width):
    features = {arm: [] for arm in encoders}
    for parent in parents:
        raw = read_machine(parent)
        checked = verify_machine_waveform_buffer(packages, file_id=parent.identity.file_id, operation=operation, wav_bytes=raw)
        pcm = _pcm(raw).astype(np.float32) / 32768
        windows = torch.from_numpy(np.stack([
            resample_poly(pcm[bounds.start_sample:bounds.end_sample], up=2, down=1)
            for bounds in checked.windows
        ]))
        for arm, encoder in encoders.items():
            result = encoder(windows)["embedding"].numpy().astype(np.float64)
            if result.shape != (RECORDING_WINDOWS, width) or not np.isfinite(result).all():
                raise ValueError("Unexpected PANNs embedding shape or values")
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            if np.any(norms == 0.0):
                raise ValueError("Cannot normalize a zero PANNs embedding")
            features[arm].append(result / norms)
    return {arm: np.concatenate(rows) for arm, rows in features.items()}


def _score(matrix, parents, references):
    sections = np.repeat([parent.identity.section for parent in parents], RECORDING_WINDOWS)
    return score_pretrained_embeddings(matrix, sections, references, matrix.shape[1]).reshape(-1, RECORDING_WINDOWS).mean(axis=1)


def _metrics(rows, threshold, cap):
    sections = {}
    for section in SECTIONS:
        labels, scores = zip(*[(row["label"], row["score"]) for row in rows if row["section"] == section], strict=True)
        operating = threshold_metrics_binary(labels, scores, threshold)
        sections[section] = {
            "roc_auc": roc_auc_binary(labels, scores),
            "standardized_pauc_at_0_1": partial_roc_auc_binary(labels, scores, cap)["standardized_area"],
            **{key: operating[key] for key in ("false_positive_rate", "recall")},
        }
    return {"sections": sections, "section_macro": {key: mean(row[key] for row in sections.values()) for key in sections[SECTIONS[0]]}}


def run_source_comparison(policy, packages, panel, *, read_machine, encoders, width, projection_dimension, fpr_cap):
    """Validate every parent first, then fit and calibrate all arms before scoring selection."""
    if set(encoders) != {"random", "pretrained"} or any(
        encoder.training or any(parameter.requires_grad for parameter in encoder.parameters()) for encoder in encoders.values()
    ):
        raise ValueError("Comparison requires two frozen evaluation-mode encoders")
    index, cohorts, authorizations, lineage, windows = _validate_panel(policy, packages, panel)

    def extract(role):
        return _extract(packages, cohorts[role], OPERATIONS[role], read_machine, encoders, width)

    training = extract(TRAIN)
    parents = cohorts[TRAIN]
    parent_ids = [parent.identity.file_id for parent in parents for _ in range(RECORDING_WINDOWS)]
    sections = [index[file_id].section for file_id in parent_ids]
    projection, fit_authorization = fit_panns_projection(
        training["pretrained"], parent_ids, index, policy, dimension=projection_dimension,
    )

    def with_projection(features):
        return {**features, "pretrained_pca": projection.transform(features["pretrained"])}

    references = {
        arm: fit_pretrained_section_references(matrix, sections, [TRAIN] * len(sections), matrix.shape[1], train_labels=[0] * len(sections))
        for arm, matrix in with_projection(training).items()
    }
    calibration, thresholds = cohorts[CALIBRATION], {}
    for arm, matrix in with_projection(extract(CALIBRATION)).items():
        scores = _score(matrix, calibration, references[arm])
        thresholds[arm] = fit_conservative_normal_threshold([
            ScoreRecord(parent.identity.file_id, "threshold_calibration", "source", parent.identity.section,
                        "normal", 0, float(score), CALIBRATION)
            for parent, score in zip(calibration, scores, strict=True)
        ], fpr_cap)

    arms = {}
    for arm, matrix in with_projection(extract(SELECTION)).items():
        rows = [{"record_id": parent.identity.file_id, "section": parent.identity.section,
                 "label": int(parent.identity.condition_label == "anomaly"), "parent_sha256": parent.identity.file_sha256,
                 "window_count": RECORDING_WINDOWS, "score": float(score)}
                for parent, score in zip(cohorts[SELECTION], _score(matrix, cohorts[SELECTION], references[arm]), strict=True)]
        threshold = thresholds[arm]
        arms[arm] = {"threshold": threshold, "recording_scores": rows, **_metrics(rows, threshold["threshold"], fpr_cap)}
    return {"arms": arms, "projection_fit": fit_authorization, "parent_access": authorizations,
            "lineage": lineage, "window_lineage": windows,
            "projection_sha256": hashlib.sha256(projection.mean.astype("<f8").tobytes()
                                                + projection.weights.astype("<f8").tobytes()).hexdigest()}
