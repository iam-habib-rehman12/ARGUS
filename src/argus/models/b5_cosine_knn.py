"""Compare parent-distinct cosine kNN with the frozen B5 scorer."""

from collections import defaultdict
from dataclasses import dataclass
import math
from statistics import mean

import numpy as np
import torch

from argus.audio.matched_reference_waveform_buffers import RECORDING_WINDOWS, WINDOW_SAMPLES
from argus.data.leakage import STRICT_DG, authorize_operation, validate_derivative_records
from argus.evaluation.metrics import fit_conservative_normal_threshold, threshold_metrics_binary
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings
from argus.features.logmel_cache import make_logmel_kernel
from argus.models.compact_cnn import SECTION_TO_CLASS, score_known_sections
from argus.models.matched_reference_b5 import _embed
from argus.models.matched_reference_fit_runner import PAIRED_SEEDS, _prepare_machine_batch
from argus.models.matched_reference_frozen_selection import _state_hashes
from argus.models.panns_source_comparison import CALIBRATION, OPERATIONS, SELECTION, TRAIN, _metrics, _validate_panel


NEIGHBORS = 5


def _unit_vectors(values):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, nonempty embedding matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Cosine scoring requires finite nonzero embedding norms")
    return (matrix / norms).astype(np.float32)


@dataclass(frozen=True)
class NormalNeighborBank:
    by_section: tuple[np.ndarray, ...]

    def scores(self, embeddings, labels):
        unit = _unit_vectors(embeddings)
        sections = np.asarray(labels)
        if (sections.shape != (len(unit),) or sections.dtype.kind not in "iu"
                or not np.isin(sections, tuple(SECTION_TO_CLASS.values())).all()
                or unit.shape[1] != self.by_section[0].shape[-1]):
            raise ValueError("Query sections or embedding width differ from the normal bank")
        scores = np.empty(len(unit), dtype=np.float64)
        for section, bank in enumerate(self.by_section):
            indices = np.flatnonzero(sections == section)
            flat = bank.reshape(-1, unit.shape[1])
            for start in range(0, len(indices), 64):
                batch = indices[start:start + 64]
                similarity = (unit[batch] @ flat.T).reshape(len(batch), len(bank), RECORDING_WINDOWS)
                closest_by_parent = similarity.max(axis=2)
                best = np.partition(closest_by_parent, len(bank) - NEIGHBORS, axis=1)[:, -NEIGHBORS:]
                scores[batch] = (1.0 - np.clip(best, -1.0, 1.0)).mean(axis=1, dtype=np.float64)
        return scores


def fit_normal_neighbor_bank(policy, recordings, rows, embeddings):
    """Bind normal reference windows to distinct authorized training parents."""
    parent_ids = tuple(dict.fromkeys(row["parent_file_id"] for row in rows))
    authorize_operation(policy, recordings, operation="reference_fitting", protocol_family=STRICT_DG,
                        input_file_ids=parent_ids)
    validate_derivative_records(policy, recordings, rows, operation="development_cache_write", protocol_family=STRICT_DG)
    if len({recordings[key].file_sha256 for key in parent_ids}) != len(parent_ids):
        raise ValueError("Normal bank repeats parent bytes")
    grouped = defaultdict(dict)
    for offset, row in enumerate(rows):
        parent = recordings[row["parent_file_id"]]
        index = row["window_index"]
        siblings = grouped[parent.file_id]
        if (row["artifact_kind"] != "window" or row["section"] != parent.section
                or type(index) is not int or index in siblings or not 0 <= index < RECORDING_WINDOWS
                or row["start_sample"] != index * WINDOW_SAMPLES or row["end_sample"] != (index + 1) * WINDOW_SAMPLES
                or row["parent_sample_count"] != RECORDING_WINDOWS * WINDOW_SAMPLES):
            raise ValueError("Normal bank window lineage or geometry is invalid")
        siblings[index] = offset
    grouped_by_section = defaultdict(list)
    for key in sorted(grouped):
        siblings = grouped[key]
        if len(siblings) != RECORDING_WINDOWS:
            raise ValueError("Every normal reference parent requires all five windows")
        grouped_by_section[recordings[key].section].append([siblings[i] for i in range(RECORDING_WINDOWS)])
    if (set(grouped_by_section) != set(SECTION_TO_CLASS)
            or any(len(parents) < NEIGHBORS for parents in grouped_by_section.values())):
        raise ValueError("Each section requires at least five distinct normal parents")
    unit = _unit_vectors(embeddings)
    if len(unit) != len(rows):
        raise ValueError("Normal embeddings must align with the lineage rows")
    sections = tuple(unit[grouped_by_section[section]] for section in SECTION_TO_CLASS)
    for section in sections:
        section.setflags(write=False)
    return NormalNeighborBank(sections)


def _recordings(rows, scores, method):
    output, records = aggregate_windows_to_recordings(
        rows, np.arange(len(rows)), scores, method="mean", method_id=method, expected_windows_per_recording=RECORDING_WINDOWS,
    )
    return [{**row, "score": record.score} for row, record in zip(output, records, strict=True)], records


def _arm_metrics(rows, threshold, cap):
    result = _metrics(rows, threshold, cap)
    for section, metrics in result["sections"].items():
        records = [row for row in rows if row["section"] == section]
        metrics["confusion_matrix"] = threshold_metrics_binary(
            [row["label"] for row in records], [row["score"] for row in records], threshold,
        )["confusion_matrix"]
    return result


def _verify_control(rows, expected):
    if len(rows) != len(expected) or {row["record_id"] for row in rows} != expected.keys():
        raise ValueError("Replay does not match archived clean B5 recording membership")
    for row in rows:
        archived = expected[row["record_id"]]
        if ((row["section"], row["label"], row["parent_file_sha256"])
                != (archived.section, archived.label, archived.parent_sha256)
                or not math.isclose(row["score"], archived.score, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("Replay does not reproduce an archived clean B5 recording score")


def run_b5_knn(contract, feature_spec, packages, panel, *, states, archived_scores, read_machine, fpr_cap, advancement):
    """Compare frozen B5 Mahalanobis and cosine kNN with a caller-supplied reader."""
    if (tuple(state.seed for state in states) != PAIRED_SEEDS or any(state.arm != "control" for state in states)
            or set(archived_scores) != set(PAIRED_SEEDS) or fpr_cap != 0.10):
        raise ValueError("Expected the fixed clean three-seed B5 protocol")
    index, cohorts, access, lineage, _ = _validate_panel(contract.leakage, packages, panel)
    if any({key: (row.section, row.label, row.parent_sha256) for key, row in scores.items()} != panel.selection
           for scores in archived_scores.values()):
        raise ValueError("Archived scores do not match the selected panel")
    kernel = make_logmel_kernel(feature_spec)
    spec = contract.model
    hashes = {state.seed: _state_hashes(state) for state in states}

    def batches(role, parent_batch_size):
        parents = cohorts[role]
        for start in range(0, len(parents), parent_batch_size):
            batch, _ = _prepare_machine_batch(contract, feature_spec, kernel, packages,
                                              parents[start:start + parent_batch_size], OPERATIONS[role], read_machine)
            yield batch

    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        result = _compare(states, hashes, spec, contract.leakage, index, cohorts, batches, panel,
                          archived_scores, fpr_cap, access, lineage)
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    result["advancement_screen"] = advancement_screen(result["runs"], **advancement)
    return result


def _compare(states, hashes, spec, policy, index, cohorts, batches, panel, archived_scores, cap, access, lineage):
    training_rows = []
    embeddings = {state.seed: [] for state in states}
    for batch in batches(TRAIN, spec.batch_size):
        training_rows.extend(batch.rows)
        for state in states:
            embeddings[state.seed].append(_embed(state.encoder, batch, state.standardizer, spec))
    banks = {seed: fit_normal_neighbor_bank(policy, index, training_rows, np.concatenate(values))
             for seed, values in embeddings.items()}
    del embeddings
    calibration, = batches(CALIBRATION, len(cohorts[CALIBRATION]))
    calibration_labels = [SECTION_TO_CLASS[row["section"]] for row in calibration.rows]
    thresholds = {}
    for state in states:
        features = _embed(state.encoder, calibration, state.standardizer, spec)
        _, records = _recordings(calibration.rows, banks[state.seed].scores(features, calibration_labels), "cosine_5nn")
        threshold = fit_conservative_normal_threshold(records, cap)
        if (threshold["input_record_ids_sha256"] != panel.calibration_membership
                or state.threshold["input_record_ids_sha256"] != panel.calibration_membership):
            raise ValueError("Calibration membership differs from the frozen panel")
        thresholds[state.seed] = threshold

    selection, = batches(SELECTION, len(cohorts[SELECTION]))
    labels = np.array([SECTION_TO_CLASS[row["section"]] for row in selection.rows])
    output = []
    for state in states:
        features = _embed(state.encoder, selection, state.standardizer, spec)
        control, _ = _recordings(selection.rows,
            score_known_sections(features, labels, state.references, spec.embedding_dimension), "mahalanobis")
        _verify_control(control, archived_scores[state.seed])
        candidate, _ = _recordings(selection.rows, banks[state.seed].scores(features, labels), "cosine_5nn")
        if _state_hashes(state) != hashes[state.seed]:
            raise ValueError("Comparison changed the frozen B5 state")
        threshold = thresholds[state.seed]
        existing = dict(state.threshold)
        paired = {method: {"threshold": calib, "recording_scores": rows, **_arm_metrics(rows, calib["threshold"], cap)}
                  for method, rows, calib in (("mahalanobis", control, existing), ("cosine_5nn", candidate, threshold))}
        output.append({"seed": state.seed, "normal_bank_bytes": sum(bank.nbytes for bank in banks[state.seed].by_section),
                       "paired": paired})
    return {"parent_access": access, "lineage": lineage, "runs": output,
            "window_lineage": [dict(row) for row in (*training_rows, *calibration.rows, *selection.rows)]}


def advancement_screen(runs, *, maximum_observed_macro_fpr, minimum_recall_exclusive, maximum_section_pauc_drop):
    baseline, candidate = ({key: mean(run["paired"][name]["section_macro"][key] for run in runs)
                            for key in runs[0]["paired"][name]["section_macro"]}
                           for name in ("mahalanobis", "cosine_5nn"))
    pauc_metric = "standardized_pauc_at_0_1"
    section_delta = {section: mean(run["paired"]["cosine_5nn"]["sections"][section][pauc_metric]
                                   - run["paired"]["mahalanobis"]["sections"][section][pauc_metric]
                                   for run in runs) for section in SECTION_TO_CLASS}
    checks = {"higher_macro_pauc": candidate[pauc_metric] > baseline[pauc_metric],
              "macro_roc_auc_at_least_control": candidate["roc_auc"] >= baseline["roc_auc"],
              "observed_macro_fpr_within_cap": candidate["false_positive_rate"] <= maximum_observed_macro_fpr,
              "recall_above_b1": candidate["recall"] > minimum_recall_exclusive,
              "section_pauc_loss_within_limit": min(section_delta.values()) >= -maximum_section_pauc_drop}
    return {"advance": all(checks.values()), "checks": checks, "mahalanobis_macro": baseline,
            "cosine_5nn_macro": candidate, "section_pauc_delta": section_delta}
