"""Score the archived B5 development views with parent-distinct cosine 5-NN."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import math
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES, RECORDING_WINDOWS
from argus.audio.noise_augmentation import mix_waveforms_at_snr
from argus.evaluation.matched_reference_grid import ARMS, CONDITIONS, ENDPOINTS, SEEDS, summarize_bound_selection_grid
from argus.evaluation.metrics import fit_conservative_normal_threshold
from argus.features.logmel_cache import make_logmel_kernel
from argus.governance.b5_training_noise_verification import plan_evaluation_crop
from argus.governance.matched_reference_input_projection import EVAL_NOISE_ROLE
from argus.models.b5_cosine_knn import NEIGHBORS, _recordings, fit_normal_neighbor_bank
from argus.models.compact_cnn import SECTION_TO_CLASS
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_b5 import _embed, _lineage_sha256, clean_feature_sha256
from argus.models.matched_reference_fit_runner import (
    CALIBRATION_ROLE, SELECTION_ROLE, TRAIN_ROLE, _features_for_parent, _prepare_machine_batch, _validate_panel,
)
from argus.models.matched_reference_frozen_selection import (
    _json_sha256, _reserved_pcm, _state_hashes, catalog_sha256, logmel_policy_sha256,
)

FPR_CAP = 0.10
MIXTURE_FIELDS = ("noise_crop", "requested_snr_db", "achieved_snr_db", "shared_gain", "peak_after_mix")


def archived_views(report):
    views = defaultdict(dict)
    for row in report["recording_scores"]:
        key = row["model_seed"], row["evaluation_condition"], row["arm_id"]
        parent = row["parent_file_id"]
        if parent in views[key]:
            raise ValueError("Archived views repeat a parent within one arm")
        views[key][parent] = row
    if views.keys() != {(seed, condition, arm) for seed in SEEDS for condition in CONDITIONS for arm in ARMS}:
        raise ValueError("Archived comparison grid is incomplete")
    return views


def planned_crops(views, parents, reserved):
    """Check admitted parent identities and every archived crop before accessing audio."""
    selected = {p.identity.file_id: p.identity for p in parents}
    crops = {}
    for seed in SEEDS:
        for condition_index, condition in enumerate(CONDITIONS):
            arms = [views[seed, condition, arm] for arm in ARMS]
            if any(rows.keys() != selected.keys() for rows in arms):
                raise ValueError("Archived selection membership differs from admission")
            for parent, identity in selected.items():
                left, right = (rows[parent] for rows in arms)
                for row in (left, right):
                    if ((row["parent_file_sha256"], row["section"], row["condition_label"])
                            != (identity.file_sha256, identity.section, identity.condition_label)):
                        raise ValueError("Archived selection lineage differs from admission")
                if any(left.get(key) != right.get(key) for key in MIXTURE_FIELDS):
                    raise ValueError("Archived arms used different noise mixtures")
                if condition_index:
                    crop = plan_evaluation_crop(reserved, seed=seed, condition_index=condition_index - 1,
                                                machine_file_id=parent)
                    if (asdict(crop) != left.get("noise_crop")
                            or crop.end_sample - crop.start_sample != RECORDING_SAMPLES):
                        raise ValueError("Planned noise crop differs from the archived view")
                    crops[seed, condition, parent] = crop
                elif any(key in left or key in right for key in MIXTURE_FIELDS):
                    raise ValueError("Archived clean view contains a noise mixture")
    return crops


def lineage_sha256(parents):
    return _lineage_sha256([{**row, "parent_sample_count": RECORDING_SAMPLES}
                            for parent in parents for row in _parent_rows(parent.identity)])


def grid_metrics(summary):
    rows = summary["metric_cells"]
    output = {}
    for condition in (*CONDITIONS, "noisy_mean"):
        result = {}
        for arm in ARMS:
            subset = [row for row in rows if row["arm_id"] == arm and
                      (row["evaluation_condition"] != "clean" if condition == "noisy_mean"
                       else row["evaluation_condition"] == condition)]
            result[arm] = {metric: mean(row[metric] for row in subset) for metric in ENDPOINTS}
            result[arm].update({metric: mean(row["secondary"][metric] for row in subset)
                                for metric in ("false_positive_rate", "recall")})
        output[condition] = result
    return output


def _fit_banks(contract, batches, states):
    policy, spec = contract.leakage, contract.model
    rows, identities = [], {}
    embeds = {key: [] for key in states}
    for batch, parents in batches:
        identities.update((parent.identity.file_id, parent.identity) for parent in parents)
        rows.extend(batch.rows)
        for key, state in states.items():
            embeds[key].append(_embed(state.encoder, batch, state.standardizer, spec))
    return {key: fit_normal_neighbor_bank(policy, identities, rows, np.concatenate(values))
            for key, values in embeds.items()}


def _assert_clean_replay(expected, scores, threshold):
    if threshold != expected["threshold"]:
        raise ValueError("Clean cosine threshold did not reproduce")
    archive = {row["record_id"]: row for row in expected["recording_scores"]}
    if len(scores) != len(archive) or {row["record_id"] for row in scores} != archive.keys():
        raise ValueError("Clean cosine recording membership did not reproduce")
    for row in scores:
        old = archive[row["record_id"]]
        if (old["parent_file_sha256"] != row["parent_file_sha256"]
                or not math.isclose(old["score"], row["score"], rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError("Clean cosine recording score did not reproduce")


def run_comparison(contract, features, packages, states, archive, freeze, *, read_machine, read_noise,
                   expected_clean=None):
    """Use frozen encoders, clean reference banks and one clean threshold per arm and seed."""
    state_map = {(state.seed, state.arm): state for state in states}
    if len(states) != len(SEEDS) * len(ARMS) or state_map.keys() != {(seed, arm) for seed in SEEDS for arm in ARMS}:
        raise ValueError("Expected the fixed six-state B5 freeze")
    cohorts, _ = _validate_panel(contract, packages)
    if any(count < NEIGHBORS for count in Counter(p.identity.section for p in cohorts[TRAIN_ROLE]).values()):
        raise ValueError("Need five training parents per section before waveform access")
    catalog = catalog_sha256(packages)
    if (freeze["binding"]["catalog_sha256"] != catalog or archive["catalog_sha256"] != catalog
            or freeze["binding"]["logmel_policy_sha256"] != logmel_policy_sha256(features)
            or freeze["training_lineage_sha256"] != lineage_sha256(cohorts[TRAIN_ROLE])
            or freeze["calibration_lineage_sha256"] != lineage_sha256(cohorts[CALIBRATION_ROLE])):
        raise ValueError("Catalog, log-mel policy or clean fitting lineage differs from the freeze")
    reserved = tuple(parent for parent in packages.noise_parents if parent.pool_role == EVAL_NOISE_ROLE and parent.eligible)
    pool = {parent.file_id: parent for parent in reserved}
    if len(pool) != len(reserved) or len({parent.file_sha256 for parent in reserved}) != len(reserved):
        raise ValueError("Duplicate reserved noise parents")
    views = archived_views(archive)
    crops = planned_crops(views, cohorts[SELECTION_ROLE], reserved)
    hashes = {key: _state_hashes(state) for key, state in state_map.items()}
    spec = contract.model
    kernel = make_logmel_kernel(features)

    def prepare(parents, operation, retain_pcm=False):
        return _prepare_machine_batch(contract, features, kernel, packages, parents, operation, read_machine,
                                      retain_pcm=retain_pcm)

    def training_batches():
        parents = cohorts[TRAIN_ROLE]
        for offset in range(0, len(parents), spec.batch_size):
            group = parents[offset:offset + spec.batch_size]
            yield prepare(group, "reference_fitting")[0], group

    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        with threadpool_limits(limits=1, user_api="blas"):
            banks = _fit_banks(contract, training_batches(), state_map)
            calibration, _ = prepare(cohorts[CALIBRATION_ROLE], "normal_only_threshold_fitting")
            if calibration.features_sha256 != freeze["calibration_features_sha256"]:
                raise ValueError("Clean calibration features differ from the freeze")
            cal_labels = [SECTION_TO_CLASS[row["section"]] for row in calibration.rows]
            thresholds = {}
            for key, state in state_map.items():
                values = _embed(state.encoder, calibration, state.standardizer, spec)
                _, records = _recordings(calibration.rows, banks[key].scores(values, cal_labels), "cosine_5nn")
                threshold = fit_conservative_normal_threshold(records, FPR_CAP)
                if threshold["input_record_ids_sha256"] != state.threshold["input_record_ids_sha256"]:
                    raise ValueError("Cosine calibration membership differs from the original arm")
                thresholds[key] = threshold
            selection, machine_pcm = prepare(cohorts[SELECTION_ROLE], "model_comparison", retain_pcm=True)
            rows = _score_views(contract, features, state_map, banks, thresholds, hashes, views, crops,
                                pool, kernel, selection, machine_pcm, catalog, read_noise, expected_clean)
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    if any(_state_hashes(state) != hashes[key] for key, state in state_map.items()):
        raise ValueError("Evaluation changed a frozen B5 state")
    summary = summarize_bound_selection_grid(rows, expected_parent_ids=selection.parent_ids)
    by_condition = {"cosine_5nn": grid_metrics(summary), "archived_mahalanobis": grid_metrics(archive["summary"])}
    paired_deltas = {scorer: {
        condition: {metric: arms["treatment"][metric] - value for metric, value in arms["control"].items()}
        for condition, arms in metrics.items()
    } for scorer, metrics in by_condition.items()}
    return {"recording_scores": rows, "summary": summary, "thresholds": [
        {"model_seed": seed, "arm_id": arm, **value} for (seed, arm), value in thresholds.items()
    ], "by_condition": by_condition, "augmentation_deltas": paired_deltas,
        "clean_cosine_replayed": expected_clean is not None}


def _score_views(contract, features, states, banks, thresholds, hashes, views, crops, pool, kernel,
                 selection, machine_pcm, catalog, read_noise, expected_clean):
    parents = tuple(dict.fromkeys(row["parent_file_id"] for row in selection.rows))
    labels = [SECTION_TO_CLASS[row["section"]] for row in selection.rows]
    normal_hashes = {key: _json_sha256([clean_feature_sha256(section) for section in bank.by_section])
                     for key, bank in banks.items()}
    cached_noise, scores = {}, []
    for seed in SEEDS:
        for condition in CONDITIONS:
            batch = selection
            mixtures = {parent: {} for parent in parents}
            if condition != "clean":
                matrix = np.empty_like(selection.features)
                snr = float(condition.removeprefix("demand_snr_").removesuffix("db"))
                for index, (parent, pcm) in enumerate(zip(parents, machine_pcm, strict=True)):
                    crop = crops[seed, condition, parent]
                    if crop.parent_file_id not in cached_noise:
                        noise = pool[crop.parent_file_id]
                        cached_noise[noise.file_id] = _reserved_pcm(noise, read_noise(noise))
                    fragment = cached_noise[crop.parent_file_id][crop.start_sample:crop.end_sample]
                    mixed = mix_waveforms_at_snr(pcm.astype(np.float32) / 32768,
                                                fragment.astype(np.float32) / 32768, snr)
                    if mixed.absolute_snr_error_db > 1e-4 or mixed.peak_after_shared_gain > 0.99:
                        raise ValueError("Mixture violates the archived SNR or peak rule")
                    mixtures[parent] = {"noise_crop": asdict(crop), "requested_snr_db": snr,
                        "achieved_snr_db": mixed.achieved_snr_db, "shared_gain": mixed.shared_post_mix_gain,
                        "peak_after_mix": mixed.peak_after_shared_gain}
                    start = index * RECORDING_WINDOWS
                    _features_for_parent(mixed.mixture, features, kernel, matrix[start:start + RECORDING_WINDOWS])
                matrix.setflags(write=False)
                batch = replace(selection, features=matrix, features_sha256=clean_feature_sha256(matrix))
            lineage = _json_sha256({"catalog_sha256": catalog, "condition": condition,
                                    "seed": None if condition == "clean" else seed, "mixtures": mixtures})
            for arm in ARMS:
                key = seed, arm
                reference = views[seed, condition, arm]
                for parent, old in reference.items():
                    if (old["view_features_sha256"], old["view_lineage_sha256"],
                            old["model_sha256"]) != (batch.features_sha256, lineage, hashes[key][0]):
                        raise ValueError("Scoring view or frozen encoder differs from the archived comparison")
                    if {field: old[field] for field in MIXTURE_FIELDS if field in old} != mixtures[parent]:
                        raise ValueError("Reconstructed mixture differs from the archived inputs")
                state = states[key]
                values = _embed(state.encoder, batch, state.standardizer, contract.model)
                rows, _ = _recordings(batch.rows, banks[key].scores(values, labels), "cosine_5nn")
                threshold = thresholds[key]
                if condition == "clean" and arm == "control" and expected_clean is not None:
                    _assert_clean_replay(expected_clean[seed], rows, threshold)
                threshold_hash = _json_sha256(threshold)
                for row in rows:
                    scores.append({**reference[row["record_id"]], "method_id": row["method_id"],
                        "score": row["score"], "reference_sha256": normal_hashes[key],
                        "threshold": threshold["threshold"], "threshold_sha256": threshold_hash})
    return scores
