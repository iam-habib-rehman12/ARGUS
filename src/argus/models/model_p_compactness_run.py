"""Fit one clean compactness treatment against verified archived B5 controls."""

from dataclasses import replace
from statistics import mean
import os

import numpy as np
import torch

from argus.evaluation.matched_reference_grid import ENDPOINTS, summarize_bound_clean_selection_grid
from argus.features.logmel_cache import make_logmel_kernel
from argus.governance.b5_input_admission import _canonical
from argus.governance.matched_reference_admitted_packages import _pinned_object
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.compact_cnn import SECTION_TO_CLASS, CompactSectionEncoder, _array_sha256, fit_spectral_standardizer
from argus.models.compact_cnn_development import train_streaming_compact_cnn
from argus.models.domain_generalization import SectionCenterCompactnessLoss
from argus.models.matched_reference_b5 import (
    _model_hash, authorize_batch_operation, fit_matched_clean_references,
    fit_matched_normal_thresholds, score_matched_clean_windows,
)
from argus.models.matched_reference_fit_runner import (
    FIT_OPERATIONS, PAIRED_SEEDS, SELECTION_ROLE, _digest, _prepare_machine_batch,
    _restore_arm, _validate_panel, _write_arm,
)
from argus.models.matched_reference_frozen_selection import (
    _json_sha256, _recording_rows, _state_hashes, catalog_sha256, logmel_policy_sha256,
)
from argus.models.matched_reference_training import _normalizer_hashes


def read_control_state(contract, directory, state, seed):
    name = f"{seed}-control.npz"
    if state["arm"] != "control" or state["seed"] != seed or state["state_file"] != name:
        raise ValueError("Archived B5 control state identity differs")
    path = directory / name
    _unredirected(path)
    raw = path.read_bytes()
    if _digest(raw) != state["state_sha256"]:
        raise ValueError("Archived B5 control bundle digest differs")
    return _restore_arm(contract, raw, state)


def _archived_rows(report):
    rows = {}
    for row in report["recording_scores"]:
        if row["split_role"] != SELECTION_ROLE or row["inherited_split_role"] != SELECTION_ROLE:
            raise ValueError("Archived B5 report contains scores outside source selection")
        if row["evaluation_condition"] != "clean" or row["arm_id"] != "control":
            continue
        key = (row["model_seed"], row["parent_file_id"])
        if key in rows:
            raise ValueError("Archived B5 clean control score is duplicated")
        rows[key] = row
    return rows


def _screen(summary, rule):
    macros = {}
    for arm in ("control", "treatment"):
        cells = [item for item in summary["metric_cells"] if item["arm_id"] == arm]
        macros[arm] = {endpoint: mean(item[endpoint] for item in cells) for endpoint in ENDPOINTS}
        macros[arm].update({metric: mean(item["secondary"][metric] for item in cells)
                            for metric in ("recall", "false_positive_rate")})
    left, right = (macros[name] for name in ("control", "treatment"))
    deltas = {key: right[key] - left[key] for key in left}
    auc, pauc = ENDPOINTS
    checks = {
        "observed_fpr_cap": right["false_positive_rate"] <= rule["maximum_treatment_macro_fpr"],
        "recall_delta": deltas["recall"] > rule["minimum_paired_macro_recall_delta_exclusive"],
        "roc_auc_delta": deltas[auc] >= rule["minimum_paired_macro_roc_auc_delta_inclusive"],
        "pauc_delta": deltas[pauc] > rule["minimum_paired_macro_pauc_delta_exclusive"],
        "each_section_pauc_delta": all(item[pauc] >= rule["minimum_paired_pauc_delta_each_section_inclusive"]
                                       for item in summary["clean_section_seed_mean_delta"].values()),
    }
    return {"scope": "descriptive_development_advancement_screen", "checks": checks,
            "arm_macro": macros, "treatment_minus_control": deltas,
            "disposition": "ADVANCE_TREATMENT" if all(checks.values()) else "RETAIN_CLEAN_B5_CONTROL"}


def run_compactness_ablation(contract, feature_spec, packages, *, control_freeze, controls, control_report,
                            read_machine, destination, weight, rule, binding):
    """Verify the old clean inputs, freeze the new fits, then score the shared clean panel."""
    cohorts, _ = _validate_panel(contract, packages)
    catalog = catalog_sha256(packages)
    if (control_freeze["admission_grant_id"] != packages.grant_id
            or control_freeze["binding"]["catalog_sha256"] != catalog
            or control_freeze["binding"]["logmel_policy_sha256"] != logmel_policy_sha256(feature_spec)
            or tuple(controls) != PAIRED_SEEDS or contract.model.fixed_epochs != 12):
        raise ValueError("Current clean catalog or recipe differs from the archived B5 binding")
    archive = _archived_rows(control_report)
    selection_ids = frozenset(parent.identity.file_id for parent in cohorts[SELECTION_ROLE])
    if set(archive) != {(seed, parent_id) for seed in PAIRED_SEEDS for parent_id in selection_ids}:
        raise ValueError("Archived clean scores do not cover the admitted panel")

    kernel = make_logmel_kernel(feature_spec)
    batches = {}
    for role, operation in FIT_OPERATIONS.items():
        batches[role], _ = _prepare_machine_batch(contract, feature_spec, kernel, packages, cohorts[role], operation, read_machine)
    training, calibration = (batches[role] for role in FIT_OPERATIONS)
    identities = {f"{cohort}_{field}_sha256": getattr(batch, f"{field}_sha256")
                  for cohort, batch in (("training", training), ("calibration", calibration))
                  for field in ("lineage", "features")}
    if any(control_freeze[key] != digest for key, digest in identities.items()):
        raise ValueError("Rebuilt clean training or calibration differs from frozen control")
    authorize_batch_operation(contract, training, "model_fitting")
    authorize_batch_operation(contract, training, "normalization_fitting")
    std = fit_spectral_standardizer(training.features, contract.model.time_frames, contract.model.mel_bins)
    std.mean.setflags(write=False)
    std.scale.setflags(write=False)
    if any(_normalizer_hashes(control.standardizer) != _normalizer_hashes(std) for control in controls.values()):
        raise ValueError("Rebuilt clean normalizer differs from frozen control")
    initial = {entry["seed"]: entry["initial_encoder_sha256"] for entry in control_freeze["training_mixtures"]}
    indices = np.arange(len(training.rows), dtype=np.int64)
    labels = np.array([SECTION_TO_CLASS[row["section"]] for row in training.rows], dtype=np.int64)
    states = []
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(contract.model.cpu_threads)
        torch.use_deterministic_algorithms(True)
        for seed, control in controls.items():
            spec = replace(contract.model, random_seed=seed)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                if _model_hash(CompactSectionEncoder(spec), std) != initial[seed]:
                    raise ValueError("Initial Model P encoder differs from archived B5")
                objective = SectionCenterCompactnessLoss(spec.embedding_dimension, len(SECTION_TO_CLASS),
                    center_loss_weight=weight, normalize_embeddings=True, init_seed=seed)
                center_sha = _array_sha256("section_centers", objective.centers.detach().numpy(), "<f4")
                treatment = train_streaming_compact_cnn(training.features, indices, labels, std, spec,
                                                        compactness_objective=objective)
            final_center_sha = _array_sha256("section_centers", objective.centers.detach().numpy(), "<f4")
            if final_center_sha == center_sha or not treatment.gradient_finite or len(treatment.loss_curve) != spec.fixed_epochs:
                raise ValueError("Compactness treatment did not complete its fixed fit")
            pair = fit_matched_clean_references(contract, training, control.encoder, treatment.model)
            thresholds = fit_matched_normal_thresholds(score_matched_clean_windows(pair, calibration))
            left = pair.arms[0]
            if (left.model_sha256, left.references_sha256, _json_sha256(dict(thresholds[0]))) != _state_hashes(control):
                raise ValueError("Recomputed B5 scoring state differs from the archived control")
            states.append({**_write_arm(destination, seed, pair.arms[1], pair.standardizer, thresholds[1], treatment),
                           "initial_encoder_sha256": initial[seed], "centers_before_sha256": center_sha,
                           "centers_after_sha256": final_center_sha})
        del pair, thresholds, batches, training, calibration
        payload = _canonical({"status": "FROZEN", "binding": binding, **identities,
                              "catalog_sha256": catalog, "states": states}).encode()
        prepared = destination / "freeze.prepared.json"
        _write_exclusive(prepared, payload)
        os.link(prepared, destination / "freeze.json")
        freeze_sha = _digest(payload)
        manifest = _pinned_object((destination / "freeze.json").read_bytes(), freeze_sha, "Model P freeze")
        treatments = {}
        if [record["seed"] for record in manifest["states"]] != list(PAIRED_SEEDS):
            raise ValueError("Treatment freeze requires all paired seeds")
        for record in manifest["states"]:
            name = f"{record['seed']}-treatment.npz"
            if record["state_file"] != name or record["arm"] != "treatment":
                raise ValueError("Treatment freeze state identity differs")
            path = destination / name
            _unredirected(path)
            raw = path.read_bytes()
            if _digest(raw) != record["state_sha256"]:
                raise ValueError("Treatment bundle digest differs")
            treatments[record["seed"]] = _restore_arm(contract, raw, record)
        selection, _ = _prepare_machine_batch(contract, feature_spec, kernel, packages, cohorts[SELECTION_ROLE],
                                              "model_comparison", read_machine)
        mixtures = {parent.identity.file_id: {} for parent in cohorts[SELECTION_ROLE]}
        lineage = _json_sha256({"catalog_sha256": catalog, "condition": "clean", "seed": None, "mixtures": mixtures})
        rows = []
        for seed, control in controls.items():
            for state in (control, treatments[seed]):
                scores = _recording_rows(contract, state, selection.rows, selection.features, mixtures, "clean",
                                         selection.features_sha256, lineage, _state_hashes(state))
                if state.arm == "control" and any(dict(row) != archive[seed, row["parent_file_id"]] for row in scores):
                    raise ValueError("Recomputed clean selection scores differ from the archived B5 control")
                rows.extend(scores)
        summary = summarize_bound_clean_selection_grid(rows, expected_parent_ids=selection_ids)
        return {"treatment_freeze_sha256": freeze_sha, "recording_scores": rows, "summary": summary,
                "advancement_screen": _screen(summary, rule) if rule is not None else None}
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
