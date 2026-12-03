"""Exercise the proposed Model P objective on generated clean cohorts only."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from argus.governance.b5_input_admission import _canonical
from argus.models.compact_cnn import SECTION_TO_CLASS, CompactSectionEncoder, _array_sha256, fit_spectral_standardizer
from argus.models.compact_cnn_development import train_streaming_compact_cnn
from argus.models.domain_generalization import SectionCenterCompactnessLoss
from argus.models.matched_reference_b5 import _model_hash, authorize_batch_operation
from argus.models.matched_reference_comparison import (
    compare_matched_reference_cohorts, generate_comparison_fixtures, validate_comparison_cohorts,
)
from argus.models.matched_reference_training import PAIRED_SEEDS, _normalizer_hashes, load_training_parity_spec


PROPOSAL = "configs/experiments/model_p_compactness_source_v1.toml"
FIXTURE = "configs/experiments/b5_matched_reference_training_parity_v1.toml"


def train_generated_pair(contract, cohorts, seed, weight):
    if type(seed) is not int or seed not in PAIRED_SEEDS:
        raise ValueError("Compactness smoke requires a declared paired seed")
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Compactness treatment weight must be finite and positive")
    batches = (cohorts.training, cohorts.calibration, cohorts.selection)
    if any(not parent.startswith("synthetic:") for batch in batches for parent in batch.parent_ids):
        raise ValueError("Compactness smoke accepts generated parent identities only")
    identities = validate_comparison_cohorts(contract, cohorts)
    training = cohorts.training
    authorize_batch_operation(contract, training, "model_fitting")
    authorize_batch_operation(contract, training, "normalization_fitting")
    spec = replace(contract.model, random_seed=seed)
    standardizer = fit_spectral_standardizer(training.features, spec.time_frames, spec.mel_bins)
    standardizer.mean.setflags(write=False)
    standardizer.scale.setflags(write=False)
    indices = np.arange(len(training.rows), dtype=np.int64)
    labels = np.array([SECTION_TO_CLASS[row["section"]] for row in training.rows], dtype=np.int64)
    objective = SectionCenterCompactnessLoss(spec.embedding_dimension, len(SECTION_TO_CLASS),
        center_loss_weight=weight, normalize_embeddings=True, init_seed=seed)
    centers_before = _array_sha256("section_centers", objective.centers.detach().numpy(), "<f4")
    args = (training.features, indices, labels, standardizer, spec)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            initial_hash = _model_hash(CompactSectionEncoder(spec), standardizer)
            control = train_streaming_compact_cnn(*args)
            treatment = train_streaming_compact_cnn(*args, compactness_objective=objective)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    centers_after = _array_sha256("section_centers", objective.centers.detach().numpy(), "<f4")
    if (centers_after == centers_before or control.model_fingerprint_sha256 == treatment.model_fingerprint_sha256
            or any(not fit.gradient_finite or len(fit.loss_curve) != spec.fixed_epochs
                   or fit.standardizer is not standardizer for fit in (control, treatment))):
        raise ValueError("Generated compactness fit did not complete or update the treatment")
    compared = compare_matched_reference_cohorts(contract, cohorts, control.model, treatment.model)
    if (compared.cohorts != identities
            or _normalizer_hashes(compared.pair.standardizer) != _normalizer_hashes(standardizer)):
        raise ValueError("Paired comparison changed the generated cohorts or clean normalizer")
    arms = []
    for fit, fitted_arm, threshold, rows in zip((control, treatment), compared.pair.arms,
            compared.thresholds, compared.selection_scores.rows_by_arm, strict=True):
        arms.append({"arm_id": fitted_arm.arm_id, "model_sha256": fit.model_fingerprint_sha256,
                     "loss_curve_sha256": fit.loss_curve_sha256, "reference_sha256": fitted_arm.references_sha256,
                     "calibration_sha256": hashlib.sha256(_canonical(dict(threshold)).encode()).hexdigest(),
                     "selection_scores_sha256": hashlib.sha256(_canonical([dict(row) for row in rows]).encode()).hexdigest(),
                     "selection_recordings": len(rows)})
    return {"seed": seed, "fixed_epochs": spec.fixed_epochs, "initial_model_sha256": initial_hash,
            "normalizer_hashes": _normalizer_hashes(standardizer), "centers_before_sha256": centers_before,
            "centers_after_sha256": centers_after, "arms": arms}


def run_smoke(root):
    raw = (root / PROPOSAL).read_bytes()
    proposal = tomllib.loads(raw.decode())
    plan = proposal["comparison"]
    if (proposal["scope"]["data_execution_enabled"] is not False
            or proposal["scope"]["maximum_real_attempts_authorized"] != 0
            or plan["training_augmentation"] != "none" or plan["control_weight"] != 0.0
            or plan["sampler"] != "ordinary_seeded_shuffle" or plan["seeds"] != list(PAIRED_SEEDS)
            or plan["normalize_embeddings_for_center_loss"] is not True
            or plan["center_initialization_seed"] != "paired_model_seed_in_separate_cpu_generator"
            or proposal["evaluation"]["condition"] != "clean"):
        raise ValueError("Unexpected scope or recipe for generated compactness check")
    component, digest = proposal["bindings"]["compactness_implementation"]
    if (component != "src/argus/models/domain_generalization.py"
            or hashlib.sha256((root / component).read_bytes()).hexdigest() != digest):
        raise ValueError("Compactness component differs from the proposed binding")
    fixture = load_training_parity_spec(root / FIXTURE, root).comparison
    if plan["epochs"] != fixture.contract.model.fixed_epochs:
        raise ValueError("Generated test epochs differ from the proposed recipe")
    cohorts = generate_comparison_fixtures(fixture)
    return {"evidence_kind": "generated_software_mechanics_only", "real_data_execution_enabled": False,
            "scientific_acceptance_evaluated": False, "proposal_sha256": hashlib.sha256(raw).hexdigest(),
            "fixture_config_sha256": fixture.configuration_sha256, "treatment_weight": plan["treatment_weight"],
            "paired_checks": [train_generated_pair(fixture.contract, cohorts, seed, plan["treatment_weight"])
                              for seed in plan["seeds"]]}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run_smoke(ROOT), allow_nan=False, sort_keys=True, indent=2))
