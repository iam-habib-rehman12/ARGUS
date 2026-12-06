"""Rebuild the approved B5 normal banks and pin the deployment candidate."""

from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
import tomllib

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES, RECORDING_WINDOWS
from argus.data.leakage import STRICT_DG, authorize_operation, validate_derivative_records
from argus.features.logmel_cache import make_logmel_kernel
from argus.governance.b5_waveform_verification import MAX_WAV_BYTES, _read_once
from argus.governance.matched_reference_admitted_packages import inspect_closed_admission
from argus.governance.matched_reference_input_projection import _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.b5_cosine_knn import fit_normal_neighbor_bank
from argus.models.compact_cnn import SECTION_TO_CLASS
from argus.models.matched_reference_augmentation import _parent_rows
from argus.models.matched_reference_b5 import _embed, _lineage_sha256
from argus.models.matched_reference_fit_runner import _prepare_machine_batch
from argus.models.matched_reference_frozen_selection import _state_hashes
from prepare_b5_cosine_5nn import ROOT, TRAIN, digest, pinned
from run_b5_cosine_5nn import restore_controls
from run_panns_source_comparison import load_approved_machine_catalog, publish


CONFIG = ROOT / "configs/experiments/b5_knn_deployment_v1.toml"
DESTINATION = ROOT / "outputs/b5_knn_deployment_v1"


def load_context():
    raw = CONFIG.read_bytes()
    config = tomllib.loads(raw.decode())
    bindings = config["bindings"]
    experiment = tomllib.loads(pinned(bindings["comparison_config"]).decode())
    preflight = json.loads(pinned(bindings["comparison_preflight"]))
    summary = json.loads(pinned(bindings["comparison_summary"]))
    if (config["schema_version"] != 1 or config["seed_order"] != experiment["seed_order"]
            or config["profile_seed"] != config["seed_order"][0] or config["windows_per_recording"] != RECORDING_WINDOWS
            or summary["status"] != "completed" or summary["advancement_screen"]["advance"] is not True
            or summary["archive_control_parity"] is not True
            or summary["report_sha256"] != bindings["comparison_report"][1]
            or summary["configuration_sha256"] != bindings["comparison_config"][1]
            or [row["seed"] for row in summary["runs"]] != config["seed_order"]):
        raise ValueError("Deployment candidate differs from the completed comparison")
    for path, expected in summary["source_sha256"].items():
        pinned((path, expected))
    contract, features, states, _, panel, freeze = restore_controls(experiment, preflight)
    return digest(raw), config, summary, contract, features, states, panel, freeze


def build():
    _unredirected(DESTINATION)
    if DESTINATION.exists():
        raise FileExistsError("The deployment candidate output directory already exists")
    config_hash, config, summary, contract, features, states, panel, freeze = load_context()
    report = json.loads(pinned(config["bindings"]["comparison_report"]))
    binding = inspect_closed_admission(ROOT)
    packages, catalog_hash = load_approved_machine_catalog(binding)
    if catalog_hash != summary["machine_catalog_package_sha256"] or packages.grant_id != summary["admission_grant_id"]:
        raise ValueError("The machine catalog differs from the completed comparison")
    training = sorted((parent for parent in packages.machine_parents if parent.identity.split_role == TRAIN),
                      key=lambda parent: parent.identity.file_id)
    grouped_ids = {section: [parent.identity.file_id for parent in training if parent.identity.section == section]
                   for section in SECTION_TO_CLASS}
    index = {parent.identity.file_id: parent.identity for parent in training}
    if (len(index) != len(training) or len(training) != panel.training_count
            or any(len(ids) != config["training_parents_per_section"] for ids in grouped_ids.values())
            or len({parent.identity.file_sha256 for parent in training}) != len(training)):
        raise ValueError("Expected the original distinct training-normal parents in each section")
    training_rows = tuple({**row, "parent_sample_count": RECORDING_SAMPLES}
                          for parent in training for row in _parent_rows(parent.identity))
    train_hash = _lineage_sha256(training_rows)
    recorded_rows = [row for row in report["window_lineage"] if row["inherited_split_role"] == TRAIN]
    if (train_hash != freeze["training_lineage_sha256"] or train_hash != summary["original_training_lineage_sha256"]
            or train_hash != _lineage_sha256(recorded_rows)):
        raise ValueError("Training lineage differs from the completed scoring run")
    receipt = authorize_operation(contract.leakage, index, operation="reference_fitting",
                                  protocol_family=STRICT_DG, input_file_ids=index)
    validate_derivative_records(contract.leakage, index, training_rows,
                                operation="development_cache_write", protocol_family=STRICT_DG)

    audio_root = ROOT / binding.machine_paths.raw_root_relative_path
    seen = set()
    start = perf_counter()

    def reader(parent):
        identity = parent.identity
        if index.get(identity.file_id) != identity or identity.file_id in seen:
            raise ValueError("Unexpected or repeated training waveform")
        path = ROOT / _relative(parent.repository_relative_path, raw_audio=True)
        if not path.is_relative_to(audio_root):
            raise ValueError("Waveform path is outside the admitted raw root")

        def account():
            seen.add(identity.file_id)
            count = len(seen)
            if count == 1 or count % 500 == 0 or count == len(training):
                print(f"Training normals read {count}/{len(training)} at {perf_counter() - start:.0f}s", file=sys.stderr, flush=True)

        return _read_once(path, MAX_WAV_BYTES, account)

    base = {"candidate_id": config["candidate_id"], "configuration_sha256": config_hash,
            "comparison_summary_sha256": config["bindings"]["comparison_summary"][1], "training_lineage_sha256": train_hash,
            "machine_catalog_package_sha256": catalog_hash, "training_authorization": receipt,
            "request": "yes, start working on next step", "profile_seed": config["profile_seed"],
            "training_parents_per_section": {section: len(ids) for section, ids in grouped_ids.items()}}
    DESTINATION.mkdir()
    publish(DESTINATION / "attempt.json", base)
    try:
        spec = contract.model
        torch.set_num_threads(spec.cpu_threads)
        torch.use_deterministic_algorithms(True)
        kernel = make_logmel_kernel(features)
        embeddings = {state.seed: [] for state in states}
        hashes = {state.seed: _state_hashes(state) for state in states}
        with threadpool_limits(limits=1, user_api="blas"):
            for offset in range(0, len(training), spec.batch_size):
                block, _ = _prepare_machine_batch(contract, features, kernel, packages,
                                                   training[offset:offset + spec.batch_size], "reference_fitting", reader)
                for state in states:
                    embeddings[state.seed].append(_embed(state.encoder, block, state.standardizer, spec))
            if seen != index.keys() or any(_state_hashes(state) != hashes[state.seed] for state in states):
                raise ValueError("Training reads or frozen encoder states differ")
            records = []
            for state, existing in zip(states, summary["runs"], strict=True):
                bank = fit_normal_neighbor_bank(contract.leakage, index, training_rows, np.concatenate(embeddings.pop(state.seed)))
                arrays = {f"bank_{section}": bank.by_section[i] for section, i in SECTION_TO_CLASS.items()}
                bank_bytes = sum(array.nbytes for array in arrays.values())
                if bank_bytes != existing["normal_bank_bytes"]:
                    raise ValueError("Rebuilt bank size differs from the measured comparison")
                threshold = existing["paired"]["cosine_5nn"]["threshold"]
                if threshold["input_record_ids_sha256"] != panel.calibration_membership:
                    raise ValueError("Frozen threshold does not bind the original calibration parents")
                buffer = BytesIO()
                np.savez(buffer, **arrays, **{f"parents_{section}": np.array(ids) for section, ids in grouped_ids.items()})
                raw = buffer.getvalue()
                filename = f"{state.seed}-normal-bank.npz"
                _write_exclusive(DESTINATION / filename, raw)
                seal = digest(raw)
                if digest((DESTINATION / filename).read_bytes()) != seal:
                    raise ValueError("Saved deployment bank differs from the generated bank")
                records.append({"seed": state.seed, "bank_file": filename, "bank_sha256": seal, "bank_embedding_bytes": bank_bytes,
                                "encoder_and_normalizer_sha256": hashes[state.seed][0], "threshold": threshold})
        manifest = {**base, "status": "frozen_candidate", "states": records,
                    "opened": {TRAIN: len(seen)}, "elapsed_seconds": perf_counter() - start}
        publish(DESTINATION / "manifest.json", manifest)
        return manifest
    except Exception as error:
        publish(DESTINATION / "failure.json", {**base, "status": "failed", "opened": {TRAIN: len(seen)},
                                               "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True, allow_nan=False))
