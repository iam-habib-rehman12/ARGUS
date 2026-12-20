"""Evaluate PSD §25 compression & quantization parity for B5 + Cosine 5-NN (EXP-07).

Default execution (`--generated`) runs a deterministic generated-fixture parity audit
across all 5 compression variants (PyTorch FP32, Exported BN-Folded FP32, Dynamic INT8,
Static Calibrated INT8, and Static INT8 + INT8 Normal Bank) with zero dataset access.

Passing `--real-source` evaluates the frozen 3-seed `b5_knn_deployment_v1` states and
normal banks on the admitted source-development panel (`model_train_source_normal`
activation calibration subset, `threshold_calibration_source` normal recalibration
track, and `model_selection_source` 120-recording evaluation panel), opening zero
protected recordings (`normal_validation_source`, `reserved_target_adaptation_normal`,
`final_source_test`, `final_target_test`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.leakage import RecordingIdentity, load_leakage_spec  # noqa: E402
from argus.edge.onnx_int8_deployment import (  # noqa: E402
    WINDOWS_PER_RECORDING,
    evaluate_cosine_knn_compression_parity,
)
from argus.edge.quantization_parity import QuantizationParityLimits  # noqa: E402
from argus.evaluation.metrics import fit_conservative_normal_threshold  # noqa: E402
from argus.evaluation.temporal_aggregation import aggregate_windows_to_recordings  # noqa: E402
from argus.models.b5_cosine_knn import fit_normal_neighbor_bank  # noqa: E402
from argus.models.compact_cnn import (  # noqa: E402
    SECTIONS,
    SECTION_TO_CLASS,
    extract_embeddings,
    generate_synthetic_spectrograms,
    load_compact_cnn_smoke_spec,
    load_compact_cnn_spec,
    train_compact_cnn,
)


DEFAULT_CONFIG = REPOSITORY_ROOT / "configs/experiments/b5_onnx_int8_parity_v1.toml"
SMOKE_CONFIG = REPOSITORY_ROOT / "configs/experiments/day22_compact_cnn_smoke_v1.toml"


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_config_bindings(config: dict) -> None:
    for name, pair in config["bindings"].items():
        rel_path, expected_sha = pair
        target = REPOSITORY_ROOT / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing pinned {name} artifact: {rel_path}")
        observed = _sha256_bytes(target)
        if observed != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {name} ({rel_path}): expected {expected_sha}, observed {observed}"
            )


def _synthetic_parent_and_windows(
    record_id: str,
    section: str,
    role: str,
    condition: str,
    label: int,
) -> tuple[RecordingIdentity, list[dict[str, object]]]:
    file_hash = hashlib.sha256(record_id.encode("utf-8")).hexdigest()
    access = "fit" if role == "model_train_source_normal" else "development"
    parent = RecordingIdentity(
        file_id=record_id,
        relative_path=f"synthetic/{section}/{record_id}.wav",
        file_sha256=file_hash,
        section=section,
        domain="source",
        provided_partition="synthetic",
        task_role="synthetic",
        condition_label=condition,
        parent_recording_lineage=f"lineage:{record_id}",
        exact_duplicate_group_id="none",
        split_role=role,
        access_class=access,
    )
    rows = [
        {
            "artifact_id": f"{record_id}:w{w}",
            "artifact_kind": "window",
            "parent_file_id": record_id,
            "parent_file_sha256": file_hash,
            "inherited_split_role": role,
            "inherited_access_class": access,
            "parent_recording_lineage": parent.parent_recording_lineage,
            "section": section,
            "domain": "source",
            "condition_label": condition,
            "label": label,
            "window_index": w,
            "start_sample": w * 32000,
            "end_sample": (w + 1) * 32000,
            "parent_sample_count": WINDOWS_PER_RECORDING * 32000,
        }
        for w in range(WINDOWS_PER_RECORDING)
    ]
    return parent, rows


def run_generated_parity(config_path: Path = DEFAULT_CONFIG) -> dict[str, object]:
    """Run full 5-variant Cosine 5-NN compression parity on deterministic generated spectrograms."""
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _verify_config_bindings(config)
    limits = QuantizationParityLimits(**config["limits"])
    policy = load_leakage_spec(
        REPOSITORY_ROOT / config["bindings"]["development_policy"][0],
        REPOSITORY_ROOT,
    )
    spec = load_compact_cnn_spec(
        REPOSITORY_ROOT / config["bindings"]["model_config"][0],
        REPOSITORY_ROOT,
    )
    smoke = load_compact_cnn_smoke_spec(SMOKE_CONFIG, REPOSITORY_ROOT)
    # Increase synthetic counts so every section has >= 6 distinct 5-window parents (30 windows/sec)
    from dataclasses import replace

    rich_smoke = replace(
        smoke,
        train_normal_per_section=30,
        diagnostic_normal_per_section=20,
        diagnostic_shifted_per_section=20,
    )
    data = generate_synthetic_spectrograms(rich_smoke, spec)
    trained = train_compact_cnn(
        data.train_normal,
        data.train_labels,
        spec,
        batch_size=18,
        fixed_epochs=8,
    )

    # Group synthetic spectrograms into valid 5-window parent recordings per section
    recordings: dict[str, RecordingIdentity] = {}
    train_rows: list[dict[str, object]] = []
    train_specs: list[np.ndarray] = []
    for class_idx, section in enumerate(SECTIONS):
        sec_frames = data.train_normal[data.train_labels == class_idx]
        for p_idx in range(6):
            parent, w_rows = _synthetic_parent_and_windows(
                f"syn-train-{section}-{p_idx:02d}",
                section,
                "model_train_source_normal",
                "normal",
                0,
            )
            recordings[parent.file_id] = parent
            train_rows.extend(w_rows)
            train_specs.append(sec_frames[p_idx * 5 : (p_idx + 1) * 5])

    train_matrix = np.concatenate(train_specs, axis=0)
    train_std = trained.standardizer.transform(train_matrix, spec.time_frames, spec.mel_bins)
    train_emb = extract_embeddings(trained, train_matrix, spec)
    fp32_bank = fit_normal_neighbor_bank(policy, recordings, train_rows, train_emb)

    cal_rows: list[dict[str, object]] = []
    cal_specs: list[np.ndarray] = []
    eval_rows: list[dict[str, object]] = []
    eval_specs: list[np.ndarray] = []

    for class_idx, section in enumerate(SECTIONS):
        norm_frames = data.diagnostic_normal[data.diagnostic_normal_labels == class_idx]
        anom_frames = data.diagnostic_shifted[data.diagnostic_shifted_labels == class_idx]
        # 2 normal recordings per section for threshold calibration
        for p_idx in range(2):
            parent, w_rows = _synthetic_parent_and_windows(
                f"syn-cal-{section}-{p_idx:02d}",
                section,
                "threshold_calibration_source",
                "normal",
                0,
            )
            recordings[parent.file_id] = parent
            cal_rows.extend(w_rows)
            cal_specs.append(norm_frames[p_idx * 5 : (p_idx + 1) * 5])
        # 2 normal + 4 anomaly recordings per section for selection evaluation
        for p_idx in range(2, 4):
            parent, w_rows = _synthetic_parent_and_windows(
                f"syn-sel-norm-{section}-{p_idx:02d}",
                section,
                "model_selection_source",
                "normal",
                0,
            )
            recordings[parent.file_id] = parent
            eval_rows.extend(w_rows)
            eval_specs.append(norm_frames[p_idx * 5 : (p_idx + 1) * 5])
        for p_idx in range(4):
            parent, w_rows = _synthetic_parent_and_windows(
                f"syn-sel-anom-{section}-{p_idx:02d}",
                section,
                "model_selection_source",
                "anomaly",
                1,
            )
            recordings[parent.file_id] = parent
            eval_rows.extend(w_rows)
            eval_specs.append(anom_frames[p_idx * 5 : (p_idx + 1) * 5])

    cal_matrix = np.concatenate(cal_specs, axis=0)
    cal_std = trained.standardizer.transform(cal_matrix, spec.time_frames, spec.mel_bins)
    cal_emb = extract_embeddings(trained, cal_matrix, spec)
    cal_sec_idx = np.asarray([SECTION_TO_CLASS[str(r["section"])] for r in cal_rows])
    _, cal_records = aggregate_windows_to_recordings(
        cal_rows,
        np.arange(len(cal_rows)),
        fp32_bank.scores(cal_emb, cal_sec_idx),
        method="mean",
        method_id="cosine_5nn",
        expected_windows_per_recording=WINDOWS_PER_RECORDING,
    )
    frozen_tau = float(
        fit_conservative_normal_threshold(cal_records, config["maximum_calibration_fpr"])[
            "threshold"
        ]
    )

    eval_matrix = np.concatenate(eval_specs, axis=0)
    eval_std = trained.standardizer.transform(eval_matrix, spec.time_frames, spec.mel_bins)

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(spec.cpu_threads)
        report = evaluate_cosine_knn_compression_parity(
            trained.model,
            spec,
            fp32_bank,
            frozen_tau,
            static_calibration_inputs=train_std,
            eval_standardized_inputs=eval_std,
            eval_window_rows=eval_rows,
            threshold_calibration_inputs=cal_std,
            threshold_calibration_window_rows=cal_rows,
            static_calibration_roles=["model_train_source_normal"] * len(train_rows),
            eval_roles=["model_selection_source"] * len(eval_rows),
            threshold_calibration_roles=["threshold_calibration_source"] * len(cal_rows),
            maximum_calibration_fpr=config["maximum_calibration_fpr"],
            limits=limits,
            batch_size=18,
        )
    finally:
        torch.set_num_threads(old_threads)

    return {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "evidence_type": "generated_cosine_knn_compression_parity",
        "configuration_sha256": _sha256_bytes(config_path),
        "protected_roles_accessed": False,
        "report": report.to_dict(),
    }


def run_real_source_parity(config_path: Path = DEFAULT_CONFIG) -> dict[str, object]:
    """Evaluate all 3 frozen `b5_knn_deployment_v1` seeds on the admitted real source panel.

    Reads strictly permitted source-only cohorts (`model_train_source_normal` deterministic
    activation-calibration subset, `threshold_calibration_source` 60 clean normals, and
    `model_selection_source` 120 recordings) once per parent waveform, opening zero
    protected recordings (`normal_validation_source`, `reserved_target_adaptation_normal`,
    `final_source_test`, `final_target_test`).
    """
    from collections import Counter

    from argus.features.logmel_cache import make_logmel_kernel
    from argus.governance.b5_waveform_verification import MAX_WAV_BYTES, _read_once
    from argus.governance.matched_reference_admitted_packages import inspect_closed_admission
    from argus.governance.matched_reference_input_projection import _relative
    from argus.models.matched_reference_fit_runner import _prepare_machine_batch
    import freeze_b5_knn_deployment as deploy_freeze
    import profile_b5_knn_deployment as deploy_profile
    from run_panns_source_comparison import load_approved_machine_catalog

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _verify_config_bindings(config)
    limits = QuantizationParityLimits(**config["limits"])

    _, deploy_cfg, _, contract, features, states, panel, _ = deploy_freeze.load_context()
    manifest_raw = (REPOSITORY_ROOT / config["bindings"]["deployment_manifest"][0]).read_bytes()
    deploy_manifest = json.loads(manifest_raw)

    binding = inspect_closed_admission(REPOSITORY_ROOT)
    packages, catalog_sha = load_approved_machine_catalog(binding)
    audio_root = REPOSITORY_ROOT / binding.machine_paths.raw_root_relative_path

    per_sec_cal = int(config["static_calibration_parents_per_section"])
    train_parents = []
    for section in SECTIONS:
        sec_train = sorted(
            (
                p
                for p in packages.machine_parents
                if p.identity.split_role == "model_train_source_normal"
                and p.identity.section == section
            ),
            key=lambda p: p.identity.file_id,
        )
        train_parents.extend(sec_train[:per_sec_cal])

    cal_parents = sorted(
        (
            p
            for p in packages.machine_parents
            if p.identity.split_role == "threshold_calibration_source"
            and p.identity.condition_label == "normal"
        ),
        key=lambda p: p.identity.file_id,
    )
    sel_parents = sorted(
        (
            p
            for p in packages.machine_parents
            if p.identity.split_role == "model_selection_source"
            and p.identity.file_id in panel.selection
        ),
        key=lambda p: p.identity.file_id,
    )

    seen: set[str] = set()
    opened = Counter()

    def _read_once_parent(parent):
        fid = parent.identity.file_id
        if fid in seen:
            raise ValueError(f"Repeated waveform open refused: {fid}")
        path = REPOSITORY_ROOT / _relative(parent.repository_relative_path, raw_audio=True)
        if not path.is_relative_to(audio_root):
            raise ValueError("Waveform path outside admitted raw root")

        def _debit():
            seen.add(fid)
            opened[parent.identity.split_role] += 1

        return _read_once(path, MAX_WAV_BYTES, _debit)

    kernel = make_logmel_kernel(features)
    train_batch, _ = _prepare_machine_batch(
        contract,
        features,
        kernel,
        packages,
        train_parents,
        "normalization_fitting",
        _read_once_parent,
    )
    cal_batch, _ = _prepare_machine_batch(
        contract,
        features,
        kernel,
        packages,
        cal_parents,
        "normal_only_threshold_fitting",
        _read_once_parent,
    )
    sel_batch, _ = _prepare_machine_batch(
        contract,
        features,
        kernel,
        packages,
        sel_parents,
        "model_comparison",
        _read_once_parent,
    )

    spec = contract.model
    seed_reports = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(spec.cpu_threads)
        for state, sealed in zip(states, deploy_manifest["states"], strict=True):
            bank = deploy_profile.load_bank(
                sealed,
                spec.embedding_dimension,
                deploy_cfg["training_parents_per_section"],
            )
            train_std = state.standardizer.transform(
                train_batch.features, spec.time_frames, spec.mel_bins
            )
            cal_std = state.standardizer.transform(
                cal_batch.features, spec.time_frames, spec.mel_bins
            )
            sel_std = state.standardizer.transform(
                sel_batch.features, spec.time_frames, spec.mel_bins
            )
            cal_rows = [
                {**dict(r), "label": 0} for r in cal_batch.rows
            ]
            sel_rows = [
                {
                    **dict(r),
                    "label": int(panel.selection[str(r["parent_file_id"])][1]),
                }
                for r in sel_batch.rows
            ]
            rep = evaluate_cosine_knn_compression_parity(
                state.encoder,
                spec,
                bank,
                float(sealed["threshold"]["threshold"]),
                static_calibration_inputs=train_std,
                eval_standardized_inputs=sel_std,
                eval_window_rows=sel_rows,
                threshold_calibration_inputs=cal_std,
                threshold_calibration_window_rows=cal_rows,
                static_calibration_roles=["model_train_source_normal"] * len(train_batch.rows),
                eval_roles=["model_selection_source"] * len(sel_rows),
                threshold_calibration_roles=["threshold_calibration_source"] * len(cal_rows),
                maximum_calibration_fpr=config["maximum_calibration_fpr"],
                limits=limits,
                batch_size=spec.batch_size,
            )
            seed_reports.append({"seed": state.seed, **rep.to_dict()})
    finally:
        torch.set_num_threads(old_threads)

    out_dir = REPOSITORY_ROOT / "results/experiments/b5_onnx_int8_parity_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "evidence_type": "source_development_cosine_knn_compression_parity",
        "configuration_sha256": _sha256_bytes(config_path),
        "machine_catalog_sha256": catalog_sha,
        "opened_waveform_counts": dict(opened),
        "protected_roles_accessed": False,
        "all_seeds_gate_passed": all(r["gate_passed"] for r in seed_reports),
        "seed_reports": seed_reports,
    }
    out_file = out_dir / "source_summary.json"
    out_file.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + chr(10),
        encoding="utf-8",
    )
    return summary_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PSD §25 B5 + Cosine 5-NN ONNX/INT8 compression parity verification."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG.relative_to(REPOSITORY_ROOT).as_posix()),
        help="Repository-relative TOML configuration path.",
    )
    parser.add_argument(
        "--real-source",
        action="store_true",
        help="Evaluate the 3 frozen b5_knn_deployment_v1 seeds on admitted source-only audio.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if str(REPOSITORY_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
    if args.real_source:
        payload = run_real_source_parity(REPOSITORY_ROOT / args.config)
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0 if payload["all_seeds_gate_passed"] else 1
    payload = run_generated_parity(REPOSITORY_ROOT / args.config)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0 if payload["report"]["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
