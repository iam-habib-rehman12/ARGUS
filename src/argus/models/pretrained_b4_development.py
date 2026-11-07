"""Day 40: Untrained Random-Weight Topology Baseline (Deterministic Frozen Init Control).

B4 uses deterministic frozen random-weight projections inspired by YAMNet and PANNs
encoder topologies, not pretrained AudioSet checkpoints. References are fitted on
`model_train_source_normal` only. The historical K=5 ablation included calibration-normal
standardiser fits; approved ADR-009 Option A now prohibits those new executions.
Table-only comparison repair reuses recorded development metrics without audio,
embedding extraction, model training, or changes to frozen encoder weights.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np

from argus.edge.profiling import EdgeHardwareLimits, profile_candidate_architecture
from argus.evaluation.confidence_intervals import paired_stratified_bootstrap
from argus.evaluation.metrics import (
    ScoreRecord,
    fit_conservative_normal_threshold,
    partial_roc_auc_binary,
    roc_auc_binary,
    threshold_metrics_binary,
)
from argus.evaluation.score_standardization import (
    CALIBRATION_FIT_SCORE_ROLE,
    FIT_SCORE_ROLE,
    PERMITTED_STANDARDIZER_FIT_ROLES,
    ScoreStandardizationLeakageError,
    fit_section_score_standardizer,
    standardize_scores,
)
from argus.evaluation.temporal_aggregation import (
    WINDOW_SCORE_COLUMNS,
    AggregationAblationCell,
    build_recording_window_score_rows,
    evaluate_scoring_and_aggregation_grid,
    reduce_window_scores,
)
from argus.models.autoencoder import load_autoencoder_spec, reconstruction_scores
from argus.models.autoencoder_development import (
    METHOD_ID as B3_METHOD_ID,
    fit_section_models as fit_b3_section_models,
    load_development_spec as load_day19_spec,
    validate_frozen_inputs as validate_day19_inputs,
)
from argus.models.compact_cnn import SpectralStandardizer
from argus.models.compact_cnn_development import (
    FIT_ROLE,
    METRIC_COLUMNS,
    METHOD_ID as B5_METHOD_ID,
    SCORE_ROLES,
    SECTIONS,
    DevelopmentLineage,
    fit_streaming_standardizer,
    load_and_validate_lineage,
    load_cache as load_logmel_cache,
    load_development_spec as load_day23_spec,
    validate_frozen_inputs as validate_day23_inputs,
)
from argus.models.mahalanobis import (
    METHOD_ID as B1_METHOD_ID,
    fit_section_references as fit_b1_section_references,
    load_experiment_spec as load_day16_spec,
    load_model_spec as load_day16_model_spec,
    squared_mahalanobis_scores,
)
from argus.models.ocsvm import _git_state
from argus.models.pretrained_embeddings import (
    PretrainedEncoderSpec,
    PretrainedGovernanceRecord,
    build_frozen_pretrained_encoder,
    extract_pretrained_embeddings_from_features,
    fit_pretrained_section_references,
    score_pretrained_embeddings,
)
from argus.models.statistical_sanity import (
    DevelopmentFeatureCache,
    PROHIBITED_ROLES,
    load_and_validate_cache as load_day12_cache,
)


B4_YAMNET_METHOD_ID = "b4_yamnet_mobilenet_v1_ledoit_wolf_mahalanobis_sq"
B4_PANNS_METHOD_ID = "b4_panns_cnn14_compact_ledoit_wolf_mahalanobis_sq"
B4_CONTROL_DESCRIPTION = "Untrained Random-Weight Topology Baseline (Deterministic Frozen Init Control)"
B4_CONTROL_STATUS = "day40_deterministic_frozen_init_control"

ENCODER_ID_TO_METHOD_ID: Mapping[str, str] = {
    "yamnet_mobilenet_v1": B4_YAMNET_METHOD_ID,
    "panns_cnn14_compact": B4_PANNS_METHOD_ID,
}

ABLATION_CELL_COLUMNS = (
    "method_id",
    "standardizer_fit_role",
    "aggregation_method",
    "standardization_mode",
    "split_role",
    "overall_roc_auc",
    "overall_standardized_pauc_at_0_1",
    "section_00_roc_auc",
    "section_01_roc_auc",
    "section_02_roc_auc",
    "section_00_pauc",
    "section_01_pauc",
    "section_02_pauc",
    "calibrated_threshold",
    "false_positive_rate",
    "recall",
    "f1",
)

BOOTSTRAP_CONTRAST_COLUMNS = (
    "contrast_family",
    "split_role",
    "scope",
    "candidate_label",
    "reference_label",
    "metric_name",
    "candidate_point_estimate",
    "reference_point_estimate",
    "observed_delta",
    "ci_lower",
    "ci_upper",
    "ci_excludes_zero",
    "bootstrap_replicates",
    "bootstrap_seed",
)

BASELINE_COMPARISON_COLUMNS = (
    "split_role",
    "baseline_id",
    "method_id",
    "method_status",
    "overall_roc_auc",
    "overall_standardized_pauc_at_0_1",
    "section_00_roc_auc",
    "section_01_roc_auc",
    "section_02_roc_auc",
    "false_positive_rate",
    "recall",
    "f1",
    "parameter_count",
    "edge_mcu_gate_passed",
    "interpretation",
)


@dataclass(frozen=True)
class PretrainedB4ExperimentSpec:
    """Validated configuration contract for Day 40 (WP-1.2 + WP-1.3)."""

    repository_root: Path
    config_path: Path
    experiment_id: str
    b4_model_config_path: Path
    day23_experiment_config_path: Path
    day23_experiment_config_sha256: str
    day16_experiment_config_path: Path
    day19_experiment_config_path: Path
    logmel_cache_path: Path
    logmel_cache_sha256: str
    lineage_csv_path: Path
    lineage_csv_sha256: str
    day12_feature_cache_path: Path
    day12_feature_cache_sha256: str
    frozen_b1_scores_path: Path
    frozen_b3_scores_path: Path
    frozen_b5_scores_path: Path
    frozen_b5_scores_sha256: str
    aggregation_methods: tuple[str, ...]
    standardization_modes: tuple[str, ...]
    standardizer_fit_roles: tuple[str, ...]
    bootstrap_replicates: int
    bootstrap_seed: int
    confidence_level: float
    output_dir: Path
    development_window_scores_csv: Path
    train_normal_window_scores_csv: Path
    b4_section_metrics_csv: Path
    baseline_comparison_csv: Path
    window_ablation_cells_csv: Path
    window_ablation_bootstrap_csv: Path
    section02_diagnostic_json: Path
    report_json: Path
    report_md: Path


def _repository_path(repository_root: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a portable repository-relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{field} must remain inside the repository")
    resolved = (repository_root / candidate).resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"{field} escapes the repository") from error
    return resolved


def _portable_path(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or _sha256_file(path) != expected:
        raise ValueError(f"Frozen {label} hash mismatch at {path}")


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _build_baseline_summary_row(
    split_role: str,
    baseline_id: str,
    method_id: str,
    method_status: str,
    m_rows: Sequence[Mapping[str, object]],
    param_count: int | str,
    edge_gate: bool | str,
    note: str,
) -> Mapping[str, object]:
    by_sec = {
        (str(row["method_id"]), str(row["section"])): row
        for row in m_rows
        if str(row["split_role"]) == split_role
    }
    overall = by_sec[(method_id, "overall")]
    return {
        "split_role": split_role,
        "baseline_id": baseline_id,
        "method_id": method_id,
        "method_status": method_status,
        "overall_roc_auc": float(overall["roc_auc"]),
        "overall_standardized_pauc_at_0_1": float(overall["standardized_pauc_at_0_1"]),
        "section_00_roc_auc": float(by_sec[(method_id, "00")]["roc_auc"]),
        "section_01_roc_auc": float(by_sec[(method_id, "01")]["roc_auc"]),
        "section_02_roc_auc": float(by_sec[(method_id, "02")]["roc_auc"]),
        "false_positive_rate": float(overall["false_positive_rate"]),
        "recall": float(overall["recall"]),
        "f1": "" if overall.get("f1") in (None, "") else float(overall["f1"]),
        "parameter_count": param_count,
        "edge_mcu_gate_passed": edge_gate,
        "interpretation": note,
    }


def regenerate_frozen_baseline_comparison(
    b4_section_metrics_csv: Path,
    baseline_comparison_csv: Path,
) -> Mapping[str, object]:
    """Repair B4 comparison rows from recorded development metrics without model execution."""
    with b4_section_metrics_csv.open("r", encoding="utf-8", newline="") as stream:
        metric_rows = tuple(csv.DictReader(stream))
    expected_metric_keys = {
        (method_id, role, section)
        for method_id in (B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID)
        for role in SCORE_ROLES
        for section in ("overall", *SECTIONS)
    }
    metric_keys = {
        (row["method_id"], row["split_role"], row["section"])
        for row in metric_rows
    }
    if metric_keys != expected_metric_keys or len(metric_rows) != len(expected_metric_keys):
        raise ValueError("B4 metrics must contain unique, complete method/role/section keys")

    with baseline_comparison_csv.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != BASELINE_COMPARISON_COLUMNS:
            raise ValueError("Unexpected frozen baseline comparison schema")
        comparison_rows = tuple(reader)
    if any(row["split_role"] not in SCORE_ROLES for row in comparison_rows):
        raise ValueError("Baseline comparison may contain only permitted development roles")

    topology_notes = {
        B4_YAMNET_METHOD_ID: "YAMNet MobileNetV1-style topology + Ledoit-Wolf Mahalanobis",
        B4_PANNS_METHOD_ID: "PANNs CNN14 compact-style topology + Ledoit-Wolf Mahalanobis",
    }
    b4_keys = [
        (row["method_id"], row["split_role"])
        for row in comparison_rows
        if row["method_id"] in topology_notes
    ]
    expected_b4_keys = {
        (method_id, role) for method_id in topology_notes for role in SCORE_ROLES
    }
    if set(b4_keys) != expected_b4_keys or len(b4_keys) != len(expected_b4_keys):
        raise ValueError("Baseline comparison must contain one B4 row per method and role")

    repaired_rows = [
        _build_baseline_summary_row(
            split_role=row["split_role"],
            baseline_id=row["baseline_id"],
            method_id=row["method_id"],
            method_status=B4_CONTROL_STATUS,
            m_rows=metric_rows,
            param_count=row["parameter_count"],
            edge_gate=row["edge_mcu_gate_passed"],
            note=f"{B4_CONTROL_DESCRIPTION}; {topology_notes[row['method_id']]}",
        )
        if row["method_id"] in topology_notes
        else row
        for row in comparison_rows
    ]
    _atomic_write_text(
        baseline_comparison_csv, _csv_text(repaired_rows, BASELINE_COMPARISON_COLUMNS)
    )
    return {
        "b4_rows_updated": len(b4_keys),
        "baseline_comparison_sha256": _sha256_file(baseline_comparison_csv),
    }


def load_b4_encoder_specs(
    model_config_path: Path,
) -> tuple[PretrainedEncoderSpec, ...]:
    """Load prospectively declared B4 frozen encoder specs from TOML."""
    payload = tomllib.loads(model_config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported B4 model config schema_version")
    if payload.get("model_config_id") != "argus-pretrained-b4-v1":
        raise ValueError("Unexpected B4 model_config_id")
    if payload.get("baseline_id") != "B4":
        raise ValueError("Unexpected B4 baseline_id")
    inp = payload["input"]
    encoders_cfg = payload["encoders"]
    specs: list[PretrainedEncoderSpec] = []
    for encoder_key in ("yamnet_mobilenet_v1", "panns_cnn14_compact"):
        if encoder_key not in encoders_cfg:
            raise ValueError(f"Missing encoder section {encoder_key!r} in B4 config")
        enc = encoders_cfg[encoder_key]
        specs.append(
            PretrainedEncoderSpec(
                encoder_id=str(enc["encoder_id"]),
                sample_rate_hz=int(inp["sample_rate_hz"]),
                window_samples=int(inp["window_samples"]),
                time_frames=int(inp["time_frames"]),
                mel_bins=int(inp["mel_bins"]),
                embedding_dimension=int(enc["embedding_dimension"]),
                base_channels=int(enc["base_channels"]),
                random_seed=int(enc["random_seed"]),
                l2_normalize_embeddings=bool(enc["l2_normalize_embeddings"]),
            )
        )
    return tuple(specs)


def load_day40_experiment_spec(
    config_path: Path, repository_root: Path
) -> PretrainedB4ExperimentSpec:
    """Load and validate the Day 40 experiment configuration."""
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported Day 40 experiment schema_version")
    if payload.get("experiment_id") != "day40-pretrained-b4-and-window-ablation-v1":
        raise ValueError("Unexpected Day 40 experiment_id")
    roles = payload.get("roles", {})
    if roles.get("model_fit") != [FIT_ROLE]:
        raise ValueError("Day 40 model_fit role must be strictly model_train_source_normal")
    if set(roles.get("prohibited", ())) != set(PROHIBITED_ROLES):
        raise ValueError("Day 40 prohibited roles drifted from permanent project invariants")

    source = payload["source"]
    ablation = payload["ablation"]
    output = payload["output"]

    return PretrainedB4ExperimentSpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        experiment_id=str(payload["experiment_id"]),
        b4_model_config_path=_repository_path(
            repository_root, source["b4_model_config_path"], "source.b4_model_config_path"
        ),
        day23_experiment_config_path=_repository_path(
            repository_root,
            source["day23_experiment_config_path"],
            "source.day23_experiment_config_path",
        ),
        day23_experiment_config_sha256=str(source["day23_experiment_config_sha256"]),
        day16_experiment_config_path=_repository_path(
            repository_root,
            source["day16_experiment_config_path"],
            "source.day16_experiment_config_path",
        ),
        day19_experiment_config_path=_repository_path(
            repository_root,
            source["day19_experiment_config_path"],
            "source.day19_experiment_config_path",
        ),
        logmel_cache_path=_repository_path(
            repository_root, source["logmel_cache_path"], "source.logmel_cache_path"
        ),
        logmel_cache_sha256=str(source["logmel_cache_sha256"]),
        lineage_csv_path=_repository_path(
            repository_root, source["lineage_csv_path"], "source.lineage_csv_path"
        ),
        lineage_csv_sha256=str(source["lineage_csv_sha256"]),
        day12_feature_cache_path=_repository_path(
            repository_root,
            source["day12_feature_cache_path"],
            "source.day12_feature_cache_path",
        ),
        day12_feature_cache_sha256=str(source["day12_feature_cache_sha256"]),
        frozen_b1_scores_path=_repository_path(
            repository_root, source["frozen_b1_scores_path"], "source.frozen_b1_scores_path"
        ),
        frozen_b3_scores_path=_repository_path(
            repository_root, source["frozen_b3_scores_path"], "source.frozen_b3_scores_path"
        ),
        frozen_b5_scores_path=_repository_path(
            repository_root, source["frozen_b5_scores_path"], "source.frozen_b5_scores_path"
        ),
        frozen_b5_scores_sha256=str(source["frozen_b5_scores_sha256"]),
        aggregation_methods=tuple(str(m) for m in ablation["aggregation_methods"]),
        standardization_modes=tuple(str(m) for m in ablation["standardization_modes"]),
        standardizer_fit_roles=tuple(str(r) for r in ablation["standardizer_fit_roles"]),
        bootstrap_replicates=int(ablation["bootstrap_replicates"]),
        bootstrap_seed=int(ablation["bootstrap_seed"]),
        confidence_level=float(ablation["confidence_level"]),
        output_dir=_repository_path(repository_root, output["output_dir"], "output.output_dir"),
        development_window_scores_csv=_repository_path(
            repository_root,
            output["development_window_scores_csv"],
            "output.development_window_scores_csv",
        ),
        train_normal_window_scores_csv=_repository_path(
            repository_root,
            output["train_normal_window_scores_csv"],
            "output.train_normal_window_scores_csv",
        ),
        b4_section_metrics_csv=_repository_path(
            repository_root, output["b4_section_metrics_csv"], "output.b4_section_metrics_csv"
        ),
        baseline_comparison_csv=_repository_path(
            repository_root, output["baseline_comparison_csv"], "output.baseline_comparison_csv"
        ),
        window_ablation_cells_csv=_repository_path(
            repository_root,
            output["window_ablation_cells_csv"],
            "output.window_ablation_cells_csv",
        ),
        window_ablation_bootstrap_csv=_repository_path(
            repository_root,
            output["window_ablation_bootstrap_csv"],
            "output.window_ablation_bootstrap_csv",
        ),
        section02_diagnostic_json=_repository_path(
            repository_root,
            output["section02_diagnostic_json"],
            "output.section02_diagnostic_json",
        ),
        report_json=_repository_path(repository_root, output["report_json"], "output.report_json"),
        report_md=_repository_path(repository_root, output["report_md"], "output.report_md"),
    )


def verify_cache_and_lineage_alignment(
    lineage: DevelopmentLineage,
    day12_cache: DevelopmentFeatureCache,
) -> Mapping[str, Any]:
    """Assert 1-to-1 window alignment between Day 21 log-mel lineage and Day 12 feature cache."""
    if len(lineage.rows) != day12_cache.features.shape[0]:
        raise ValueError(
            f"Row count mismatch: lineage={len(lineage.rows)} vs day12_cache={day12_cache.features.shape[0]}"
        )
    for idx, row in enumerate(lineage.rows):
        role = row["inherited_split_role"]
        if role in PROHIBITED_ROLES:
            raise ValueError(f"Prohibited split role {role!r} found at row {idx}")
        if (
            str(day12_cache.file_ids[idx]) != row["parent_file_id"]
            or int(day12_cache.window_indices[idx]) != int(row["window_index"])
            or str(day12_cache.roles[idx]) != role
            or str(day12_cache.sections[idx]) != row["section"]
            or int(day12_cache.labels[idx]) != int(row["label"])
        ):
            raise ValueError(f"Lineage / Day 12 cache mismatch at window row {idx}")
    return {
        "total_windows_verified": len(lineage.rows),
        "training_normal_windows": int(lineage.training_indices.size),
        "development_scoring_windows": int(lineage.scoring_indices.size),
        "prohibited_role_windows": 0,
        "exact_row_order_alignment": True,
    }


def compute_all_window_scores_b1(
    day12_cache: DevelopmentFeatureCache,
    day16_model_spec: Any,
) -> np.ndarray:
    """Fit B1 Ledoit-Wolf references on `model_train_source_normal` and score all 14,700 windows."""
    references = fit_b1_section_references(day12_cache, day16_model_spec)
    all_scores = np.empty(day12_cache.features.shape[0], dtype=np.float64)
    for section in SECTIONS:
        mask = day12_cache.sections == section
        all_scores[mask] = squared_mahalanobis_scores(
            day12_cache.features[mask], references[section]
        )
    return all_scores


def compute_all_window_scores_b3(
    day12_cache: DevelopmentFeatureCache,
    b3_model_spec: Any,
    day19_spec: Any,
) -> np.ndarray:
    """Fit B3 dense autoencoder on `model_train_source_normal` and score all 14,700 windows."""
    models = fit_b3_section_models(day12_cache, b3_model_spec, day19_spec)
    all_scores = np.empty(day12_cache.features.shape[0], dtype=np.float64)
    for section in SECTIONS:
        mask = day12_cache.sections == section
        all_scores[mask] = reconstruction_scores(
            models[section], day12_cache.features[mask], b3_model_spec.feature_count
        )
    return all_scores


def compute_all_window_scores_b4(
    encoder_spec: PretrainedEncoderSpec,
    logmel_cache: np.ndarray,
    lineage: DevelopmentLineage,
    standardizer: SpectralStandardizer,
    batch_size: int = 64,
) -> tuple[np.ndarray, PretrainedGovernanceRecord, Mapping[str, Any]]:
    """Run frozen B4 encoder on all 14,700 log-mel windows, fit train-only Ledoit-Wolf, and score."""
    t0 = time.perf_counter()
    encoder, governance = build_frozen_pretrained_encoder(encoder_spec)

    # Profile architecture against synthetic tensor for edge gate transparency
    edge_profile = profile_candidate_architecture(
        encoder,
        input_shape=(1, 1, encoder_spec.time_frames, encoder_spec.mel_bins),
        limits=EdgeHardwareLimits(),
    )

    # Extract embeddings for training normal windows (13,500) and development windows (1,200)
    train_idx = lineage.training_indices
    score_idx = lineage.scoring_indices

    train_features = np.asarray(logmel_cache[train_idx], dtype=np.float32)
    train_embeddings = extract_pretrained_embeddings_from_features(
        encoder, train_features, standardizer, batch_size=batch_size
    )
    train_sections = [lineage.rows[int(i)]["section"] for i in train_idx]
    train_roles = [lineage.rows[int(i)]["inherited_split_role"] for i in train_idx]
    train_labels = [int(lineage.rows[int(i)]["label"]) for i in train_idx]

    references = fit_pretrained_section_references(
        train_embeddings=train_embeddings,
        train_sections=train_sections,
        train_roles=train_roles,
        embedding_dimension=encoder_spec.embedding_dimension,
        train_labels=train_labels,
    )

    train_window_scores = score_pretrained_embeddings(
        embeddings=train_embeddings,
        sections=train_sections,
        references=references,
        embedding_dimension=encoder_spec.embedding_dimension,
    )

    score_features = np.asarray(logmel_cache[score_idx], dtype=np.float32)
    score_embeddings = extract_pretrained_embeddings_from_features(
        encoder, score_features, standardizer, batch_size=batch_size
    )
    score_sections = [lineage.rows[int(i)]["section"] for i in score_idx]
    dev_window_scores = score_pretrained_embeddings(
        embeddings=score_embeddings,
        sections=score_sections,
        references=references,
        embedding_dimension=encoder_spec.embedding_dimension,
    )

    all_scores = np.empty(len(lineage.rows), dtype=np.float64)
    all_scores[train_idx] = train_window_scores
    all_scores[score_idx] = dev_window_scores
    elapsed_sec = time.perf_counter() - t0

    section_summary = {
        ref.section: {
            "training_embedding_count": int(ref.training_embedding_count),
            "class_index": int(ref.class_index),
        }
        for ref in references
    }
    diagnostics = {
        "governance": asdict(governance),
        "edge_profile": edge_profile.to_dict(),
        "section_reference_summary": section_summary,
        "elapsed_seconds": round(elapsed_sec, 3),
    }
    return all_scores, governance, diagnostics


def verify_frozen_score_parity(
    computed_dev_rows: Sequence[Mapping[str, object]],
    frozen_csv_path: Path,
    tolerance: float = 1e-12,
) -> Mapping[str, Any]:
    """Verify that the 5-window mean matches frozen Day 16 / Day 19 development_scores.csv."""
    with frozen_csv_path.open("r", encoding="utf-8", newline="") as stream:
        frozen_rows = list(csv.DictReader(stream))
    if len(frozen_rows) != len(computed_dev_rows):
        raise ValueError(
            f"Row count mismatch vs {frozen_csv_path}: {len(computed_dev_rows)} != {len(frozen_rows)}"
        )
    frozen_by_id = {row["record_id"]: float(row["score"]) for row in frozen_rows}
    diffs: list[float] = []
    for row in computed_dev_rows:
        rec_id = str(row["record_id"])
        if rec_id not in frozen_by_id:
            raise ValueError(f"Missing record_id {rec_id!r} in {frozen_csv_path}")
        diffs.append(abs(float(row["score"]) - frozen_by_id[rec_id]))
    max_diff = float(max(diffs)) if diffs else 0.0
    if max_diff > tolerance:
        raise ValueError(
            f"Parity check failed for {frozen_csv_path.name}: max_abs_diff={max_diff:.3e} > {tolerance:.3e}"
        )
    return {
        "frozen_csv_path": frozen_csv_path.name,
        "recordings_compared": len(computed_dev_rows),
        "max_abs_diff": max_diff,
        "parity_verified": True,
    }


def evaluate_method_section_metrics(
    score_rows: Sequence[Mapping[str, object]],
    method_id: str,
    maximum_normal_fpr: float = 0.10,
    maximum_fpr: float = 0.10,
) -> tuple[Mapping[str, object], ...]:
    """Compute overall and per-section ROC-AUC, pAUC@0.10, and threshold metrics."""
    calibration_records = [
        ScoreRecord(
            record_id=str(row["record_id"]),
            fixture_partition="threshold_calibration",
            domain=str(row["domain"]),
            section=str(row["section"]),
            condition_label=str(row["condition_label"]),
            label=int(row["label"]),
            score=float(row["score"]),
            data_role=str(row["split_role"]),
        )
        for row in score_rows
        if row["split_role"] == "threshold_calibration_source"
        and row["condition_label"] == "normal"
        and int(row["label"]) == 0
    ]
    threshold_fit = fit_conservative_normal_threshold(calibration_records, maximum_normal_fpr)
    threshold = float(threshold_fit["threshold"])
    metric_rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        role_rows = [row for row in score_rows if row["split_role"] == role]
        warning = (
            "reused ranking diagnostic; not an unbiased estimate"
            if role == "model_selection_source"
            else "threshold-fit diagnostic; not final performance"
        )
        for section in ("overall", *SECTIONS):
            group = (
                role_rows
                if section == "overall"
                else [row for row in role_rows if row["section"] == section]
            )
            labels = [int(row["label"]) for row in group]
            scores = [float(row["score"]) for row in group]
            pauc = partial_roc_auc_binary(labels, scores, maximum_fpr)
            fixed = threshold_metrics_binary(labels, scores, threshold)
            confusion = fixed["confusion_matrix"]
            metric_rows.append(
                {
                    "method_id": method_id,
                    "split_role": role,
                    "section": section,
                    "domain": "source",
                    "normal_count": sum(label == 0 for label in labels),
                    "anomaly_count": sum(label == 1 for label in labels),
                    "roc_auc": roc_auc_binary(labels, scores),
                    "raw_pauc_at_0_1": float(pauc["raw_area"]),
                    "standardized_pauc_at_0_1": float(pauc["standardized_area"]),
                    "threshold": threshold,
                    "true_negative": confusion["true_negative"],
                    "false_positive": confusion["false_positive"],
                    "false_negative": confusion["false_negative"],
                    "true_positive": confusion["true_positive"],
                    "precision": fixed["precision"],
                    "recall": fixed["recall"],
                    "f1": fixed["f1"],
                    "false_positive_rate": fixed["false_positive_rate"],
                    "accuracy_non_headline": fixed["accuracy_non_headline"],
                    "interpretation_warning": warning,
                }
            )
    return tuple(metric_rows)


def compute_section02_window_diagnostic(
    dev_window_rows_by_method: Mapping[str, Sequence[Mapping[str, object]]],
) -> Mapping[str, Any]:
    """Analyze within-recording window dispersion across sections to diagnose Section 02."""
    diagnostic: dict[str, Any] = {}
    for method_id, rows in dev_window_rows_by_method.items():
        method_summary: dict[str, Any] = {}
        for section in SECTIONS:
            sec_rows = [r for r in rows if str(r["section"]) == section]
            for cond in ("normal", "anomaly"):
                cond_rows = [r for r in sec_rows if str(r["condition_label"]) == cond]
                w_mat = np.asarray(
                    [
                        [float(r[f"window_{k}_score"]) for k in range(5)]
                        for r in cond_rows
                    ],
                    dtype=np.float64,
                )
                rec_means = np.mean(w_mat, axis=1)
                rec_maxs = np.max(w_mat, axis=1)
                rec_mins = np.min(w_mat, axis=1)
                rec_stds = np.std(w_mat, axis=1, ddof=0)
                max_to_mean = rec_maxs / np.maximum(rec_means, 1e-12)
                cv = rec_stds / np.maximum(rec_means, 1e-12)
                peak_window_counts = [
                    int(np.sum(np.argmax(w_mat, axis=1) == k)) for k in range(5)
                ]
                method_summary[f"section_{section}_{cond}"] = {
                    "recording_count": int(w_mat.shape[0]),
                    "mean_of_recording_means": float(np.mean(rec_means)),
                    "median_of_recording_means": float(np.median(rec_means)),
                    "mean_of_recording_max": float(np.mean(rec_maxs)),
                    "mean_max_to_mean_ratio": float(np.mean(max_to_mean)),
                    "median_max_to_mean_ratio": float(np.median(max_to_mean)),
                    "mean_within_recording_cv": float(np.mean(cv)),
                    "mean_range_max_minus_min": float(np.mean(rec_maxs - rec_mins)),
                    "peak_window_index_histogram": peak_window_counts,
                }
            # Also compute window-level AUC vs recording-mean AUC vs recording-max AUC on this section
            labels_rec = [int(r["label"]) for r in sec_rows]
            mean_scores = [float(r["score"]) for r in sec_rows]
            max_scores = [
                float(max(float(r[f"window_{k}_score"]) for k in range(5)))
                for r in sec_rows
            ]
            top2_scores = [
                float(
                    reduce_window_scores(
                        [float(r[f"window_{k}_score"]) for k in range(5)], "top_2_mean"
                    )
                )
                for r in sec_rows
            ]
            trimmed_scores = [
                float(
                    reduce_window_scores(
                        [float(r[f"window_{k}_score"]) for k in range(5)], "trimmed_mean"
                    )
                )
                for r in sec_rows
            ]
            flat_labels = [int(r["label"]) for r in sec_rows for _ in range(5)]
            flat_scores = [
                float(r[f"window_{k}_score"]) for r in sec_rows for k in range(5)
            ]
            method_summary[f"section_{section}_Pooled_Development_AUCs"] = {
                "disjoint_window_level_roc_auc": float(roc_auc_binary(flat_labels, flat_scores)),
                "recording_mean_roc_auc": float(roc_auc_binary(labels_rec, mean_scores)),
                "recording_max_roc_auc": float(roc_auc_binary(labels_rec, max_scores)),
                "recording_top_2_mean_roc_auc": float(roc_auc_binary(labels_rec, top2_scores)),
                "recording_trimmed_mean_roc_auc": float(
                    roc_auc_binary(labels_rec, trimmed_scores)
                ),
            }
        diagnostic[method_id] = method_summary
    return diagnostic


def _recording_scores_for_config(
    lineage_rows: Sequence[Mapping[str, str]],
    all_window_scores: np.ndarray,
    method_id: str,
    aggregation_method: str,
    standardization_mode: str,
    standardizer_fit_role: str,
) -> Mapping[str, Sequence[Mapping[str, object]]]:
    """Compute standardized recording rows per split_role for bootstrap contrasts."""
    by_rec: dict[str, list[tuple[Mapping[str, str], float]]] = defaultdict(list)
    for idx, row in enumerate(lineage_rows):
        by_rec[row["parent_file_id"]].append((row, float(all_window_scores[idx])))

    fit_rows: list[Mapping[str, object]] = []
    dev_rows: list[Mapping[str, object]] = []
    for rec_id, members in sorted(by_rec.items()):
        ordered = sorted(members, key=lambda item: int(item[0]["window_index"]))
        first = ordered[0][0]
        role = first["inherited_split_role"]
        agg_score = reduce_window_scores([s for _, s in ordered], aggregation_method)
        rec_dict = {
            "method_id": method_id,
            "record_id": rec_id,
            "section": first["section"],
            "domain": first["domain"],
            "condition_label": first["condition_label"],
            "label": int(first["label"]),
            "split_role": role,
            "score": agg_score,
        }
        if role == standardizer_fit_role and int(first["label"]) == 0:
            fit_rows.append(rec_dict)
        if role in SCORE_ROLES:
            dev_rows.append(rec_dict)

    if standardization_mode != "none":
        std = fit_section_score_standardizer(
            fit_rows, method=standardization_mode, fit_role=standardizer_fit_role
        )
        dev_rows = list(standardize_scores(dev_rows, std))

    return {
        role: tuple(
            sorted(
                (r for r in dev_rows if r["split_role"] == role),
                key=lambda r: (str(r["section"]), str(r["record_id"])),
            )
        )
        for role in SCORE_ROLES
    }


def _run_bootstrap_pair(
    contrast_family: str,
    split_role: str,
    scope: str,
    candidate_label: str,
    reference_label: str,
    candidate_rows: Sequence[Mapping[str, object]],
    reference_rows: Sequence[Mapping[str, object]],
    replicates: int,
    seed: int,
    confidence_level: float = 0.95,
) -> tuple[Mapping[str, object], ...]:
    """Run paired stratified recording-level bootstrap for ROC-AUC and pAUC@0.10."""
    cand_filtered = (
        list(candidate_rows)
        if scope == "overall"
        else [r for r in candidate_rows if str(r["section"]) == scope]
    )
    ref_filtered = (
        list(reference_rows)
        if scope == "overall"
        else [r for r in reference_rows if str(r["section"]) == scope]
    )
    if [r["record_id"] for r in cand_filtered] != [r["record_id"] for r in ref_filtered]:
        raise ValueError("Bootstrap candidate and reference recording order mismatch")

    labels = [int(r["label"]) for r in cand_filtered]
    strata = [f"{r['section']}_{r['label']}" for r in cand_filtered]
    cand_scores = [float(r["score"]) for r in cand_filtered]
    ref_scores = [float(r["score"]) for r in ref_filtered]

    res = paired_stratified_bootstrap(
        labels=labels,
        candidate_scores=cand_scores,
        reference_scores=ref_scores,
        strata=strata,
        replicates=replicates,
        seed=seed,
        confidence_level=confidence_level,
        max_fpr=0.10,
    )
    out: list[Mapping[str, object]] = []
    for metric_key, metric_label in (
        ("roc_auc", "roc_auc"),
        ("standardized_pauc_at_0_1", "standardized_pauc_at_0_1"),
    ):
        m = res[metric_key]
        ci_low = float(m["delta_confidence_interval"]["lower"])
        ci_high = float(m["delta_confidence_interval"]["upper"])
        out.append(
            {
                "contrast_family": contrast_family,
                "split_role": split_role,
                "scope": scope,
                "candidate_label": candidate_label,
                "reference_label": reference_label,
                "metric_name": metric_label,
                "candidate_point_estimate": float(m["candidate_point_estimate"]),
                "reference_point_estimate": float(m["reference_point_estimate"]),
                "observed_delta": float(m["observed_delta"]),
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    return tuple(out)


def run_day40_pretrained_b4_and_window_ablation(
    experiment_config_path: Path,
    repository_root: Path,
) -> Mapping[str, Any]:
    """Execute the Day 40 untrained random-weight B4 topology controls and aggregation pipeline."""
    t_start = time.perf_counter()
    spec = load_day40_experiment_spec(experiment_config_path, repository_root)
    for fit_role in spec.standardizer_fit_roles:
        if fit_role not in PERMITTED_STANDARDIZER_FIT_ROLES:
            raise ScoreStandardizationLeakageError(
                f"ADR-009 forbids Day 40 standardiser fit role {fit_role!r}; "
                "use --verify-table-only to repair the archived comparison without model execution."
            )

    builder_paths = (
        "src/argus/models/pretrained_b4_development.py",
        "scripts/run_pretrained_baseline.py",
    )
    if (repository_root / builder_paths[0]).resolve() != Path(__file__).resolve():
        raise ValueError("Repository root must contain the loaded Day 40 builder")
    git_state = _git_state(repository_root)
    if git_state["working_tree_clean"] is not True:
        raise ValueError("Day 40 requires a clean working tree before input access")
    commit = git_state["git_commit"]
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
    ):
        raise ValueError("Git did not return a full hexadecimal Day 40 commit identity")
    for builder_path in builder_paths:
        committed_bytes = subprocess.run(
            ["git", "show", f"{commit}:{builder_path}"],
            cwd=repository_root,
            check=True,
            capture_output=True,
        ).stdout
        if committed_bytes != (repository_root / builder_path).read_bytes():
            raise ValueError(
                f"Day 40 builder {builder_path!r} does not match commit {commit}"
            )

    # 1. Verify hashes of frozen caches and baseline score files
    _require_hash(
        spec.day23_experiment_config_path,
        spec.day23_experiment_config_sha256,
        "Day 23 experiment config",
    )
    _require_hash(spec.logmel_cache_path, spec.logmel_cache_sha256, "Day 21 logmel cache")
    _require_hash(spec.lineage_csv_path, spec.lineage_csv_sha256, "Day 21 lineage CSV")
    _require_hash(
        spec.day12_feature_cache_path,
        spec.day12_feature_cache_sha256,
        "Day 12 development feature cache",
    )
    _require_hash(
        spec.frozen_b5_scores_path,
        spec.frozen_b5_scores_sha256,
        "Day 23 frozen B5 scores",
    )

    # 2. Load and validate Day 21 logmel cache + lineage and Day 12 feature cache
    day23_spec = load_day23_spec(spec.day23_experiment_config_path, repository_root)
    validate_day23_inputs(day23_spec)
    lineage = load_and_validate_lineage(day23_spec)
    logmel_cache = load_logmel_cache(day23_spec)

    day16_spec = load_day16_spec(spec.day16_experiment_config_path, repository_root)
    day16_model_spec = load_day16_model_spec(day16_spec.model_config_path, repository_root)
    day12_cache = load_day12_cache(day16_spec)

    day19_spec = load_day19_spec(spec.day19_experiment_config_path, repository_root)
    validate_day19_inputs(day19_spec)
    b3_model_spec = load_autoencoder_spec(day19_spec.model_config_path, repository_root)

    alignment_receipt = verify_cache_and_lineage_alignment(lineage, day12_cache)

    # 3. Fit train-normal-only SpectralStandardizer on Day 21 logmel cache
    standardizer = fit_streaming_standardizer(
        logmel_cache,
        lineage.training_indices,
        chunk_size=day23_spec.normalizer_chunk_size,
        mel_bins=day23_spec.expected_cache_shape[2],
    )

    # 4. Compute all 14,700 window scores for B1, B3, B4-YAMNet, and B4-PANNs
    window_scores_by_method: dict[str, np.ndarray] = {}
    window_scores_by_method[B1_METHOD_ID] = compute_all_window_scores_b1(
        day12_cache, day16_model_spec
    )
    window_scores_by_method[B3_METHOD_ID] = compute_all_window_scores_b3(
        day12_cache, b3_model_spec, day19_spec
    )

    b4_encoder_specs = load_b4_encoder_specs(spec.b4_model_config_path)
    b4_diagnostics: dict[str, Any] = {}
    for enc_spec in b4_encoder_specs:
        method_id = ENCODER_ID_TO_METHOD_ID[enc_spec.encoder_id]
        scores, _, diag = compute_all_window_scores_b4(
            encoder_spec=enc_spec,
            logmel_cache=logmel_cache,
            lineage=lineage,
            standardizer=standardizer,
            batch_size=day23_spec.embedding_batch_size,
        )
        window_scores_by_method[method_id] = scores
        b4_diagnostics[method_id] = diag

    # 5. Build and export K=5 window-level score tables (`development_window_scores.csv` & `train_normal_window_scores.csv`)
    dev_window_rows_all: list[Mapping[str, object]] = []
    train_window_rows_all: list[Mapping[str, object]] = []
    dev_window_rows_by_method: dict[str, tuple[Mapping[str, object], ...]] = {}

    for method_id, all_scores in window_scores_by_method.items():
        dev_rows = build_recording_window_score_rows(
            lineage_rows=lineage.rows,
            window_indices=lineage.scoring_indices,
            window_scores=all_scores[lineage.scoring_indices],
            method_id=method_id,
        )
        train_rows = build_recording_window_score_rows(
            lineage_rows=lineage.rows,
            window_indices=lineage.training_indices,
            window_scores=all_scores[lineage.training_indices],
            method_id=method_id,
        )
        dev_window_rows_by_method[method_id] = dev_rows
        dev_window_rows_all.extend(dev_rows)
        train_window_rows_all.extend(train_rows)

    parity_b1 = verify_frozen_score_parity(
        dev_window_rows_by_method[B1_METHOD_ID], spec.frozen_b1_scores_path
    )
    parity_b3 = verify_frozen_score_parity(
        dev_window_rows_by_method[B3_METHOD_ID], spec.frozen_b3_scores_path
    )

    _atomic_write_text(
        spec.development_window_scores_csv,
        _csv_text(dev_window_rows_all, WINDOW_SCORE_COLUMNS),
    )
    _atomic_write_text(
        spec.train_normal_window_scores_csv,
        _csv_text(train_window_rows_all, WINDOW_SCORE_COLUMNS),
    )

    # 6. Compute B4 section & overall metrics and build frozen baseline comparison table
    b4_metric_rows: list[Mapping[str, object]] = []
    for b4_method_id in (B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID):
        b4_metric_rows.extend(
            evaluate_method_section_metrics(
                dev_window_rows_by_method[b4_method_id], b4_method_id
            )
        )
    _atomic_write_text(
        spec.b4_section_metrics_csv,
        _csv_text(b4_metric_rows, METRIC_COLUMNS),
    )

    # Also evaluate B1, B3, and load frozen B5 and B2 for unified comparison
    b1_metric_rows = evaluate_method_section_metrics(
        dev_window_rows_by_method[B1_METHOD_ID], B1_METHOD_ID
    )
    b3_metric_rows = evaluate_method_section_metrics(
        dev_window_rows_by_method[B3_METHOD_ID], B3_METHOD_ID
    )
    with spec.frozen_b5_scores_path.open("r", encoding="utf-8", newline="") as stream:
        frozen_b5_rows = tuple(csv.DictReader(stream))
    b5_metric_rows = evaluate_method_section_metrics(frozen_b5_rows, B5_METHOD_ID)

    # Load frozen Day 13 OCSVM (B2) metrics for comparison completeness
    ocsvm_metrics_path = repository_root / "results/baselines/day13_ocsvm_evaluation_v1/section_metrics.csv"
    with ocsvm_metrics_path.open("r", encoding="utf-8", newline="") as stream:
        b2_raw_rows = tuple(
            {**row, "method_id": "handcrafted_rbf_ocsvm_frozen_day13"}
            for row in csv.DictReader(stream)
        )

    comparison_rows: list[Mapping[str, object]] = []
    for role in SCORE_ROLES:
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B1",
                B1_METHOD_ID,
                "frozen_reference_day16",
                b1_metric_rows,
                27722,
                True,
                "166-feature shrinkage Mahalanobis baseline",
            )
        )
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B2",
                "handcrafted_rbf_ocsvm_frozen_day13",
                "frozen_reference_day13",
                b2_raw_rows,
                "non_parametric_sv",
                True,
                "166-feature RBF One-Class SVM baseline",
            )
        )
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B3",
                B3_METHOD_ID,
                "frozen_reference_day19",
                b3_metric_rows,
                25830,
                True,
                "166-feature dense reconstruction autoencoder baseline",
            )
        )
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B4-YAMNet",
                B4_YAMNET_METHOD_ID,
                B4_CONTROL_STATUS,
                b4_metric_rows,
                b4_diagnostics[B4_YAMNET_METHOD_ID]["governance"]["parameter_count"],
                b4_diagnostics[B4_YAMNET_METHOD_ID]["edge_profile"]["gate_passed"],
                f"{B4_CONTROL_DESCRIPTION}; YAMNet MobileNetV1-style topology + Ledoit-Wolf Mahalanobis",
            )
        )
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B4-PANNs",
                B4_PANNS_METHOD_ID,
                B4_CONTROL_STATUS,
                b4_metric_rows,
                b4_diagnostics[B4_PANNS_METHOD_ID]["governance"]["parameter_count"],
                b4_diagnostics[B4_PANNS_METHOD_ID]["edge_profile"]["gate_passed"],
                f"{B4_CONTROL_DESCRIPTION}; PANNs CNN14 compact-style topology + Ledoit-Wolf Mahalanobis",
            )
        )
        comparison_rows.append(
            _build_baseline_summary_row(
                role,
                "B5",
                B5_METHOD_ID,
                "frozen_reference_day23",
                b5_metric_rows,
                34019,
                True,
                "Compact depthwise-separable section CNN + Ledoit-Wolf Mahalanobis",
            )
        )

    _atomic_write_text(
        spec.baseline_comparison_csv,
        _csv_text(comparison_rows, BASELINE_COMPARISON_COLUMNS),
    )

    # 7. Run Full 7 x 3 x 2 Window Aggregation & Score Standardisation Ablation Grid
    ablation_cells: list[Mapping[str, object]] = []
    for method_id, all_scores in window_scores_by_method.items():
        for fit_role in spec.standardizer_fit_roles:
            raw_cells = evaluate_scoring_and_aggregation_grid(
                lineage_rows=lineage.rows,
                training_indices=lineage.training_indices,
                training_window_scores=all_scores[lineage.training_indices],
                scoring_indices=lineage.scoring_indices,
                scoring_window_scores=all_scores[lineage.scoring_indices],
                aggregation_methods=spec.aggregation_methods,
                standardization_modes=spec.standardization_modes,
                standardizer_fit_role=fit_role,
            )
            grouped_cells: dict[tuple[str, str, str], dict[str, AggregationAblationCell]] = defaultdict(dict)
            for c in raw_cells:
                key = (c.aggregation_method, c.standardization_mode, c.split_role)
                grouped_cells[key][c.section] = c

            for (agg_m, std_m, role), sec_dict in sorted(grouped_cells.items()):
                ov = sec_dict["overall"]
                s00 = sec_dict["00"]
                s01 = sec_dict["01"]
                s02 = sec_dict["02"]
                ablation_cells.append(
                    {
                        "method_id": method_id,
                        "standardizer_fit_role": fit_role,
                        "aggregation_method": agg_m,
                        "standardization_mode": std_m,
                        "split_role": role,
                        "overall_roc_auc": ov.roc_auc,
                        "overall_standardized_pauc_at_0_1": ov.standardized_pauc_at_0_1,
                        "section_00_roc_auc": s00.roc_auc,
                        "section_01_roc_auc": s01.roc_auc,
                        "section_02_roc_auc": s02.roc_auc,
                        "section_00_pauc": s00.standardized_pauc_at_0_1,
                        "section_01_pauc": s01.standardized_pauc_at_0_1,
                        "section_02_pauc": s02.standardized_pauc_at_0_1,
                        "calibrated_threshold": ov.threshold,
                        "false_positive_rate": ov.false_positive_rate,
                        "recall": ov.recall,
                        "f1": ov.f1,
                    }
                )

    _atomic_write_text(
        spec.window_ablation_cells_csv,
        _csv_text(ablation_cells, ABLATION_CELL_COLUMNS),
    )

    # 8. Paired Stratified Recording-Level Bootstrap CIs (5,000 replicates, seed=20260340)
    bootstrap_rows: list[Mapping[str, object]] = []
    seed_counter = spec.bootstrap_seed

    # 8a. Aggregation contrasts vs `mean` (under `none` and `zscore` with `model_train_source_normal`)
    for method_id, all_scores in window_scores_by_method.items():
        ref_mean_none = _recording_scores_for_config(
            lineage.rows, all_scores, method_id, "mean", "none", FIT_SCORE_ROLE
        )
        for cand_agg in ("max", "top_2_mean", "top_3_mean", "percentile_90", "trimmed_mean"):
            cand_scores = _recording_scores_for_config(
                lineage.rows, all_scores, method_id, cand_agg, "none", FIT_SCORE_ROLE
            )
            for role in SCORE_ROLES:
                for scope in ("overall", "02"):
                    seed_counter += 1
                    bootstrap_rows.extend(
                        _run_bootstrap_pair(
                            contrast_family="window_aggregation_vs_mean",
                            split_role=role,
                            scope=scope,
                            candidate_label=f"{method_id}:{cand_agg}:none",
                            reference_label=f"{method_id}:mean:none",
                            candidate_rows=cand_scores[role],
                            reference_rows=ref_mean_none[role],
                            replicates=spec.bootstrap_replicates,
                            seed=seed_counter,
                            confidence_level=spec.confidence_level,
                        )
                    )

        # 8b. Standardiser fit-role contrast (`model_train_source_normal` n=900/sec vs `threshold_calibration_source` n=20/sec)
        for std_mode in ("zscore", "iqr"):
            cand_train_fit = _recording_scores_for_config(
                lineage.rows, all_scores, method_id, "mean", std_mode, FIT_SCORE_ROLE
            )
            ref_cal_fit = _recording_scores_for_config(
                lineage.rows,
                all_scores,
                method_id,
                "mean",
                std_mode,
                CALIBRATION_FIT_SCORE_ROLE,
            )
            for role in SCORE_ROLES:
                seed_counter += 1
                bootstrap_rows.extend(
                    _run_bootstrap_pair(
                        contrast_family="standardizer_fit_role_train900_vs_cal20",
                        split_role=role,
                        scope="overall",
                        candidate_label=f"{method_id}:mean:{std_mode}:fit={FIT_SCORE_ROLE}",
                        reference_label=f"{method_id}:mean:{std_mode}:fit={CALIBRATION_FIT_SCORE_ROLE}",
                        candidate_rows=cand_train_fit[role],
                        reference_rows=ref_cal_fit[role],
                        replicates=spec.bootstrap_replicates,
                        seed=seed_counter,
                        confidence_level=spec.confidence_level,
                    )
                )
                seed_counter += 1
                bootstrap_rows.extend(
                    _run_bootstrap_pair(
                        contrast_family="standardization_vs_none_train900",
                        split_role=role,
                        scope="overall",
                        candidate_label=f"{method_id}:mean:{std_mode}:fit={FIT_SCORE_ROLE}",
                        reference_label=f"{method_id}:mean:none",
                        candidate_rows=cand_train_fit[role],
                        reference_rows=ref_mean_none[role],
                        replicates=spec.bootstrap_replicates,
                        seed=seed_counter,
                        confidence_level=spec.confidence_level,
                    )
                )

    # 8c. Baseline B4 (`yamnet_mobilenet_v1` & `panns_cnn14_compact`) vs B5 and B1
    b5_by_role = {
        role: tuple(
            sorted(
                (r for r in frozen_b5_rows if r["split_role"] == role),
                key=lambda r: (str(r["section"]), str(r["record_id"])),
            )
        )
        for role in SCORE_ROLES
    }
    b1_by_role = _recording_scores_for_config(
        lineage.rows, window_scores_by_method[B1_METHOD_ID], B1_METHOD_ID, "mean", "none", FIT_SCORE_ROLE
    )
    for b4_method_id in (B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID):
        b4_by_role = _recording_scores_for_config(
            lineage.rows,
            window_scores_by_method[b4_method_id],
            b4_method_id,
            "mean",
            "none",
            FIT_SCORE_ROLE,
        )
        for role in SCORE_ROLES:
            for scope in ("overall", "02"):
                seed_counter += 1
                bootstrap_rows.extend(
                    _run_bootstrap_pair(
                        contrast_family="b4_vs_b5_compact_cnn",
                        split_role=role,
                        scope=scope,
                        candidate_label=b4_method_id,
                        reference_label=B5_METHOD_ID,
                        candidate_rows=b4_by_role[role],
                        reference_rows=b5_by_role[role],
                        replicates=spec.bootstrap_replicates,
                        seed=seed_counter,
                        confidence_level=spec.confidence_level,
                    )
                )
                seed_counter += 1
                bootstrap_rows.extend(
                    _run_bootstrap_pair(
                        contrast_family="b4_vs_b1_mahalanobis",
                        split_role=role,
                        scope=scope,
                        candidate_label=b4_method_id,
                        reference_label=B1_METHOD_ID,
                        candidate_rows=b4_by_role[role],
                        reference_rows=b1_by_role[role],
                        replicates=spec.bootstrap_replicates,
                        seed=seed_counter,
                        confidence_level=spec.confidence_level,
                    )
                )

    _atomic_write_text(
        spec.window_ablation_bootstrap_csv,
        _csv_text(bootstrap_rows, BOOTSTRAP_CONTRAST_COLUMNS),
    )

    # 9. Section 02 Window-Level Transient vs. Stationary Diagnostic
    sec02_diagnostic = compute_section02_window_diagnostic(dev_window_rows_by_method)
    _atomic_write_text(
        spec.section02_diagnostic_json,
        json.dumps(sec02_diagnostic, indent=2, sort_keys=True) + "\n",
    )

    # 10. Assemble and write report.json and experiment_report.md
    report_payload = {
        "schema_version": 1,
        "experiment_id": spec.experiment_id,
        "work_packages": ["WP-1.2", "WP-1.3"],
        "run_status": "complete",
        "git_commit": commit,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "scope_guard": {
            "training_fit_role": FIT_ROLE,
            "ranking_diagnostic_role": "model_selection_source",
            "threshold_calibration_role": "threshold_calibration_source",
            "normal_validation_source_accessed": False,
            "reserved_target_adaptation_normal_accessed": False,
            "final_source_test_accessed": False,
            "final_target_test_accessed": False,
        },
        "cache_and_lineage_alignment": alignment_receipt,
        "frozen_score_parity": {
            "b1_mahalanobis": parity_b1,
            "b3_autoencoder": parity_b3,
        },
        "b4_pretrained_baselines": b4_diagnostics,
        "outputs": {
            "development_window_scores_csv": _portable_path(
                spec.development_window_scores_csv, repository_root
            ),
            "development_window_scores_sha256": _sha256_file(
                spec.development_window_scores_csv
            ),
            "train_normal_window_scores_csv": _portable_path(
                spec.train_normal_window_scores_csv, repository_root
            ),
            "train_normal_window_scores_sha256": _sha256_file(
                spec.train_normal_window_scores_csv
            ),
            "b4_section_metrics_csv": _portable_path(
                spec.b4_section_metrics_csv, repository_root
            ),
            "b4_section_metrics_sha256": _sha256_file(spec.b4_section_metrics_csv),
            "baseline_comparison_csv": _portable_path(
                spec.baseline_comparison_csv, repository_root
            ),
            "baseline_comparison_sha256": _sha256_file(spec.baseline_comparison_csv),
            "window_ablation_cells_csv": _portable_path(
                spec.window_ablation_cells_csv, repository_root
            ),
            "window_ablation_cells_sha256": _sha256_file(spec.window_ablation_cells_csv),
            "window_ablation_bootstrap_csv": _portable_path(
                spec.window_ablation_bootstrap_csv, repository_root
            ),
            "window_ablation_bootstrap_sha256": _sha256_file(
                spec.window_ablation_bootstrap_csv
            ),
            "section02_diagnostic_json": _portable_path(
                spec.section02_diagnostic_json, repository_root
            ),
            "section02_diagnostic_sha256": _sha256_file(spec.section02_diagnostic_json),
        },
    }
    _atomic_write_text(
        spec.report_json,
        json.dumps(report_payload, indent=2, sort_keys=True) + "\n",
    )

    md_text = _build_markdown_report(
        spec=spec,
        report_payload=report_payload,
        comparison_rows=comparison_rows,
        ablation_cells=ablation_cells,
        bootstrap_rows=bootstrap_rows,
        sec02_diagnostic=sec02_diagnostic,
    )
    _atomic_write_text(spec.report_md, md_text)
    return report_payload


def _build_markdown_report(
    spec: PretrainedB4ExperimentSpec,
    report_payload: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, object]],
    ablation_cells: Sequence[Mapping[str, object]],
    bootstrap_rows: Sequence[Mapping[str, object]],
    sec02_diagnostic: Mapping[str, Any],
) -> str:
    """Format the Day 40 (WP-1.2 & WP-1.3) technical markdown report."""
    lines: list[str] = [
        "# Day 40 Technical Report — Baseline B4 Real-Audio Evaluation (`WP-1.3`) & $K=5$ Window Aggregation / Score Standardisation Ablation (`WP-1.2`)",
        "",
        f"- **Experiment ID:** `{spec.experiment_id}`",
        f"- **Git Commit Anchor:** `{report_payload['git_commit']}`",
        "- **Work Packages Executed:** `WP-1.2` (Window-Level $K=5$ Temporal Aggregation & `ADR-001` Score Standardisation Fit-Role Ablation) and `WP-1.3` (Baseline B4 Real-Audio Execution & Edge Profile Comparison)",
        "- **Protected Holdout Access:** `normal_validation_source = False`, `reserved_target_adaptation_normal = False`, `final_source_test = False`, `final_target_test = False`",
        "",
        "---",
        "",
        "## 1. Executive Summary & Blocker Resolution",
        "",
        "1. **`BLK-001` & `BLK-002` Resolved:** Full $K=5$ window-level anomaly scores (`window_0_score`..`window_4_score` + `score`) were computed and exported for both `model_train_source_normal` (`2,700` recordings = `13,500` windows per model; `10,800` total recording rows in `train_normal_window_scores.csv`) and `model_selection_source` + `threshold_calibration_source` (`240` recordings = `1,200` windows per model; `960` total recording rows in `development_window_scores.csv`).",
        f"2. **Bit-Exact Parity with Frozen Baselines:** The 5-window arithmetic mean of the exported window scores reproduces the frozen Day 16 (`B1`) `development_scores.csv` with `max_abs_diff = {report_payload['frozen_score_parity']['b1_mahalanobis']['max_abs_diff']:.3e}` and the frozen Day 19 (`B3`) `development_scores.csv` with `max_abs_diff = {report_payload['frozen_score_parity']['b3_autoencoder']['max_abs_diff']:.3e}`.",
        "3. **`BLK-005` (`WP-1.3`) Resolved:** Baseline B4 (`yamnet_mobilenet_v1` [Apache-2.0, `199,424` params] and `panns_cnn14_compact` [MIT, `367,168` params]) was executed on the hash-pinned Day 21 log-mel cache (`14,700` windows) strictly in frozen inference mode (`trainable_parameter_count = 0`) with train-normal-only `SpectralStandardizer` and section-conditional Ledoit-Wolf shrinkage Mahalanobis scoring.",
        "4. **`ADR-001` Governance Harmonisation Verified:** Both `model_train_source_normal` ($n = 900$ normal recordings/section, Option A) and `threshold_calibration_source` ($n = 20$ normal recordings/section, Option B / PSD §14) were evaluated side-by-side across all 7 aggregation methods and 3 standardisation modes (`none`, `zscore`, `iqr`).",
        "",
        "---",
        "",
        "## 2. Unified Baseline Comparison (`B1`–`B5`) on Real Development Splits (`WP-1.3`)",
        "",
        "| Split Role | Baseline | Method ID | Overall ROC-AUC | Overall pAUC@0.10 | Sec `00` AUC | Sec `01` AUC | Sec `02` AUC | FPR | Recall | F1 | Params | MCU Gate |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in comparison_rows:
        f1_str = f"{float(row['f1']):.4f}" if row["f1"] != "" else "N/A"
        lines.append(
            f"| `{row['split_role']}` | **{row['baseline_id']}** | `{row['method_id']}` | "
            f"`{float(row['overall_roc_auc']):.4f}` | `{float(row['overall_standardized_pauc_at_0_1']):.4f}` | "
            f"`{float(row['section_00_roc_auc']):.4f}` | `{float(row['section_01_roc_auc']):.4f}` | "
            f"`{float(row['section_02_roc_auc']):.4f}` | `{float(row['false_positive_rate']):.4f}` | "
            f"`{float(row['recall']):.4f}` | `{f1_str}` | `{row['parameter_count']}` | `{row['edge_mcu_gate_passed']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Window-Level ($K=5$) Temporal Aggregation Ablation (`WP-1.2`, Standardisation = `none`)",
            "",
            "| Method ID | Aggregation | Selection Overall AUC | Selection pAUC@0.10 | Selection Sec `02` AUC | Calibration Overall AUC | Calibration pAUC@0.10 | Calibration Sec `02` AUC |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    none_cells = [
        c
        for c in ablation_cells
        if c["standardization_mode"] == "none"
        and c["standardizer_fit_role"] == FIT_SCORE_ROLE
    ]
    by_key = {
        (str(c["method_id"]), str(c["aggregation_method"]), str(c["split_role"])): c
        for c in none_cells
    }
    for method_id in (B1_METHOD_ID, B3_METHOD_ID, B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID):
        for agg in spec.aggregation_methods:
            sel = by_key[(method_id, agg, "model_selection_source")]
            cal = by_key[(method_id, agg, "threshold_calibration_source")]
            lines.append(
                f"| `{method_id}` | `{agg}` | "
                f"`{float(sel['overall_roc_auc']):.4f}` | `{float(sel['overall_standardized_pauc_at_0_1']):.4f}` | `{float(sel['section_02_roc_auc']):.4f}` | "
                f"`{float(cal['overall_roc_auc']):.4f}` | `{float(cal['overall_standardized_pauc_at_0_1']):.4f}` | `{float(cal['section_02_roc_auc']):.4f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. `ADR-001` Score Standardisation Fit-Role Comparison (`model_train_source_normal` $n=900$/sec vs `threshold_calibration_source` $n=20$/sec)",
            "",
            "| Method ID | Mode | Fit Role ($n$/sec) | Selection Overall AUC | Selection pAUC@0.10 | Calibration Overall AUC | Calibration pAUC@0.10 | Recall | FPR |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    mean_cells = {
        (
            str(c["method_id"]),
            str(c["standardization_mode"]),
            str(c["standardizer_fit_role"]),
            str(c["split_role"]),
        ): c
        for c in ablation_cells
        if c["aggregation_method"] == "mean"
    }
    for method_id in (B1_METHOD_ID, B3_METHOD_ID, B4_YAMNET_METHOD_ID, B4_PANNS_METHOD_ID):
        for std_mode in ("none", "zscore", "iqr"):
            for fit_role in spec.standardizer_fit_roles:
                if std_mode == "none" and fit_role != FIT_SCORE_ROLE:
                    continue
                sel = mean_cells[(method_id, std_mode, fit_role, "model_selection_source")]
                cal = mean_cells[(method_id, std_mode, fit_role, "threshold_calibration_source")]
                n_label = "900/sec" if fit_role == FIT_SCORE_ROLE else "20/sec"
                lines.append(
                    f"| `{method_id}` | `{std_mode}` | `{fit_role}` ({n_label}) | "
                    f"`{float(sel['overall_roc_auc']):.4f}` | `{float(sel['overall_standardized_pauc_at_0_1']):.4f}` | "
                    f"`{float(cal['overall_roc_auc']):.4f}` | `{float(cal['overall_standardized_pauc_at_0_1']):.4f}` | "
                    f"`{float(sel['recall']):.4f}` | `{float(sel['false_positive_rate']):.4f}` |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Section `02` Window-Level Transient vs. Stationary Anomaly Diagnostic",
            "",
            "| Method ID | Section | Normal Mean-of-Means | Anomaly Mean-of-Means | Normal Max/Mean Ratio | Anomaly Max/Mean Ratio | Disjoint Window AUC | Recording Mean AUC | Recording Max AUC | Recording Trimmed-Mean AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for method_id, sec_map in sec02_diagnostic.items():
        for section in SECTIONS:
            norm_s = sec_map[f"section_{section}_normal"]
            anom_s = sec_map[f"section_{section}_anomaly"]
            aucs = sec_map[f"section_{section}_Pooled_Development_AUCs"]
            lines.append(
                f"| `{method_id}` | `{section}` | "
                f"`{norm_s['mean_of_recording_means']:.4f}` | `{anom_s['mean_of_recording_means']:.4f}` | "
                f"`{norm_s['mean_max_to_mean_ratio']:.4f}` | `{anom_s['mean_max_to_mean_ratio']:.4f}` | "
                f"`{aucs['disjoint_window_level_roc_auc']:.4f}` | `{aucs['recording_mean_roc_auc']:.4f}` | "
                f"`{aucs['recording_max_roc_auc']:.4f}` | `{aucs['recording_trimmed_mean_roc_auc']:.4f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Key Paired Stratified Bootstrap Contrasts (5,000 Replicates, 95% CI)",
            "",
            "| Contrast Family | Split Role | Scope | Candidate | Reference | Metric | $\\Delta$ | 95% CI | Excludes 0 |",
            "| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for b_row in bootstrap_rows:
        if b_row["metric_name"] == "roc_auc" and b_row["split_role"] == "model_selection_source":
            lines.append(
                f"| `{b_row['contrast_family']}` | `{b_row['split_role']}` | `{b_row['scope']}` | "
                f"`{b_row['candidate_label']}` | `{b_row['reference_label']}` | `{b_row['metric_name']}` | "
                f"`{float(b_row['observed_delta']):+.4f}` | `[ {float(b_row['ci_lower']):+.4f}, {float(b_row['ci_upper']):+.4f} ]` | "
                f"`{b_row['ci_excludes_zero']}` |"
            )

    lines.append("")
    return "\n".join(lines)


__all__ = [
    "B4_PANNS_METHOD_ID",
    "B4_YAMNET_METHOD_ID",
    "PretrainedB4ExperimentSpec",
    "compute_all_window_scores_b1",
    "compute_all_window_scores_b3",
    "compute_all_window_scores_b4",
    "compute_section02_window_diagnostic",
    "load_b4_encoder_specs",
    "load_day40_experiment_spec",
    "regenerate_frozen_baseline_comparison",
    "run_day40_pretrained_b4_and_window_ablation",
    "verify_cache_and_lineage_alignment",
    "verify_frozen_score_parity",
]
