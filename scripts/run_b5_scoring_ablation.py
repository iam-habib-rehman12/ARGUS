"""Pre-registered B5 K=5 temporal-aggregation and standardisation ablation.

Reads the verified window-score exports and evaluates the nominal 3 (standardisation)
x 5 (aggregation) x 2 (fit role) grid. Because `none` has no fit role, each group
yields 25 distinct cells (5 `none` + 10 `zscore` + 10 `iqr`) rather than 30.

Outputs:
- metrics_by_seed.csv
- summary.csv
- bootstrap.csv (top candidates vs mean+none on the clean condition)
- decision.json
- experiment_report.md
- provenance.json

No training, no protected-role access, no modification of frozen artifacts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import tomllib

import numpy as np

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
    fit_section_score_standardizer,
    standardize_scores,
)
from argus.evaluation.temporal_aggregation import reduce_window_scores


WINDOW_COLUMNS = tuple(f"window_{index}_score" for index in range(5))
SECTIONS = ("00", "01", "02")
SCORE_ROLES = ("model_selection_source", "threshold_calibration_source")

METRIC_COLUMNS = (
    "seed",
    "arm_id",
    "evaluation_condition",
    "aggregation_method",
    "standardization_mode",
    "standardizer_fit_role",
    "split_role",
    "section",
    "normal_count",
    "anomaly_count",
    "roc_auc",
    "raw_pauc_at_0_1",
    "standardized_pauc_at_0_1",
    "threshold",
    "false_positive_rate",
    "recall",
    "precision",
    "f1",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
)

SUMMARY_COLUMNS = (
    "evaluation_condition",
    "arm_id",
    "aggregation_method",
    "standardization_mode",
    "standardizer_fit_role",
    "n_seeds",
    "mean_selection_roc_auc",
    "sd_selection_roc_auc",
    "mean_selection_pauc",
    "mean_selection_f1",
    "mean_selection_fpr",
    "mean_calibration_roc_auc",
    "mean_calibration_f1",
    "mean_calibration_fpr",
    "delta_selection_roc_auc_vs_baseline",
)

BOOTSTRAP_COLUMNS = (
    "seed",
    "arm_id",
    "evaluation_condition",
    "candidate_label",
    "reference_label",
    "split_role",
    "metric_name",
    "candidate_point_estimate",
    "reference_point_estimate",
    "observed_delta",
    "ci_lower",
    "ci_upper",
    "ci_excludes_zero",
    "replicates",
    "bootstrap_seed",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_csv(path: Path) -> tuple[dict[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return tuple(csv.DictReader(stream))


def _csv_text(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> str:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return stream.getvalue()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def _aggregate(rows: Sequence[Mapping[str, str]], method: str) -> list[dict[str, Any]]:
    """Reduce each recording's five exported window scores with `method`."""
    aggregated: list[dict[str, Any]] = []
    for row in rows:
        values = [float(row[column]) for column in WINDOW_COLUMNS]
        aggregated.append(
            {
                **row,
                "label": int(row["label"]),
                "score": float(reduce_window_scores(values, method)),
            }
        )
    return aggregated


def _fit_pool(records: Sequence[Mapping[str, Any]], fit_role: str) -> list[Mapping[str, Any]]:
    if fit_role == FIT_SCORE_ROLE:
        pool = [record for record in records if record["split_role"] == FIT_SCORE_ROLE]
    elif fit_role == CALIBRATION_FIT_SCORE_ROLE:
        pool = [
            record
            for record in records
            if record["split_role"] == CALIBRATION_FIT_SCORE_ROLE and int(record["label"]) == 0
        ]
    else:
        raise ValueError(f"Unsupported fit role {fit_role!r}")
    if not pool:
        raise ValueError(f"Empty standardizer fit pool for {fit_role!r}")
    return pool


def _threshold(records: Sequence[Mapping[str, Any]], max_fpr: float) -> float:
    calibration_normals = [
        record
        for record in records
        if record["split_role"] == "threshold_calibration_source" and int(record["label"]) == 0
    ]
    score_records = [
        ScoreRecord(
            record_id=str(record["record_id"]),
            fixture_partition="threshold_calibration",
            domain=str(record["domain"]),
            section=str(record["section"]),
            condition_label=str(record["condition_label"]),
            label=0,
            score=float(record["score"]),
            data_role="threshold_calibration_source",
        )
        for record in calibration_normals
    ]
    if len(score_records) != 60:
        raise ValueError(f"Threshold fit requires 60 calibration normals, got {len(score_records)}")
    return float(fit_conservative_normal_threshold(score_records, max_fpr)["threshold"])


def _metric_rows(
    records: Sequence[Mapping[str, Any]],
    threshold: float,
    *,
    max_fpr: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section in ("overall", *SECTIONS):
        group = records if section == "overall" else [r for r in records if r["section"] == section]
        labels = [int(r["label"]) for r in group]
        scores = [float(r["score"]) for r in group]
        pauc = partial_roc_auc_binary(labels, scores, max_fpr)
        fixed = threshold_metrics_binary(labels, scores, threshold)
        confusion = fixed["confusion_matrix"]
        rows.append(
            {
                "section": section,
                "normal_count": sum(label == 0 for label in labels),
                "anomaly_count": sum(label == 1 for label in labels),
                "roc_auc": roc_auc_binary(labels, scores),
                "raw_pauc_at_0_1": float(pauc["raw_area"]),
                "standardized_pauc_at_0_1": float(pauc["standardized_area"]),
                "threshold": threshold,
                "false_positive_rate": fixed["false_positive_rate"],
                "recall": fixed["recall"],
                "precision": fixed["precision"],
                "f1": fixed["f1"],
                "true_negative": confusion["true_negative"],
                "false_positive": confusion["false_positive"],
                "false_negative": confusion["false_negative"],
                "true_positive": confusion["true_positive"],
            }
        )
    return rows


def _sorted_for_bootstrap(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(records, key=lambda record: (str(record["section"]), str(record["record_id"])))


def _decision(
    metric_rows: Sequence[Mapping[str, Any]],
    decision_groups: Sequence[Mapping[str, Any]],
    *,
    maximum_fpr: float = 0.10,
) -> Mapping[str, Any]:
    required_seeds = ("22082026", "22082027", "22082028")
    if not np.isfinite(maximum_fpr) or maximum_fpr < 0.0:
        raise ValueError("Decision FPR limit must be finite and non-negative")
    fpr_limit = min(maximum_fpr, 0.10)
    full_grid: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        if row["split_role"] != "model_selection_source" or row["section"] != "overall":
            continue
        candidate = f"{row['aggregation_method']}:{row['standardization_mode']}:{row['standardizer_fit_role']}"
        full_grid[(str(row["arm_id"]), str(row["evaluation_condition"]), candidate)].append(row)

    by_candidate: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in decision_groups:
        key = (str(row["arm_id"]), str(row["evaluation_condition"]), str(row["candidate"]))
        by_candidate[key].append(row)

    passing: list[dict[str, Any]] = []
    for (arm, condition, candidate), intervals in sorted(by_candidate.items()):
        if candidate == "mean:none:none":
            continue
        candidates = full_grid.get((arm, condition, candidate), [])
        baselines = full_grid.get((arm, condition, "mean:none:none"), [])
        if not all(
            len(rows) == len(required_seeds)
            and {str(row["seed"]) for row in rows} == set(required_seeds)
            for rows in (candidates, baselines, intervals)
        ):
            continue
        candidate_by_seed = {str(row["seed"]): row for row in candidates}
        baseline_by_seed = {str(row["seed"]): row for row in baselines}
        interval_by_seed = {str(row["seed"]): row for row in intervals}
        try:
            full_values = np.asarray([
                [
                    float(candidate_by_seed[seed]["roc_auc"]),
                    float(baseline_by_seed[seed]["roc_auc"]),
                    float(candidate_by_seed[seed]["false_positive_rate"]),
                ]
                for seed in required_seeds
            ], dtype=np.float64)
            interval_values = np.asarray([
                [
                    float(interval_by_seed[seed]["candidate_selection_roc_auc"]),
                    float(interval_by_seed[seed]["baseline_selection_roc_auc"]),
                    float(interval_by_seed[seed]["candidate_selection_fpr"]),
                    float(interval_by_seed[seed]["roc_auc_ci_lower"]),
                    float(interval_by_seed[seed]["roc_auc_ci_upper"]),
                ]
                for seed in required_seeds
            ], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(full_values).all() or not np.isfinite(interval_values).all():
            continue
        if not np.array_equal(full_values, interval_values[:, :3]):
            continue
        if np.any(interval_values[:, 3] > interval_values[:, 4]):
            continue
        mean_delta = float(np.mean(full_values[:, 0] - full_values[:, 1]))
        ci_positive = int(np.count_nonzero(interval_values[:, 3] > 0.0))
        fpr_ok = bool(np.all((full_values[:, 2] >= 0.0) & (full_values[:, 2] <= fpr_limit)))
        if np.isfinite(mean_delta) and mean_delta > 0.0 and ci_positive >= 2 and fpr_ok:
            passing.append({
                "candidate": candidate,
                "arm_id": arm,
                "evaluation_condition": condition,
                "standardizer_fit_role": str(candidates[0]["standardizer_fit_role"]),
                "mean_delta": mean_delta,
                "seeds": list(required_seeds),
            })
    passing.sort(key=lambda item: item["mean_delta"], reverse=True)
    return {
        "selected_rule": "mean:none",
        "baseline_rule": "mean:none",
        "passing_candidates": list(dict.fromkeys(item["candidate"] for item in passing)),
        "passing_candidate_groups": passing,
        "criterion": (
            "Complete same-arm preregistered 3-seed full-grid evidence; mean ROC-AUC > baseline; "
            f">=2/3 distinct seeds with paired 95% CI lower > 0; selection FPR <= {fpr_limit:.2f} for all seeds; "
            "passing groups do not authorise replacing retained mean:none"
        ),
        "evidence": list(decision_groups),
    }


def run(config_path: Path, repository_root: Path) -> Mapping[str, Any]:
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    inputs = payload["inputs"]
    ablation = payload["ablation"]
    bootstrap_cfg = payload["bootstrap"]
    decision_cfg = payload["decision"]
    output_cfg = payload["output"]
    output_paths = {
        key: repository_root / value
        for key, value in output_cfg.items()
        if key != "output_directory"
    }

    dev_path = repository_root / inputs["development_window_scores_csv"]
    train_path = repository_root / inputs["train_normal_window_scores_csv"]
    dev_rows = _load_csv(dev_path)
    train_rows = _load_csv(train_path)
    if len(dev_rows) != 7200 or len(train_rows) != 16200:
        raise ValueError(f"Unexpected input sizes: dev={len(dev_rows)}, train={len(train_rows)}")

    seeds = sorted({row["seed"] for row in dev_rows})
    arms = sorted({row["arm_id"] for row in dev_rows})
    conditions = [str(value) for value in ablation["conditions"]]
    aggregations = [str(value) for value in ablation["aggregation_methods"]]
    modes = [str(value) for value in ablation["standardization_modes"]]
    fit_roles = [str(value) for value in ablation["standardizer_fit_roles"]]
    max_fpr = float(ablation["maximum_normal_false_positive_rate"])

    dev_by_group: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in dev_rows:
        dev_by_group[(row["seed"], row["arm_id"], row["evaluation_condition"])].append(row)
    train_by_group: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in train_rows:
        train_by_group[(row["seed"], row["arm_id"])].append(row)

    metric_rows: list[dict[str, Any]] = []
    selection_cache: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}

    for seed in seeds:
        for arm in arms:
            train_agg_cache: dict[str, list[dict[str, Any]]] = {}
            for condition in conditions:
                dev_raw = dev_by_group[(seed, arm, condition)]
                if len(dev_raw) != 240:
                    raise ValueError(f"Expected 240 dev rows for {seed}/{arm}/{condition}")

                for aggregation in aggregations:
                    if aggregation not in train_agg_cache:
                        train_agg_cache[aggregation] = _aggregate(train_by_group[(seed, arm)], aggregation)
                    train_agg = train_agg_cache[aggregation]
                    dev_agg = _aggregate(dev_raw, aggregation)

                    variants: list[tuple[str, str, Sequence[Mapping[str, Any]]]] = []
                    if "none" in modes:
                        variants.append(("none", "none", dev_agg))
                    for mode in modes:
                        if mode == "none":
                            continue
                        for fit_role in fit_roles:
                            pool_source = train_agg if fit_role == FIT_SCORE_ROLE else dev_agg
                            standardizer = fit_section_score_standardizer(
                                _fit_pool(pool_source, fit_role),
                                method=mode,
                                fit_role=fit_role,
                            )
                            variants.append((mode, fit_role, standardize_scores(dev_agg, standardizer)))

                    for mode_label, fit_role, records in variants:
                        threshold = _threshold(records, max_fpr)
                        for role in SCORE_ROLES:
                            role_records = [r for r in records if r["split_role"] == role]
                            for metric_row in _metric_rows(role_records, threshold, max_fpr=max_fpr):
                                metric_rows.append(
                                    {
                                        "seed": seed,
                                        "arm_id": arm,
                                        "evaluation_condition": condition,
                                        "aggregation_method": aggregation,
                                        "standardization_mode": mode_label,
                                        "standardizer_fit_role": fit_role,
                                        "split_role": role,
                                        **metric_row,
                                    }
                                )
                        selection_cache[(seed, arm, condition, aggregation, mode_label, fit_role)] = [
                            r for r in records if r["split_role"] == "model_selection_source"
                        ]

    _write(output_paths["metrics_by_seed_csv"], _csv_text(metric_rows, METRIC_COLUMNS))

    # Summary across seeds.
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        if row["section"] != "overall":
            continue
        key = (
            row["arm_id"],
            row["evaluation_condition"],
            row["aggregation_method"],
            row["standardization_mode"],
            row["standardizer_fit_role"],
        )
        grouped[key].append(row)

    baseline_by_arm: dict[str, float] = {}
    for arm in arms:
        baseline_key = (
            arm,
            "clean",
            str(decision_cfg["baseline_aggregation"]),
            str(decision_cfg["baseline_standardization"]),
            "none",
        )
        baseline_selection = [
            row
            for row in grouped.get(baseline_key, [])
            if row["split_role"] == "model_selection_source"
        ]
        if len(baseline_selection) != len(seeds):
            raise ValueError(f"Baseline must have one row per seed for arm {arm}")
        baseline_by_arm[arm] = float(np.mean([row["roc_auc"] for row in baseline_selection]))

    summary_rows: list[dict[str, Any]] = []
    for (arm, condition, aggregation, mode, fit_role), rows in sorted(grouped.items()):
        selection = [r for r in rows if r["split_role"] == "model_selection_source"]
        calibration = [r for r in rows if r["split_role"] == "threshold_calibration_source"]
        selection_auc = [float(r["roc_auc"]) for r in selection]
        summary_rows.append(
            {
                "evaluation_condition": condition,
                "arm_id": arm,
                "aggregation_method": aggregation,
                "standardization_mode": mode,
                "standardizer_fit_role": fit_role,
                "n_seeds": len(selection),
                "mean_selection_roc_auc": float(np.mean(selection_auc)),
                "sd_selection_roc_auc": float(np.std(selection_auc, ddof=1)) if len(selection_auc) > 1 else 0.0,
                "mean_selection_pauc": float(np.mean([r["standardized_pauc_at_0_1"] for r in selection])),
                "mean_selection_f1": float(np.mean([r["f1"] for r in selection])),
                "mean_selection_fpr": float(np.mean([r["false_positive_rate"] for r in selection])),
                "mean_calibration_roc_auc": float(np.mean([r["roc_auc"] for r in calibration])),
                "mean_calibration_f1": float(np.mean([r["f1"] for r in calibration])),
                "mean_calibration_fpr": float(np.mean([r["false_positive_rate"] for r in calibration])),
                "delta_selection_roc_auc_vs_baseline": float(np.mean(selection_auc) - baseline_by_arm[arm]),
            }
        )
    _write(output_paths["summary_csv"], _csv_text(summary_rows, SUMMARY_COLUMNS))

    # Bootstrap the top candidates on the clean condition.
    bootstrap_rows: list[dict[str, Any]] = []
    decision_groups: list[dict[str, Any]] = []
    bootstrap_condition = str(bootstrap_cfg["condition"])
    top_n = int(bootstrap_cfg["top_candidates_per_group"])
    replicates = int(bootstrap_cfg["replicates"])
    bootstrap_seed = int(bootstrap_cfg["seed"])

    for seed in seeds:
        for arm in arms:
            clean_rows = [
                row
                for row in metric_rows
                if row["seed"] == seed
                and row["arm_id"] == arm
                and row["evaluation_condition"] == bootstrap_condition
                and row["split_role"] == "model_selection_source"
                and row["section"] == "overall"
            ]
            baseline = next(
                row
                for row in clean_rows
                if row["aggregation_method"] == "mean" and row["standardization_mode"] == "none"
            )
            ranked = sorted(clean_rows, key=lambda row: float(row["roc_auc"]), reverse=True)
            top = [row for row in ranked if row is not baseline][:top_n]

            baseline_records = _sorted_for_bootstrap(
                selection_cache[(seed, arm, bootstrap_condition, "mean", "none", "none")]
            )
            labels = [int(r["label"]) for r in baseline_records]
            reference_scores = [float(r["score"]) for r in baseline_records]
            strata = [f"{r['section']}_{r['label']}" for r in baseline_records]

            for candidate in top:
                candidate_records = _sorted_for_bootstrap(
                    selection_cache[
                        (
                            seed,
                            arm,
                            bootstrap_condition,
                            candidate["aggregation_method"],
                            candidate["standardization_mode"],
                            candidate["standardizer_fit_role"],
                        )
                    ]
                )
                if [r["record_id"] for r in candidate_records] != [r["record_id"] for r in baseline_records]:
                    raise ValueError("Bootstrap record order mismatch")
                result = paired_stratified_bootstrap(
                    labels=labels,
                    candidate_scores=[float(r["score"]) for r in candidate_records],
                    reference_scores=reference_scores,
                    strata=strata,
                    replicates=replicates,
                    seed=bootstrap_seed,
                    confidence_level=float(bootstrap_cfg["confidence_level"]),
                    max_fpr=0.10,
                )
                for metric_name, metric in result.items():
                    ci_low = float(metric["delta_confidence_interval"]["lower"])
                    ci_high = float(metric["delta_confidence_interval"]["upper"])
                    bootstrap_rows.append(
                        {
                            "seed": seed,
                            "arm_id": arm,
                            "evaluation_condition": bootstrap_condition,
                            "candidate_label": f"{candidate['aggregation_method']}:{candidate['standardization_mode']}:{candidate['standardizer_fit_role']}",
                            "reference_label": "mean:none",
                            "split_role": "model_selection_source",
                            "metric_name": metric_name,
                            "candidate_point_estimate": float(metric["candidate_point_estimate"]),
                            "reference_point_estimate": float(metric["reference_point_estimate"]),
                            "observed_delta": float(metric["observed_delta"]),
                            "ci_lower": ci_low,
                            "ci_upper": ci_high,
                            "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
                            "replicates": replicates,
                            "bootstrap_seed": bootstrap_seed,
                        }
                    )
                decision_groups.append(
                    {
                        "seed": seed,
                        "arm_id": arm,
                        "evaluation_condition": bootstrap_condition,
                        "candidate": f"{candidate['aggregation_method']}:{candidate['standardization_mode']}:{candidate['standardizer_fit_role']}",
                        "candidate_selection_roc_auc": float(candidate["roc_auc"]),
                        "baseline_selection_roc_auc": float(baseline["roc_auc"]),
                        "candidate_selection_fpr": float(candidate["false_positive_rate"]),
                        "roc_auc_ci_lower": float(result["roc_auc"]["delta_confidence_interval"]["lower"]),
                        "roc_auc_ci_upper": float(result["roc_auc"]["delta_confidence_interval"]["upper"]),
                    }
                )

    _write(output_paths["bootstrap_csv"], _csv_text(bootstrap_rows, BOOTSTRAP_COLUMNS))

    # Decision rule.
    decision = _decision(
        metric_rows,
        decision_groups,
        maximum_fpr=float(decision_cfg["maximum_calibration_fpr"]),
    )
    _write(output_paths["decision_json"], json.dumps(decision, indent=2, sort_keys=True) + "\n")

    provenance = {
        "experiment_id": payload["experiment_id"],
        "config_path": config_path.as_posix(),
        "config_sha256": _sha256(config_path),
        "inputs": {
            "development_window_scores_csv": dev_path.as_posix(),
            "development_window_scores_csv_sha256": _sha256(dev_path),
            "train_normal_window_scores_csv": train_path.as_posix(),
            "train_normal_window_scores_csv_sha256": _sha256(train_path),
        },
        "cell_counts": {
            "metric_rows": len(metric_rows),
            "summary_rows": len(summary_rows),
            "bootstrap_rows": len(bootstrap_rows),
        },
        "roles_used": list(SCORE_ROLES) + [FIT_SCORE_ROLE],
        "protected_roles_accessed": False,
    }
    _write(output_paths["provenance_json"], json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    distinct_cells = len(summary_rows) // (len(arms) * len(conditions))
    report_lines = [
        "# B5 K=5 Temporal Aggregation and Standardisation Ablation",
        "",
        f"- Experiment: `{payload['experiment_id']}`",
        f"- Inputs: `{dev_path.as_posix()}`, `{train_path.as_posix()}`",
        f"- Metric rows: {len(metric_rows)}",
        f"- Distinct cells per group: {distinct_cells} (nominal 30; `none` is fit-role invariant, so 25 are distinct)",
        "",
        "## Decision",
        "",
        f"**Selected rule:** `{decision['selected_rule']}`",
        "",
        f"Criterion: {decision['criterion']}.",
        "",
        "**In-sample caveat:** when `standardizer_fit_role = threshold_calibration_source`, the same 60 calibration normals are used to fit the standardiser and the threshold. Those calibration metrics are in-sample diagnostics, not out-of-sample estimates. The unstandardised `none` rule and the train-normal fit do not have this issue.",
        "",
        "## Clean-condition summary (selection, overall, 3 seeds)",
        "",
        "| Arm | Aggregation | Standardisation | Fit role | Mean ROC-AUC | SD | Mean pAUC | Mean F1 | Mean FPR | Delta vs mean+none |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        if row["evaluation_condition"] != "clean":
            continue
        report_lines.append(
            "| {arm} | {agg} | {mode} | {fit} | {auc:.4f} | {sd:.4f} | {pauc:.4f} | {f1:.4f} | {fpr:.4f} | {delta:+.4f} |".format(
                arm=row["arm_id"],
                agg=row["aggregation_method"],
                mode=row["standardization_mode"],
                fit=row["standardizer_fit_role"],
                auc=row["mean_selection_roc_auc"],
                sd=row["sd_selection_roc_auc"],
                pauc=row["mean_selection_pauc"],
                f1=row["mean_selection_f1"],
                fpr=row["mean_selection_fpr"],
                delta=row["delta_selection_roc_auc_vs_baseline"],
            )
        )
    report_lines.extend(
        [
            "",
            "## Paired bootstrap (clean selection, top-3 candidates per group, 5,000 replicates)",
            "",
            "Top-3 candidates are ranked on the same selection split used for the CI. These intervals are therefore conditional on that ranking and are not multiplicity-corrected. The decision rule requires a candidate to beat the simplest rule with a CI excluding zero; it does not accept the best point estimate.",
            "",
            "| Seed | Arm | Candidate | Delta ROC-AUC | 95% CI | Excludes 0 |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in bootstrap_rows:
        if row["metric_name"] != "roc_auc":
            continue
        report_lines.append(
            f"| {row['seed']} | {row['arm_id']} | `{row['candidate_label']}` | "
            f"{float(row['observed_delta']):+.4f} | "
            f"[{float(row['ci_lower']):+.4f}, {float(row['ci_upper']):+.4f}] | "
            f"{row['ci_excludes_zero']} |"
        )

    report_lines.extend(
        [
            "",
            "## Section 02 (clean, per role, 3-seed mean)",
            "",
            "| Split role | Aggregation | Standardisation | Section 02 ROC-AUC |",
            "| --- | --- | --- | ---: |",
        ]
    )
    section02: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in metric_rows:
        if row["evaluation_condition"] != "clean" or row["section"] != "02":
            continue
        section02[(row["split_role"], row["aggregation_method"], row["standardization_mode"])].append(
            float(row["roc_auc"])
        )
    for (role, aggregation, mode), values in sorted(section02.items()):
        report_lines.append(
            f"| {role} | {aggregation} | {mode} | {float(np.mean(values)):.4f} |"
        )
    report_lines.append("")
    _write(output_paths["report_md"], "\n".join(report_lines))
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/b5_scoring_ablation_v1.toml"),
    )
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    arguments = parser.parse_args()
    decision = run(arguments.config.resolve(), arguments.repository_root.resolve())
    print(json.dumps({"selected_rule": decision["selected_rule"], "passing_candidates": decision["passing_candidates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
