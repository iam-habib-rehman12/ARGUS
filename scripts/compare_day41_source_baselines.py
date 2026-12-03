"""Recompute a common clean-source comparison from frozen recording scores."""

import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from argus.data.leakage import HASH_PATTERN  # noqa: E402
from argus.evaluation.metrics import (  # noqa: E402
    partial_roc_auc_binary, roc_auc_binary, threshold_metrics_binary,
)


CONFIG = "configs/evaluation/day41_source_baseline_comparison_v1.toml"
SELECTION = "model_selection_source"
CALIBRATION = "threshold_calibration_source"
ARCHIVE_ROOTS = ("results/baselines/", "outputs/b5_paired_evaluation_v1/", "outputs/b5_paired_fit_launch_v1/frozen/")
METRICS = ("roc_auc", "standardized_pauc_at_0_1", "false_positive_rate", "recall")


@dataclass(frozen=True)
class Recording:
    section: str
    label: int
    parent_sha256: str | None
    score: float


def pinned_bytes(root, binding):
    relative, expected = binding
    path = root / relative
    if (not relative.startswith(ARCHIVE_ROOTS) or not path.is_relative_to(root) or path.resolve() != path
            or not HASH_PATTERN.fullmatch(expected)):
        raise ValueError("Unsafe frozen score input binding")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 differs for {relative}")
    return content


def add_recording(panel, row, config, *, has_parent_hashes):
    record_id = row["record_id"]
    label = int(row["label"])
    sha256 = row["parent_file_sha256"] if has_parent_hashes else None
    score = float(row["score"])
    if (not record_id or record_id in panel or row["split_role"] != SELECTION
            or row["domain"] != "source" or row["section"] not in config["section_ids"]
            or label not in (0, 1) or row["condition_label"] != ("anomaly" if label else "normal")
            or int(row["window_count"]) != config["windows_per_recording"] or not math.isfinite(score)
            or (has_parent_hashes and not HASH_PATTERN.fullmatch(sha256))):
        raise ValueError("Invalid, duplicate or ineligible source-selection score")
    panel[record_id] = Recording(row["section"], label, sha256, score)


def verify_same_panel(candidate, reference, config, *, has_parent_hashes):
    if candidate.keys() != reference.keys():
        raise ValueError("Recording membership differs across methods or seeds")
    for key, record in candidate.items():
        expected = reference[key]
        if ((record.section, record.label) != (expected.section, expected.label)
                or (has_parent_hashes and record.parent_sha256 != expected.parent_sha256)):
            raise ValueError("Recording identity differs across methods or seeds")
    for section in config["section_ids"]:
        for label in (0, 1):
            if sum(row.section == section and row.label == label for row in candidate.values()) != config["expected_per_section_label"]:
                raise ValueError("Source selection stratum has unexpected support")


def verified_threshold(record, config):
    value = record["threshold"]
    count = config["calibration_normal_count"]
    if (not math.isfinite(value) or record["method"] != "conservative_empirical_normal_fpr"
            or record["comparison"] != "score_greater_than_or_equal" or record["final_test_accessed"] is not False
            or record["maximum_normal_false_positive_rate"] != config["max_fpr"]
            or record["calibration_record_count"] != count or record["input_role_counts"] != {CALIBRATION: count}
            or record["input_record_ids_sha256"] != config["calibration_record_ids_sha256"]):
        raise ValueError("Frozen normal-only threshold evidence is not comparable")
    return value


def archived_methods(root, config):
    for source in config["historical"].values():
        models = {key: {} for key in source["methods"]}
        scores = pinned_bytes(root, source["scores"]).decode()
        for row in csv.DictReader(StringIO(scores, newline="")):
            if row["split_role"] == CALIBRATION:
                continue
            method = row["method_id"] if source.get("has_method_column", True) else next(iter(models))
            add_recording(models[method], row, config, has_parent_hashes=source["has_parent_hashes"])
        report = json.loads(pinned_bytes(root, source["report"]))
        for method, label in source["methods"].items():
            threshold = report
            for key in source["threshold_path"]:
                threshold = threshold[method if key == "{method}" else key]
            yield label, source["has_parent_hashes"], [(None, models[method], verified_threshold(threshold, config))]


def frozen_b5(root, config):
    source = config["b5"]
    receipt = json.loads(pinned_bytes(root, source["receipt"]))
    report = json.loads(pinned_bytes(root, source["report"]))
    freeze = json.loads(pinned_bytes(root, source["freeze"]))
    if (receipt["status"] != "COMPLETED" or receipt["report_sha256"] != source["report"][1]
            or receipt["freeze_sha256"] != source["freeze"][1] or report["freeze_sha256"] != source["freeze"][1]
            or freeze["status"] != "FROZEN"):
        raise ValueError("B5 score and freeze receipts do not bind the successful evaluation")
    states = {(row["seed"], row["arm"]): row for row in freeze["states"]}
    models = {(seed, arm): {} for seed in source["seeds"] for arm in source["methods"]}
    if states.keys() != models.keys() or len(freeze["states"]) != len(models):
        raise ValueError("B5 frozen seed/arm grid differs")
    for row in report["recording_scores"]:
        if row["split_role"] != SELECTION or row["inherited_split_role"] != SELECTION or row["domain"] != "source":
            raise ValueError("B5 report contains an ineligible score role")
        if row["evaluation_condition"] != "clean":
            continue
        key = row["model_seed"], row["arm_id"]
        state = states[key]
        if (row["record_id"] != row["parent_file_id"] or row["threshold_sha256"] != state["threshold_sha256"]
                or row["threshold"] != state["threshold"]["threshold"] or row["model_sha256"] != state["encoder_sha256"]
                or row["reference_sha256"] != state["reference_sha256"] or row["aggregation"] != "mean"
                or row["score_standardization"] != "none"
                or row["calibration_membership_sha256"] != config["calibration_record_ids_sha256"]):
            raise ValueError("B5 clean score differs from the frozen scoring state")
        add_recording(models[key], row, config, has_parent_hashes=True)
    for arm, label in source["methods"].items():
        yield label, True, [(seed, models[seed, arm], verified_threshold(states[seed, arm]["threshold"], config))
                            for seed in source["seeds"]]


def section_metrics(panel, threshold, config):
    out = {}
    for section in config["section_ids"]:
        records = [row for row in panel.values() if row.section == section]
        labels, scores = zip(*[(row.label, row.score) for row in records], strict=True)
        operating = threshold_metrics_binary(labels, scores, threshold)
        out[section] = {"roc_auc": roc_auc_binary(labels, scores),
                        "standardized_pauc_at_0_1": partial_roc_auc_binary(labels, scores, config["max_fpr"])["standardized_area"],
                        "false_positive_rate": operating["false_positive_rate"], "recall": operating["recall"]}
    return out


def build_report(root):
    raw = (root / CONFIG).read_bytes()
    config = tomllib.loads(raw.decode())
    baseline = list(archived_methods(root, config))
    b5 = list(frozen_b5(root, config))
    reference = b5[0][2][0][1]
    methods = []
    for name, checked_hash, runs in baseline + b5:
        seed_results = []
        for seed, panel, threshold in runs:
            verify_same_panel(panel, reference, config, has_parent_hashes=checked_hash)
            seed_results.append({"seed": seed, "sections": section_metrics(panel, threshold, config)})
        sections = {section: {metric: mean(result["sections"][section][metric] for result in seed_results)
                              for metric in METRICS} for section in config["section_ids"]}
        macro = {metric: mean(v[metric] for v in sections.values()) for metric in METRICS}
        methods.append({"method": name, "matched_parent_hashes": checked_hash, "seed_results": seed_results,
                        "section_macro": macro, "sections": sections})
    return {"analysis_id": config["analysis_id"], "configuration_sha256": hashlib.sha256(raw).hexdigest(),
            "input_sha256": {path: digest for source in config["historical"].values()
                             for path, digest in (source["scores"], source["report"])}
            | dict(config["b5"][key] for key in ("receipt", "report", "freeze")),
            "split_role": SELECTION, "condition": "clean", "unique_recordings": len(reference),
            "recordings_per_section_label": config["expected_per_section_label"],
            "calibration_record_ids_sha256": config["calibration_record_ids_sha256"],
            "interpretation": "fixed_source_development_panel_descriptive", "methods": methods}


if __name__ == "__main__":
    print(json.dumps(build_report(ROOT), indent=2, sort_keys=True, allow_nan=False))
