"""Verify the B5 window-score export and produce a per-role Section 02 diagnostic.

This script preserves the experiment outputs and requires an explicit new receipt
path. Existing destinations are refused; new receipts use canonical LF bytes. It:
1. Loads `development_window_scores.csv` and `development_scores.csv`.
2. Checks row counts, key uniqueness, permitted roles, and that the arithmetic mean
   of the five exported window scores reproduces the recording score (<= 1e-12).
3. Reports per-seed/arm/condition counts.
4. Computes overall and per-section ROC-AUC separately for
   `model_selection_source` and `threshold_calibration_source`, so the Section 02
   calibration inversion is not hidden by pooling the two roles.

Usage:
    python scripts/verify_b5_window_export.py \
        --window-csv results/experiments/b5_window_export_v1/development_window_scores.csv \
        --score-csv results/experiments/b5_window_export_v1/development_scores.csv \
        --output results/experiments/b5_window_export_verification_v2/verification_receipt.json
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from argus.evaluation.metrics import roc_auc_binary


PERMITTED_ROLES = frozenset(
    {
        "model_train_source_normal",
        "model_selection_source",
        "threshold_calibration_source",
    }
)
WINDOW_COLUMNS = tuple(f"window_{index}_score" for index in range(5))
KEY_COLUMNS = ("seed", "arm_id", "evaluation_condition", "record_id")


def _load(path: Path) -> tuple[dict[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return tuple(csv.DictReader(stream))


def _key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return tuple(str(row[column]) for column in KEY_COLUMNS)  # type: ignore[return-value]


def _auc(rows: Sequence[Mapping[str, str]], section: str | None) -> float | None:
    group = rows if section is None else [row for row in rows if row["section"] == section]
    labels = [int(row["label"]) for row in group]
    scores = [float(row["score"]) for row in group]
    if not group or len(set(labels)) < 2:
        return None
    return float(roc_auc_binary(labels, scores))


def _validate_metadata(row: Mapping[str, str]) -> None:
    for column in (*KEY_COLUMNS, "split_role", "label", "section"):
        if column not in row or row[column] is None or not str(row[column]).strip():
            raise ValueError(f"Missing metadata field {column!r}")
    if row["split_role"] not in PERMITTED_ROLES:
        raise ValueError(f"Prohibited split role in export: {row['split_role']!r}")
    if row["label"] not in ("0", "1"):
        raise ValueError(f"Invalid label in export: {row['label']!r}")
    if row["section"] not in ("00", "01", "02"):
        raise ValueError(f"Invalid section in export: {row['section']!r}")


def _verify_train_rows(train_rows: Sequence[Mapping[str, str]]) -> tuple[int, float, Counter]:
    if len(train_rows) != 16200:
        raise ValueError(f"Expected 16,200 train-normal window rows, got {len(train_rows)}")
    counts: Counter = Counter()
    seen: set[tuple[str, str, str, str]] = set()
    max_abs_diff = 0.0
    for row in train_rows:
        _validate_metadata(row)
        if row["split_role"] != "model_train_source_normal":
            raise ValueError(f"Train export contains role {row['split_role']!r}")
        if int(row["label"]) != 0:
            raise ValueError(f"Train export contains label {row['label']!r}")
        if row.get("window_count") != "5":
            raise ValueError(f"Unexpected train window_count for {row['record_id']}: {row.get('window_count')}")
        key = _key(row)
        if key in seen:
            raise ValueError(f"Duplicate train key {key}")
        seen.add(key)
        values = [float(row[column]) for column in WINDOW_COLUMNS]
        recorded = float(row["score"])
        if not np.isfinite([*values, recorded]).all():
            raise ValueError(f"Non-finite train score for {key}")
        mean_value = float(np.mean(values, dtype=np.float64))
        if not np.isfinite(mean_value):
            raise ValueError(f"Non-finite train window mean for {key}")
        diff = abs(mean_value - recorded)
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 1e-12:
            raise ValueError(f"Train window-mean mismatch for {key}: {diff:.3e}")
        counts[(row["seed"], row["arm_id"])] += 1
    expected = Counter(
        {
            (seed, arm): 2700
            for seed in ("22082026", "22082027", "22082028")
            for arm in ("due-b5-unaugmented-v1", "due-b5-demand-augmented-v1")
        }
    )
    if counts != expected:
        raise ValueError(f"Unexpected train counts: {sorted(counts.items())}")
    return len(train_rows), max_abs_diff, counts


def verify(window_csv: Path, score_csv: Path, train_window_csv: Path, output: Path) -> Mapping[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing verification receipt: {output}")
    window_rows = _load(window_csv)
    score_rows = _load(score_csv)

    if len(window_rows) != 7200:
        raise ValueError(f"Expected 7,200 window rows, got {len(window_rows)}")
    if len(score_rows) != 7200:
        raise ValueError(f"Expected 7,200 recording rows, got {len(score_rows)}")

    score_by_key: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in score_rows:
        _validate_metadata(row)
        key = _key(row)
        if key in score_by_key:
            raise ValueError(f"Duplicate score key {key}")
        if not np.isfinite(float(row["score"])):
            raise ValueError(f"Non-finite recording score for {key}")
        score_by_key[key] = row

    window_by_key: dict[tuple[str, str, str, str], dict[str, str]] = {}
    max_abs_diff = 0.0
    for row in window_rows:
        _validate_metadata(row)
        if row["window_count"] != "5":
            raise ValueError(f"Unexpected window_count for {row['record_id']}: {row['window_count']}")
        key = _key(row)
        if key in window_by_key:
            raise ValueError(f"Duplicate window key {key}")
        window_by_key[key] = row
        if key not in score_by_key:
            raise ValueError(f"Window key {key} missing from recording scores")
        reference = score_by_key[key]
        for column in ("split_role", "label", "section"):
            if row[column] != reference[column]:
                raise ValueError(f"Window/recording metadata mismatch for {key}: {column}")

        values = [float(row[column]) for column in WINDOW_COLUMNS]
        recorded = float(row["score"])
        if not np.isfinite([*values, recorded]).all():
            raise ValueError(f"Non-finite window score for {key}")
        mean_value = float(np.mean(values, dtype=np.float64))
        if not np.isfinite(mean_value):
            raise ValueError(f"Non-finite window mean for {key}")
        diff = abs(mean_value - recorded)
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 1e-12:
            raise ValueError(
                f"Window-mean mismatch for {key}: {mean_value:.17g} vs {recorded:.17g}"
            )
        score_diff = abs(recorded - float(reference["score"]))
        max_abs_diff = max(max_abs_diff, score_diff)
        if score_diff > 1e-12:
            raise ValueError(
                f"Recording score mismatch for {key}: {recorded:.17g} vs "
                f"{reference['score']!r}"
            )

    if set(score_by_key) != set(window_by_key):
        raise ValueError("Window and recording key sets differ")

    counts = Counter(
        (row["seed"], row["arm_id"], row["evaluation_condition"]) for row in window_rows
    )
    expected = Counter()
    for seed in ("22082026", "22082027", "22082028"):
        for arm in ("due-b5-unaugmented-v1", "due-b5-demand-augmented-v1"):
            for condition in ("clean", "demand_snr_+12db", "demand_snr_+6db", "demand_snr_+0db", "demand_snr_-6db"):
                expected[(seed, arm, condition)] = 240
    if counts != expected:
        raise ValueError(f"Unexpected seed/arm/condition counts: {sorted(counts.items())}")

    train_rows = _load(train_window_csv)
    train_count, train_max_abs_diff, train_counts = _verify_train_rows(train_rows)

    by_group: dict[tuple[str, str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in window_rows:
        by_group[(row["seed"], row["arm_id"], row["evaluation_condition"])].append(row)

    section02: list[dict[str, Any]] = []
    for key in sorted(by_group):
        rows = by_group[key]
        for role in ("model_selection_source", "threshold_calibration_source"):
            role_rows = [row for row in rows if row["split_role"] == role]
            section02.append(
                {
                    "seed": key[0],
                    "arm_id": key[1],
                    "evaluation_condition": key[2],
                    "split_role": role,
                    "overall_roc_auc": _auc(role_rows, None),
                    "section_00_roc_auc": _auc(role_rows, "00"),
                    "section_01_roc_auc": _auc(role_rows, "01"),
                    "section_02_roc_auc": _auc(role_rows, "02"),
                    "n_recordings": len(role_rows),
                }
            )

    receipt = {
        "window_csv": window_csv.as_posix(),
        "score_csv": score_csv.as_posix(),
        "window_rows": len(window_rows),
        "recording_rows": len(score_rows),
        "train_window_rows": train_count,
        "max_abs_parity_diff": max_abs_diff,
        "train_max_abs_parity_diff": train_max_abs_diff,
        "permitted_roles": sorted(PERMITTED_ROLES),
        "role_counts": dict(Counter(row["split_role"] for row in window_rows)),
        "train_counts_by_seed_arm": {
            "|".join(key): value for key, value in sorted(train_counts.items())
        },
        "counts_by_seed_arm_condition": {
            "|".join(key): value for key, value in sorted(counts.items())
        },
        "section_02_by_role": section02,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window-csv",
        type=Path,
        default=Path("results/experiments/b5_window_export_v1/development_window_scores.csv"),
    )
    parser.add_argument(
        "--score-csv",
        type=Path,
        default=Path("results/experiments/b5_window_export_v1/development_scores.csv"),
    )
    parser.add_argument(
        "--train-window-csv",
        type=Path,
        default=Path("results/experiments/b5_window_export_v1/train_normal_window_scores.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Write a new verification receipt; existing destinations are never overwritten.",
    )
    arguments = parser.parse_args()
    receipt = verify(
        arguments.window_csv,
        arguments.score_csv,
        arguments.train_window_csv,
        arguments.output,
    )
    print(json.dumps(
        {
            "window_rows": receipt["window_rows"],
            "recording_rows": receipt["recording_rows"],
            "train_window_rows": receipt["train_window_rows"],
            "max_abs_parity_diff": receipt["max_abs_parity_diff"],
            "train_max_abs_parity_diff": receipt["train_max_abs_parity_diff"],
            "role_counts": receipt["role_counts"],
        },
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
