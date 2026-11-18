"""Check exact design arithmetic against exhaustive generated whole-unit draws."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest

from argus.evaluation.generated_resampling_feasibility import REQUIRED_CELLS, analyze_generated_support

ROOT = Path(__file__).resolve().parents[2]


def rational(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def test_overlapping_support_matches_exhaustive_draws_and_batch_probability():
    units = {"synthetic:unit:all": REQUIRED_CELLS,
             "synthetic:unit:first": REQUIRED_CELLS[:3], "synthetic:unit:last": REQUIRED_CELLS[3:]}
    missing = 0
    for draw in product(tuple(units), repeat=len(units)):
        observed = set().union(*(units[unit] for unit in draw))
        missing += observed != set(REQUIRED_CELLS)
    report = analyze_generated_support(units, replicates=7)
    exact = Fraction(missing, len(units) ** len(units))
    assert exact == Fraction(2, 27)
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == exact
    assert report["batch_abort_probability_approx"] == pytest.approx(float(1 - (1 - exact) ** 7))
    bounds = report["batch_abort_probability_bounds_exact"]
    assert rational(bounds["lower"]) <= 1 - (1 - exact) ** 7 <= rational(bounds["upper"])


def test_class_specific_whole_units_have_half_probability_of_losing_a_class():
    units = {f"synthetic:unit:{label}": tuple(cell for cell in REQUIRED_CELLS if cell.endswith(":" + label))
             for label in ("normal", "anomaly")}
    report = analyze_generated_support(units, replicates=20000)
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == Fraction(1, 2)
    assert report["batch_abort_probability_approx"] == 1.0
    assert report["status"] == "DRAW_CELL_LOSS_POSSIBLE"
    assert not report["original_missing_cells"]


def test_complete_mixed_units_cannot_lose_a_cell_but_do_not_prove_independence_or_coverage():
    report = analyze_generated_support({f"synthetic:unit:{i}": REQUIRED_CELLS for i in range(2)}, replicates=20000)
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == 0
    assert report["batch_abort_probability_approx"] == 0
    assert report["status"] == "NO_DRAW_CELL_LOSS"
    assert report["real_unit_independence_verified"] is False
    assert report["confidence_intervals_computed"] is False
    assert report["scientific_acceptance_evaluated"] is False
    assert report["replicates_simulated"] == report["replicates_discarded_or_redrawn"] == 0


def test_original_missing_cell_blocks_every_draw_without_repairing_the_cohort():
    report = analyze_generated_support({f"synthetic:unit:{i}": REQUIRED_CELLS[:-1] for i in range(2)}, replicates=3)
    assert report["original_missing_cells"] == [REQUIRED_CELLS[-1]]
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == 1
    assert report["batch_abort_probability_approx"] == 1
    assert report["status"] == "ORIGINAL_REQUIRED_CELL_ABSENT"


def test_single_cell_groups_match_all_six_coupon_enumeration():
    units = {f"synthetic:unit:{i}": (cell,) for i, cell in enumerate(REQUIRED_CELLS)}
    report = analyze_generated_support(units, replicates=1)
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == 1 - Fraction(720, 6**6)


def test_tiny_missing_probability_is_not_lost_to_float_cancellation():
    units = {f"synthetic:unit:{i}": REQUIRED_CELLS if i else REQUIRED_CELLS[:-1] for i in range(64)}
    report = analyze_generated_support(units, replicates=20000)
    p = Fraction(1, 64**64)
    assert rational(report["single_draw_missing_any_cell_probability_exact"]) == p
    assert report["batch_abort_probability_approx"] == pytest.approx(20000 * float(p), rel=1e-12, abs=0)
    assert report["batch_abort_probability_approx"] > 0


def test_order_changes_preserve_results_and_inputs_are_not_mutated():
    units = {"synthetic:unit:first": list(REQUIRED_CELLS[:3]), "synthetic:unit:last": list(REQUIRED_CELLS[3:])}
    before = json.dumps(units)
    left = analyze_generated_support(units, replicates=13)
    right = analyze_generated_support({key: list(reversed(values)) for key, values in reversed(list(units.items()))}, replicates=13)
    assert left == right
    assert json.dumps(units) == before


@pytest.mark.parametrize("replicates", [True, 0, -1, 1.5, 1_000_001])
def test_invalid_replicate_counts_are_rejected(replicates):
    with pytest.raises(ValueError, match="integer replicates"):
        analyze_generated_support({f"synthetic:unit:{i}": REQUIRED_CELLS for i in range(2)}, replicates=replicates)


@pytest.mark.parametrize("cells", [[], [REQUIRED_CELLS[0]] * 2, ["final_source_test"], [True], "00:normal"])
def test_invalid_support_cannot_silently_drop_or_create_cells(cells):
    with pytest.raises(ValueError, match="distinct required"):
        analyze_generated_support({"synthetic:unit:bad": cells, "synthetic:unit:all": REQUIRED_CELLS}, replicates=2)


@pytest.mark.parametrize("n", [0, 1, 65])
def test_out_of_scope_unit_counts_reject(n):
    with pytest.raises(ValueError, match="2..64"):
        analyze_generated_support({f"synthetic:unit:{i}": REQUIRED_CELLS for i in range(n)}, replicates=2)


@pytest.mark.parametrize("unit", ["machine:session:1", "unknown", "synthetic:unit:", None])
def test_real_or_unknown_names_are_rejected_before_support_is_accessed(unit):
    class UnreadableSupport:
        def __iter__(self):
            raise AssertionError("Unapproved metadata read")
    with pytest.raises(ValueError, match="explicitly named generated"):
        analyze_generated_support({unit: UnreadableSupport(), "synthetic:unit:all": REQUIRED_CELLS}, replicates=2)


def test_cli_emits_only_generated_designs_and_blocked_review_with_no_input_option():
    command = [sys.executable, "-B", str(ROOT / "scripts/preview_b5_resampling_feasibility.py")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["review_contract_assessment"]["status"] == "VALID_DRAFT_BLOCKED"
    assert report["software_preflight"]["scope"]["real_data_query_budget"] == 0
    assert len(report["designs"]) == 5
    assert all(not design["real_data_accessed"] and not design["scores_accessed"] for design in report["designs"].values())
    assert subprocess.run([*command, "--manifest", "data/forbidden.json"], capture_output=True).returncode == 2
