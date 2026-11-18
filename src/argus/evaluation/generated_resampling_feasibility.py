"""Exact missing-cell design arithmetic for generated whole-unit support maps.

No recordings, metadata files, scores, confidence intervals or inference are
accepted. Synthetic identifiers are a software boundary, not lineage evidence.
"""

from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from typing import Mapping, Sequence

from argus.evaluation.matched_reference_grid import SECTIONS

REQUIRED_CELLS = tuple(f"{section}:{label}" for section in SECTIONS for label in ("normal", "anomaly"))
MAX_GENERATED_UNITS = 64
MAX_GENERATED_REPLICATES = 1_000_000


def _rational(value: Fraction) -> dict[str, str]:
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def analyze_generated_support(units: Mapping[str, Sequence[str]], *, replicates: int) -> dict[str, object]:
    """Analyze N independent uniform whole-unit draws in each of B replicates.

    For absent-cell events A_c, P(intersection(A_c, c in S)) equals
    ((N - number of units supporting any cell in S) / N) ** N.
    Inclusion-exclusion yields the exact probability that one replicate loses
    any of the six required cells. Independence here describes the mathematical
    drawing mechanism; it does not establish independent experimental units.

    The limits bound this generated software witness, not an admissible real
    cohort size or a scientific adequacy threshold.
    """
    if (not isinstance(units, dict) or not 2 <= len(units) <= MAX_GENERATED_UNITS
            or type(replicates) is not int or not 1 <= replicates <= MAX_GENERATED_REPLICATES):
        raise ValueError("Generated feasibility requires 2..64 units and 1..1000000 integer replicates")
    # Reject real/unknown unit identities before consulting support values.
    if any(not isinstance(unit, str) or not unit.startswith("synthetic:unit:")
           or not unit.removeprefix("synthetic:unit:").strip() for unit in units):
        raise ValueError("Only explicitly named generated units are supported")
    supports = {}
    for unit in sorted(units):
        cells = units[unit]
        if (not isinstance(cells, (tuple, list)) or not cells
                or any(not isinstance(cell, str) or cell not in REQUIRED_CELLS for cell in cells)
                or len(set(cells)) != len(cells)):
            raise ValueError("Generated unit support must contain distinct required section/class cells")
        supports[unit] = tuple(cell for cell in REQUIRED_CELLS if cell in cells)
    n = len(supports)
    support_counts = {cell: sum(cell in values for values in supports.values()) for cell in REQUIRED_CELLS}
    missing_probabilities = {cell: Fraction(n - count, n) ** n for cell, count in support_counts.items()}
    p_missing = Fraction(0)
    for size in range(1, len(REQUIRED_CELLS) + 1):
        for subset in combinations(REQUIRED_CELLS, size):
            avoiding_units = sum(not set(subset).intersection(values) for values in supports.values())
            p_missing += (-1 if size % 2 == 0 else 1) * Fraction(avoiding_units, n) ** n
    if not 0 <= p_missing <= 1:
        raise ArithmeticError("Inclusion-exclusion produced an invalid probability")
    p = float(p_missing)
    batch_approx = 1.0 if p_missing == 1 else -math.expm1(replicates * math.log1p(-p))
    if p_missing == 0:
        batch_approx = 0.0
    original_missing = [cell for cell, count in support_counts.items() if count == 0]
    status = ("ORIGINAL_REQUIRED_CELL_ABSENT" if original_missing else
              "DRAW_CELL_LOSS_POSSIBLE" if p_missing else "NO_DRAW_CELL_LOSS")
    plan = {"unit_support": supports, "replicates": replicates, "draws_per_replicate": n,
            "drawing": "uniform_whole_units_with_replacement", "required_cells": REQUIRED_CELLS}
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "schema_version": 1, "evidence_kind": "generated_support_design_arithmetic_only",
        "support_plan_sha256": digest, "status": status, **plan,
        "supporting_unit_counts": support_counts, "original_missing_cells": original_missing,
        "per_cell_missing_probability_exact": {cell: _rational(value) for cell, value in missing_probabilities.items()},
        "single_draw_missing_any_cell_probability_exact": _rational(p_missing),
        "single_draw_missing_any_cell_probability_approx": p,
        "batch_abort_probability_approx": batch_approx,
        "batch_abort_probability_bounds_exact": {
            "lower": _rational(p_missing), "upper": _rational(min(Fraction(1), replicates * p_missing)),
        },
        "approximation_note": "Floating probabilities may round to 0 or 1; exact rational fields remain authoritative. Bounds describe drawing events, not confidence coverage.",
        "real_unit_independence_verified": False, "real_data_accessed": False,
        "scores_accessed": False, "confidence_intervals_computed": False,
        "research_method_adopted": False, "scientific_acceptance_evaluated": False,
        "replicates_simulated": 0, "replicates_discarded_or_redrawn": 0,
    }
