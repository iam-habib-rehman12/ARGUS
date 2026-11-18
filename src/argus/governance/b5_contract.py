"""Source-only review of the prospective B5 uncertainty/admission contract.

This module cannot grant data access or turn a draft into execution authority.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from argus.data.leakage import PROTECTED_DEVELOPMENT_ROLES
from argus.evaluation.matched_reference_grid import ENDPOINTS, SECTIONS

CONTRACT_ID = "b5-d4-d5-uncertainty-admission-v1"
CONTRACT_PATH = "configs/evaluation/b5_uncertainty_admission_contract_v1.json"
SOURCE_PATHS = {
    "instructions": "AGENTS.md",
    "adoption": "docs/audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json",
    "staged_protocol": "docs/audits/d4_protocol_preparation_2026_11_09_v1/protocol_draft.md",
}
DECISIONS = (
    "sampling_unit_and_dependence", "uncertainty_method_coverage",
    "resampling_replicates_rng_sparse_rule", "claim_family_and_multiplicity",
    "metadata_access_stages", "noise_content_access_stage",
    "mixture_pairing_and_realization_policy", "query_budget_and_retry_rules",
    "input_lineage_hash_closure", "producing_commit_and_execution_authority",
    "gate0_dispositions",
)
STAGE_REQUIREMENTS = {
    "metadata_preflight": ("metadata_access_stages", "query_budget_and_retry_rules", "gate0_dispositions"),
    "scientific_freeze": ("sampling_unit_and_dependence", "uncertainty_method_coverage",
                          "resampling_replicates_rng_sparse_rule", "claim_family_and_multiplicity",
                          "mixture_pairing_and_realization_policy"),
    "content_binding": ("metadata_access_stages", "noise_content_access_stage",
                        "query_budget_and_retry_rules", "gate0_dispositions"),
    "research_execution": DECISIONS,
}
SCOPE = {"mode": "review_only", "real_data_execution_enabled": False,
         "real_data_query_budget": 0, "protected_role_access_enabled": False,
         "protocol_frozen": False, "gate0_passed": False}


def simultaneous_claim_family() -> list[str]:
    return [f"noisy:{metric}" for metric in ENDPOINTS] + [
        f"clean:{section}:{metric}" for section in SECTIONS for metric in ENDPOINTS
    ]


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate contract JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant in contract: {value}")


def assess_review_contract(payload: Mapping[str, object]) -> dict[str, object]:
    """Check the proposal and list stage blockers without authenticating authority."""
    expected = {"schema_version", "contract_id", "status", "scope", "sources", "adopted",
                "proposal_selection", "proposal", "decisions"}
    if (not isinstance(payload, dict) or set(payload) != expected or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or payload["contract_id"] != CONTRACT_ID or payload["status"] != "DRAFT_NOT_FROZEN"
            or _canonical(payload["scope"]) != _canonical(SCOPE)):
        raise ValueError("Contract must remain a non-executing review draft")
    selection = payload["proposal_selection"]
    if (not isinstance(selection, dict) or set(selection) != {"selected_proposal", "exact_user_reply", "selection_effect"}
            or selection["selected_proposal"] != "simultaneous_bounds"
            or selection["exact_user_reply"] != "Simultaneous bounds proposal (Recommended)"
            or selection["selection_effect"] != "proposal_direction_only_not_method_adoption_or_data_access"):
        raise ValueError("Proposal direction differs from the user selection")
    proposal = payload["proposal"]
    keys = {"adopted", "method", "resampling_unit", "stratification", "fixed_score_vectors",
            "fixed_models_and_realized_mixtures", "family", "nominal_family_coverage",
            "multiplicity", "bound_sidedness", "replicates", "rng_seed", "quantile_interpolation",
            "sparse_rule", "unknown_dependence_rule"}
    if not isinstance(proposal, dict) or set(proposal) != keys or proposal["adopted"] is not False:
        raise ValueError("Statistical proposal must be complete and explicitly unadopted")
    required = {
        "method": "paired_whole_unit_percentile_bootstrap", "resampling_unit": "verified_independent_unit",
        "stratification": "none_preserve_whole_units_even_across_sections_and_classes",
        "fixed_score_vectors": "all_arms_seeds_conditions_for_each_parent",
        "fixed_models_and_realized_mixtures": True, "family": simultaneous_claim_family(),
        "multiplicity": "bonferroni_eight_lower_bounds", "bound_sidedness": "one_sided_lower",
        "quantile_interpolation": "numpy_linear", "sparse_rule": "abort_inference_on_any_undefined_required_cell",
        "unknown_dependence_rule": "block_until_responsible_review_and_supporting_evidence",
    }
    for key, value in required.items():
        if _canonical(proposal[key]) != _canonical(value):
            raise ValueError(f"Unreviewed or inconsistent proposal field: {key}")
    coverage = proposal["nominal_family_coverage"]
    if type(coverage) is not float or not math.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Proposed nominal family coverage must be a finite probability")
    if type(proposal["replicates"]) is not int or proposal["replicates"] <= 0:
        raise ValueError("Proposed replicate count must be a positive integer")
    if type(proposal["rng_seed"]) is not int or proposal["rng_seed"] < 0:
        raise ValueError("Proposed RNG seed must be explicit and nonnegative")
    decisions = payload["decisions"]
    if not isinstance(decisions, dict) or set(decisions) != set(DECISIONS):
        raise ValueError("Required research/admission decision inventory differs")
    # This version records outstanding decisions only. A JSON boolean or a
    # fabricated evidence path cannot promote it to a scientific freeze.
    pending = {"status": "pending", "value": None, "evidence_bindings": []}
    if any(_canonical(decisions[key]) != _canonical(pending) for key in DECISIONS):
        raise ValueError("This draft cannot accept or authenticate decision/authority claims")
    dependencies = {"metadata_preflight": [], "scientific_freeze": ["metadata_preflight"],
                    "content_binding": ["scientific_freeze"], "research_execution": ["content_binding"]}
    stages = {stage: {"blocking_decisions": list(requirements), "requires_previous_stages": dependencies[stage], "access_authorised": False}
              for stage, requirements in STAGE_REQUIREMENTS.items()}
    return {"schema_version": 1, "contract_id": CONTRACT_ID, "status": "VALID_DRAFT_BLOCKED",
            "structurally_valid": True, "unresolved_decisions": list(DECISIONS), "stages": stages,
            "proposal_adopted": False, "proposal_claim_count": len(proposal["family"]),
            "proposed_lower_tail_probability": (1 - coverage) / len(proposal["family"]),
            "research_execution_authorised": False, "real_data_query_budget": 0,
            "protected_roles_excluded": sorted(PROTECTED_DEVELOPMENT_ROLES),
            "protocol_frozen": False, "gate0_passed": False}


def load_and_assess_review_contract(path: Path, root: Path) -> dict[str, object]:
    """Read draft JSON and its exact source documents; never open declared data."""
    resolved = path.resolve()
    if resolved.suffix != ".json" or any(resolved.is_relative_to((root / name).resolve())
                                          for name in ("data", "results", "outputs")):
        raise ValueError("Contract must be source JSON outside data/results/outputs")
    raw = resolved.read_bytes()
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant)
    assessment = assess_review_contract(payload)  # Reject activation attempts before source reads.
    sources = payload["sources"]
    if not isinstance(sources, dict) or set(sources) != set(SOURCE_PATHS):
        raise ValueError("Unexpected contract source bindings")
    source_bytes = {}
    for key, relative in SOURCE_PATHS.items():
        record = sources[key]
        candidate = (root / relative).resolve()
        if (not isinstance(record, dict) or set(record) != {"path", "sha256"} or record["path"] != relative
                or not candidate.is_relative_to(root.resolve())):
            raise ValueError("Contract source path must name the bound source document")
        source_bytes[key] = candidate.read_bytes()
        if hashlib.sha256(source_bytes[key]).hexdigest() != record["sha256"]:
            raise ValueError(f"Contract source SHA-256 mismatch: {relative}")
    adopted = json.loads(source_bytes["adoption"])["adopted"]
    if _canonical(payload["adopted"]) != _canonical(adopted):
        raise ValueError("Previously adopted B5 recipe/criteria cannot be changed by this draft")
    return {**assessment, "configuration_sha256": hashlib.sha256(raw).hexdigest(),
            "source_bindings": dict(sources), "adopted_choices_match_source": True,
            "authority_authenticated": False, "recording_or_noise_metadata_accessed": False}


def reject_research_execution(assessment: Mapping[str, object]) -> None:
    """Keep this implementation non-executing, even for a forged ready dictionary."""
    raise ValueError("B5 review contract cannot authorize research execution; a separately reviewed implementation is required")
