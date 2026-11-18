"""Strict in-memory generated B5 metadata review; no data reader or authority.

Opaque synthetic declarations test the proposed metadata boundary. They neither
verify real provenance nor establish independent recording/session units.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re

from argus.evaluation.generated_resampling_feasibility import (
    MAX_GENERATED_UNITS, REQUIRED_CELLS,
)

MODE = "generated_metadata_contract_only"
MAX_GENERATED_PARENTS = 384
MAX_EVIDENCE_REFS_PER_PARENT = 32
MAX_RELATIONS_PER_PARENT = 32
MAX_IDENTIFIER_LENGTH = 160
IDENTIFIER = re.compile(r"synthetic:[A-Za-z0-9][A-Za-z0-9_.:-]*\Z")
LINEAGE_FIELDS = ("recording_id", "session_id", "machine_id")
RELATION_KINDS = frozenset({
    "alias", "overlapping_excerpt", "related_channel", "temporal_dependence",
})
PARENT_FIELDS = frozenset({
    "parent_id", "role", "domain", "section", "label", *LINEAGE_FIELDS,
    "proposed_unit_id", "evidence_refs", "relations",
})
RELATION_FIELDS = frozenset({"other_parent_id", "kind", "evidence_ref"})


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identifier(value):
    return (type(value) is str and len(value) <= MAX_IDENTIFIER_LENGTH
            and IDENTIFIER.fullmatch(value) is not None)


@dataclass(frozen=True)
class GeneratedMetadataReview:
    """Immutable JSON snapshot; callers receive fresh report data on each read."""

    report_json: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.report_json.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return json.loads(self.report_json)


def review_generated_metadata(payload) -> GeneratedMetadataReview:
    """Review a bounded generated declaration without opening any input files.

    Known identities and declared relation edges must remain within proposed
    units. Unknowns remain unknown; this function never constructs groups from
    names, merges conflicting groups, or authenticates supplied evidence.
    """
    if (type(payload) is not dict or set(payload) != {"schema_version", "mode", "parents"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or type(payload["mode"]) is not str or payload["mode"] != MODE
            or type(payload["parents"]) is not list
            or not 1 <= len(payload["parents"]) <= MAX_GENERATED_PARENTS):
        raise ValueError("Expected bounded non-executing generated metadata schema")
    parents = []
    seen = set()
    for row in payload["parents"]:
        if type(row) is not dict or set(row) != PARENT_FIELDS:
            raise ValueError("Generated parent fields must match the metadata allowlist exactly")
        # Check scope before consulting identity, lineage or evidence values.
        if (type(row["role"]) is not str or row["role"] != "model_selection_source"
                or type(row["domain"]) is not str or row["domain"] != "source"):
            raise ValueError("Only model_selection_source source metadata is permitted")
        if not _identifier(row["parent_id"]) or row["parent_id"] in seen:
            raise ValueError("Generated parents need distinct opaque synthetic identifiers")
        seen.add(row["parent_id"])
        if (type(row["section"]) is not str or row["section"] not in ("00", "01", "02")
                or type(row["label"]) is not str or row["label"] not in ("normal", "anomaly")):
            raise ValueError("Generated metadata needs an explicit required section and class")
        if any(row[field] is not None and not _identifier(row[field])
               for field in (*LINEAGE_FIELDS, "proposed_unit_id")):
            raise ValueError("Lineage and proposed units must be null or opaque synthetic identifiers")
        refs = row["evidence_refs"]
        if (type(refs) is not list or len(refs) > MAX_EVIDENCE_REFS_PER_PARENT
                or any(not _identifier(ref) for ref in refs) or len(set(refs)) != len(refs)):
            raise ValueError("Evidence references must be bounded distinct opaque synthetic identifiers")
        relations = row["relations"]
        if type(relations) is not list or len(relations) > MAX_RELATIONS_PER_PARENT:
            raise ValueError("Generated relations must be a bounded list")
        clean_relations = []
        relation_keys = set()
        for relation in relations:
            if (type(relation) is not dict or set(relation) != RELATION_FIELDS
                    or not _identifier(relation["other_parent_id"])
                    or type(relation["kind"]) is not str or relation["kind"] not in RELATION_KINDS
                    or not _identifier(relation["evidence_ref"])):
                raise ValueError("Relations require exact allowed kind, synthetic endpoint and evidence reference")
            key = tuple(relation[field] for field in ("other_parent_id", "kind", "evidence_ref"))
            if key in relation_keys or relation["other_parent_id"] == row["parent_id"]:
                raise ValueError("Relations must be distinct and cannot reference their own parent")
            relation_keys.add(key)
            clean_relations.append(dict(relation))
        parents.append({
            **{field: row[field] for field in PARENT_FIELDS - {"evidence_refs", "relations"}},
            "evidence_refs": sorted(refs),
            "relations": sorted(clean_relations, key=_canonical),
        })
    parents.sort(key=lambda row: row["parent_id"])
    snapshot = {"schema_version": 1, "mode": MODE, "parents": parents}
    input_hash = hashlib.sha256(_canonical(snapshot).encode("utf-8")).hexdigest()
    by_id = {row["parent_id"]: row for row in parents}
    cell_counts = dict.fromkeys(REQUIRED_CELLS, 0)
    unit_cell_counts = defaultdict(Counter)
    unknowns = {}
    for row in parents:
        cell = f"{row['section']}:{row['label']}"
        cell_counts[cell] += 1
        if row["proposed_unit_id"] is not None:
            unit_cell_counts[row["proposed_unit_id"]][cell] += 1
        unresolved = [field for field in LINEAGE_FIELDS if row[field] is None]
        if row["proposed_unit_id"] is None:
            unresolved.append("proposed_unit_id")
        if not row["evidence_refs"]:
            unresolved.append("evidence_refs")
        if unresolved:
            unknowns[row["parent_id"]] = unresolved

    contradictions = []
    for field in LINEAGE_FIELDS:
        identities = defaultdict(list)
        for row in parents:
            if row[field] is not None:
                identities[row[field]].append(row)
        for identity, members in sorted(identities.items()):
            units = sorted({row["proposed_unit_id"] for row in members if row["proposed_unit_id"] is not None})
            if len(units) > 1:
                contradictions.append({
                    "kind": "known_lineage_spans_proposed_units", "lineage_field": field,
                    "lineage_id": identity, "parent_ids": [row["parent_id"] for row in members],
                    "proposed_unit_ids": units,
                })
    for row in parents:
        for relation in row["relations"]:
            detail = {"parent_id": row["parent_id"],
                      "other_parent_id": relation["other_parent_id"],
                      "relation_kind": relation["kind"], "evidence_ref": relation["evidence_ref"]}
            if relation["evidence_ref"] not in row["evidence_refs"]:
                contradictions.append({"kind": "relation_evidence_not_declared", **detail,
                                       })
            other = by_id.get(relation["other_parent_id"])
            if other is None:
                contradictions.append({**detail, "kind": "dangling_relation_endpoint"})
            elif (row["proposed_unit_id"] is not None and other["proposed_unit_id"] is not None
                  and row["proposed_unit_id"] != other["proposed_unit_id"]):
                contradictions.append({**detail, "kind": "relation_spans_proposed_units",
                                       "proposed_unit_ids": sorted((row["proposed_unit_id"], other["proposed_unit_id"]))})
    contradictions.sort(key=_canonical)
    support = {unit: [cell for cell in REQUIRED_CELLS if counts[cell]]
               for unit, counts in sorted(unit_cell_counts.items())}
    missing_cells = [cell for cell in REQUIRED_CELLS if cell_counts[cell] == 0]
    unsupported_ids = [unit for unit in support if not unit.startswith("synthetic:unit:")
                       or not unit.removeprefix("synthetic:unit:")]
    blockers = []
    if unknowns:
        blockers.append("unknown_lineage_group_or_evidence")
    if contradictions:
        blockers.append("contradictory_lineage_or_relations")
    if missing_cells:
        blockers.append("original_required_cell_absent")
    if not 2 <= len(support) <= MAX_GENERATED_UNITS:
        blockers.append("generated_unit_count_outside_2_to_64")
    if unsupported_ids:
        blockers.append("unsupported_feasibility_unit_identifier")
    complete = not blockers
    report = {
        "schema_version": 1, "record_kind": "generated_b5_metadata_review",
        "status": "GENERATED_SUPPORT_AVAILABLE" if complete else "GENERATED_SUPPORT_BLOCKED",
        "metadata_snapshot": snapshot, "input_canonical_sha256": input_hash,
        "canonicalization": "json_sorted_keys_parents_by_id_sorted_evidence_and_relations_utf8",
        "parent_count": len(parents), "required_cell_counts": cell_counts,
        "original_missing_cells": missing_cells, "proposed_unit_count": len(support),
        "proposed_unit_support": support,
        "proposed_unit_cell_counts": {unit: {cell: counts[cell] for cell in REQUIRED_CELLS}
                                    for unit, counts in sorted(unit_cell_counts.items())},
        "unassigned_proposed_unit_parent_count": sum(row["proposed_unit_id"] is None for row in parents),
        "unknowns_by_parent": unknowns, "contradictions": contradictions,
        "unsupported_feasibility_unit_ids": unsupported_ids,
        "generated_support_complete": complete, "support_units": support if complete else None,
        "blockers": blockers, "evidence_kind": "generated_metadata_declarations_only",
        "lineage_evidence_authenticated": False, "real_unit_independence_verified": False,
        "relationship_completeness_verified": False,
        "audio_byte_hashes_verified": False, "real_data_accessed": False,
        "real_metadata_accessed": False, "noise_metadata_accessed": False,
        "scores_accessed": False, "real_data_queries_used": 0, "real_data_query_budget": 0,
        "metadata_access_authorised": False, "research_execution_authorised": False,
        "research_method_adopted": False, "confidence_intervals_computed": False,
        "scientific_acceptance_evaluated": False, "groups_inferred_or_repaired": False,
        "availability_note": "Complete generated support means arithmetic eligibility over the declared synthetic topology only. Empty relation lists do not prove absence of dependence. The canonical hash binds a normalized in-memory fixture, not sidecar/audio bytes. Declarations establish neither real independence, provenance nor access authority.",
    }
    return GeneratedMetadataReview(_canonical(report))
