"""Parse one supplied selection-metadata buffer; no I/O or access authority.

The byte capacity bounds parser memory, not cohort adequacy. Metadata
declarations and their byte digest do not verify audio or independent units.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math

MAX_SIDECAR_BYTES = 16 * 1024 * 1024
SECTIONS = ("00", "01", "02")
REQUIRED_CELLS = tuple(f"{section}:{label}" for section in SECTIONS for label in ("normal", "anomaly"))
LINEAGE_FIELDS = ("recording_id", "session_id", "machine_id")
PARENT_FIELDS = frozenset({
    "parent_id", "role", "domain", "section", "label", *LINEAGE_FIELDS,
    "proposed_unit_id", "evidence_refs", "relations",
})
RELATION_FIELDS = frozenset({"other_parent_id", "kind", "evidence_ref"})
RELATION_KINDS = frozenset({
    "alias", "overlapping_excerpt", "related_channel", "temporal_dependence",
})


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _opaque(value) -> bool:
    return (type(value) is str and bool(value.strip())
            and all(ord(character) >= 32 and ord(character) != 127 for character in value))


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate sidecar JSON key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ValueError("Non-finite sidecar JSON value")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Non-finite sidecar JSON value")
    return parsed


def _references(value, *, allow_empty: bool, name: str) -> list[str]:
    if (type(value) is not list or (not value and not allow_empty)
            or any(not _opaque(reference) for reference in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{name} must contain distinct opaque references")
    return sorted(value)


@dataclass(frozen=True)
class SelectionMetadataReport:
    """Immutable serialized report; dictionary reads return fresh snapshots."""

    report_json: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.report_json.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return json.loads(self.report_json)


def parse_selection_metadata(raw: bytes) -> SelectionMetadataReport:
    """Strictly parse actual supplied bytes without reading referenced content.

    All counts concern declared metadata parents. Known lineage and relation
    edges are checked against caller-declared units, never used to invent or
    repair units. Unknowns and conflicts are reportable structural findings;
    they do not enable inference or authorize any later content access.
    """
    if type(raw) is not bytes or not raw or len(raw) > MAX_SIDECAR_BYTES:
        raise ValueError("Sidecar requires a nonempty bytes buffer within parser capacity")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                             parse_constant=_reject_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Sidecar must contain valid UTF-8 JSON") from error
    if (type(payload) is not dict or set(payload) != {"schema_version", "parents", "provenance_refs"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or type(payload["parents"]) is not list or not payload["parents"]):
        raise ValueError("Sidecar fields must match the selection-metadata schema")
    provenance_refs = _references(payload["provenance_refs"], allow_empty=False, name="Provenance references")
    parents = []
    seen = set()
    for row in payload["parents"]:
        if type(row) is not dict or set(row) != PARENT_FIELDS:
            raise ValueError("Parent fields must match the selection-metadata allowlist")
        if (type(row["role"]) is not str or row["role"] != "model_selection_source"
                or type(row["domain"]) is not str or row["domain"] != "source"):
            raise ValueError("Only model_selection_source source declarations are permitted")
        if not _opaque(row["parent_id"]) or row["parent_id"] in seen:
            raise ValueError("Parent identities must be distinct opaque strings")
        seen.add(row["parent_id"])
        if (type(row["section"]) is not str or row["section"] not in SECTIONS
                or type(row["label"]) is not str or row["label"] not in ("normal", "anomaly")):
            raise ValueError("Parent section/class must belong to the required grid")
        if any(row[field] is not None and not _opaque(row[field])
               for field in (*LINEAGE_FIELDS, "proposed_unit_id")):
            raise ValueError("Lineage and proposed units require opaque strings or explicit nulls")
        refs = _references(row["evidence_refs"], allow_empty=True, name="Parent evidence references")
        if type(row["relations"]) is not list:
            raise ValueError("Parent relations must be a list")
        relations = []
        relation_keys = set()
        for relation in row["relations"]:
            if (type(relation) is not dict or set(relation) != RELATION_FIELDS
                    or not _opaque(relation["other_parent_id"])
                    or type(relation["kind"]) is not str or relation["kind"] not in RELATION_KINDS
                    or not _opaque(relation["evidence_ref"])):
                raise ValueError("Relation fields, kind, endpoint and evidence must be explicit")
            key = tuple(relation[field] for field in ("other_parent_id", "kind", "evidence_ref"))
            if key in relation_keys or relation["other_parent_id"] == row["parent_id"]:
                raise ValueError("Relations must be distinct and cannot reference their own parent")
            relation_keys.add(key)
            relations.append(dict(relation))
        parents.append({
            **{field: row[field] for field in PARENT_FIELDS - {"evidence_refs", "relations"}},
            "evidence_refs": refs, "relations": sorted(relations, key=_canonical),
        })
    parents.sort(key=lambda row: row["parent_id"])
    snapshot = {"schema_version": 1, "parents": parents, "provenance_refs": provenance_refs}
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
            detail = {"parent_id": row["parent_id"], "other_parent_id": relation["other_parent_id"],
                      "relation_kind": relation["kind"], "evidence_ref": relation["evidence_ref"]}
            if relation["evidence_ref"] not in row["evidence_refs"]:
                contradictions.append({**detail, "kind": "relation_evidence_not_declared"})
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
    missing = [cell for cell in REQUIRED_CELLS if not cell_counts[cell]]
    reconciled = not (unknowns or contradictions or missing)
    report = {
        "schema_version": 1, "record_kind": "selection_metadata_structural_report",
        "status": "STRUCTURAL_DECLARATIONS_RECONCILED" if reconciled else "STRUCTURAL_DECLARATIONS_UNRESOLVED",
        "sidecar_sha256": hashlib.sha256(raw).hexdigest(), "sidecar_byte_count": len(raw),
        "metadata_canonical_sha256": hashlib.sha256(_canonical(snapshot).encode("utf-8")).hexdigest(),
        "metadata_snapshot": snapshot, "parent_count": len(parents),
        "required_cell_counts": cell_counts, "original_missing_cells": missing,
        "proposed_unit_count": len(support), "proposed_unit_support": support,
        "proposed_unit_cell_counts": {unit: {cell: counts[cell] for cell in REQUIRED_CELLS}
                                    for unit, counts in sorted(unit_cell_counts.items())},
        "unassigned_proposed_unit_parent_count": sum(row["proposed_unit_id"] is None for row in parents),
        "unknowns_by_parent": unknowns, "contradictions": contradictions,
        "declarations_reconciled": reconciled, "evidence_kind": "sidecar_metadata_declarations_only",
        "authority_authenticated": False, "provenance_evidence_authenticated": False,
        "real_unit_independence_verified": False, "relationship_completeness_verified": False,
        "audio_byte_hashes_verified": False, "groups_inferred_or_repaired": False,
        "feasibility_probabilities_computed": False, "confidence_intervals_computed": False,
        "scientific_acceptance_evaluated": False, "research_authority_granted_by_parser": False,
        "evidence_note": "Counts concern declared metadata parents. The sidecar digest verifies only supplied bytes; declarations do not establish audio identity, independence, relationship completeness or access authority. No referenced content is opened.",
    }
    return SelectionMetadataReport(_canonical(report))
