"""Strict real-format parser checks using only generated metadata declarations."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from argus.governance import selection_metadata as metadata


def parent(index, *, unit="unit-A", section="00", label="normal"):
    return {
        "parent_id": f"generated-parent-{index}", "role": "model_selection_source", "domain": "source",
        "section": section, "label": label, "recording_id": f"generated-recording-{index}",
        "session_id": f"declared-session-{unit}", "machine_id": f"declared-machine-{unit}",
        "proposed_unit_id": unit, "evidence_refs": [f"opaque-evidence-{index}"], "relations": [],
    }


def complete():
    return {"schema_version": 1, "provenance_refs": ["generated-producer-receipt"], "parents": [
        parent(f"{unit}-{cell}", unit=unit, section=cell.split(":")[0], label=cell.split(":")[1])
        for unit in ("unit-A", "unit-B") for cell in metadata.REQUIRED_CELLS
    ]}


def encode(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def parse(payload):
    return metadata.parse_selection_metadata(encode(payload)).to_dict()


def test_opaque_selection_declarations_preserve_full_support_without_authentication():
    payload = complete()
    raw = encode(payload)
    snapshot = metadata.parse_selection_metadata(raw)
    report = snapshot.to_dict()
    assert report["sidecar_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["sidecar_byte_count"] == len(raw)
    assert report["parent_count"] == 12
    assert report["required_cell_counts"] == {cell: 2 for cell in metadata.REQUIRED_CELLS}
    assert report["proposed_unit_support"] == {unit: list(metadata.REQUIRED_CELLS) for unit in ("unit-A", "unit-B")}
    assert report["proposed_unit_cell_counts"] == {unit: {cell: 1 for cell in metadata.REQUIRED_CELLS} for unit in ("unit-A", "unit-B")}
    assert report["declarations_reconciled"] is True
    assert not report["unknowns_by_parent"] and not report["contradictions"]
    for flag in ("authority_authenticated", "provenance_evidence_authenticated",
                 "real_unit_independence_verified", "relationship_completeness_verified",
                 "audio_byte_hashes_verified", "groups_inferred_or_repaired",
                 "feasibility_probabilities_computed", "confidence_intervals_computed",
                 "scientific_acceptance_evaluated", "research_authority_granted_by_parser"):
        assert report[flag] is False
    assert "real_data_accessed" not in report and "scores_accessed" not in report
    assert snapshot.sha256 == hashlib.sha256(snapshot.report_json.encode("utf-8")).hexdigest()


def test_single_declared_unit_and_missing_cells_are_reportable_without_sample_size_criteria():
    report = parse({"schema_version": 1, "parents": [parent("one")], "provenance_refs": ["receipt"]})
    assert report["parent_count"] == report["proposed_unit_count"] == 1
    assert report["original_missing_cells"] == list(metadata.REQUIRED_CELLS[1:])
    assert report["required_cell_counts"] == {cell: int(cell == "00:normal") for cell in metadata.REQUIRED_CELLS}
    assert report["proposed_unit_support"] == {"unit-A": ["00:normal"]}
    assert report["declarations_reconciled"] is False


def test_generated_parent_and_unit_limits_are_not_applied_to_real_format_parser():
    payload = {"schema_version": 1, "provenance_refs": ["generated-only-large-fixture"], "parents": [
        parent(index, unit=f"unit-{index}", section=metadata.REQUIRED_CELLS[index % 6].split(":")[0],
               label=metadata.REQUIRED_CELLS[index % 6].split(":")[1]) for index in range(385)
    ]}
    report = parse(payload)
    assert report["parent_count"] == report["proposed_unit_count"] == 385
    assert sum(report["required_cell_counts"].values()) == 385
    assert report["declarations_reconciled"] is True
    assert report["real_unit_independence_verified"] is False


@pytest.mark.parametrize("role", ["normal_validation_source", "reserved_target_adaptation_normal",
                                  "final_source_test", "final_target_test", "model_train_source_normal",
                                  "threshold_calibration_source"])
def test_protected_and_nonselection_roles_reject(role):
    payload = complete()
    payload["parents"][0]["role"] = role
    with pytest.raises(ValueError, match="Only model_selection_source"):
        parse(payload)


@pytest.mark.parametrize("domain", ["target", None, True])
def test_non_source_declarations_reject(domain):
    payload = complete()
    payload["parents"][0]["domain"] = domain
    with pytest.raises(ValueError, match="Only model_selection_source"):
        parse(payload)


@pytest.mark.parametrize("extra", ["scores", "path", "embedding", "threshold", "audio_sha256"])
def test_hidden_outcomes_or_content_fields_reject(extra):
    payload = complete()
    payload["parents"][0][extra] = "data/not-read.wav"
    with pytest.raises(ValueError, match="allowlist"):
        parse(payload)


@pytest.mark.parametrize("change", ["bool_version", "float_version", "wrong_version", "top_extra",
                                   "empty_parents", "missing_parent_field", "duplicate_parent"])
def test_schema_and_identity_errors_reject_without_filtering(change):
    payload = complete()
    if change == "bool_version":
        payload["schema_version"] = True
    elif change == "float_version":
        payload["schema_version"] = 1.0
    elif change == "wrong_version":
        payload["schema_version"] = 2
    elif change == "top_extra":
        payload["scores"] = [1, 2]
    elif change == "empty_parents":
        payload["parents"] = []
    elif change == "missing_parent_field":
        payload["parents"][0].pop("session_id")
    else:
        payload["parents"][1]["parent_id"] = payload["parents"][0]["parent_id"]
    with pytest.raises(ValueError):
        parse(payload)


@pytest.mark.parametrize("raw", [b'{"schema_version":1,"schema_version":1}',
                                 b'{"parents":[{"role":"a","role":"b"}]}',
                                 b'{"field":NaN}', b'{"field":Infinity}', b'{"field":-Infinity}',
                                 b'{"field":1e999}', b'not-json', b'"\xff"'])
def test_duplicate_keys_nonfinite_numbers_and_invalid_json_reject(raw):
    with pytest.raises(ValueError):
        metadata.parse_selection_metadata(raw)


@pytest.mark.parametrize("raw", [b"", "{}", bytearray(b"{}")])
def test_parser_requires_immutable_nonempty_bytes(raw):
    with pytest.raises(ValueError, match="bytes buffer"):
        metadata.parse_selection_metadata(raw)


def test_byte_capacity_rejects_before_json_processing(monkeypatch):
    assert metadata.MAX_SIDECAR_BYTES == 16 * 1024 * 1024
    monkeypatch.setattr(metadata, "MAX_SIDECAR_BYTES", 4)
    with patch.object(metadata.json, "loads", side_effect=AssertionError("buffer parsed beyond capacity")), \
            pytest.raises(ValueError, match="parser capacity"):
        metadata.parse_selection_metadata(b"12345")


@pytest.mark.parametrize("value", ["", "  ", None, True, "parent\nline"])
def test_malformed_parent_identities_reject(value):
    payload = complete()
    payload["parents"][0]["parent_id"] = value
    with pytest.raises(ValueError, match="distinct opaque"):
        parse(payload)


@pytest.mark.parametrize("field", ["recording_id", "session_id", "machine_id", "proposed_unit_id", "evidence_refs"])
def test_unknown_lineage_group_or_evidence_remains_explicit(field):
    payload = complete()
    row = payload["parents"][0]
    row[field] = [] if field == "evidence_refs" else None
    report = parse(payload)
    assert report["unknowns_by_parent"][row["parent_id"]] == [field]
    preserved = next(item for item in report["metadata_snapshot"]["parents"] if item["parent_id"] == row["parent_id"])
    assert preserved[field] == row[field]
    assert report["declarations_reconciled"] is False
    if field == "proposed_unit_id":
        assert report["unassigned_proposed_unit_parent_count"] == 1
    assert report["groups_inferred_or_repaired"] is False


@pytest.mark.parametrize("field", ["recording_id", "session_id", "machine_id"])
def test_shared_known_lineage_crossing_units_is_retained_as_conflict(field):
    payload = complete()
    left, right = payload["parents"][0], payload["parents"][6]
    right[field] = left[field]
    report = parse(payload)
    assert any(item["kind"] == "known_lineage_spans_proposed_units" and item["lineage_field"] == field
               for item in report["contradictions"])
    assert report["proposed_unit_count"] == 2
    assert report["declarations_reconciled"] is False
    assert report["groups_inferred_or_repaired"] is False


@pytest.mark.parametrize("kind", sorted(metadata.RELATION_KINDS))
def test_relation_crossing_declared_units_retains_evidence_and_blocks_reconciliation(kind):
    payload = complete()
    left, right = payload["parents"][0], payload["parents"][6]
    left["evidence_refs"].append("relationship-evidence")
    left["relations"] = [{"other_parent_id": right["parent_id"], "kind": kind, "evidence_ref": "relationship-evidence"}]
    report = parse(payload)
    assert report["contradictions"] == [{"kind": "relation_spans_proposed_units", "parent_id": left["parent_id"],
        "other_parent_id": right["parent_id"], "relation_kind": kind, "evidence_ref": "relationship-evidence",
        "proposed_unit_ids": ["unit-A", "unit-B"]}]


def test_relationship_inside_whole_unit_spanning_classes_remains_reconciled():
    payload = complete()
    left, right = payload["parents"][0], payload["parents"][1]
    left["evidence_refs"].append("relationship-evidence")
    left["relations"] = [{"other_parent_id": right["parent_id"], "kind": "alias", "evidence_ref": "relationship-evidence"}]
    report = parse(payload)
    assert report["declarations_reconciled"] is True
    assert not report["contradictions"]
    assert report["relationship_completeness_verified"] is False


def test_dangling_relation_and_undeclared_evidence_remain_explicit_findings():
    payload = complete()
    payload["parents"][0]["relations"] = [{"other_parent_id": "absent-parent", "kind": "alias", "evidence_ref": "undeclared"}]
    report = parse(payload)
    assert {item["kind"] for item in report["contradictions"]} == {"dangling_relation_endpoint", "relation_evidence_not_declared"}
    assert report["required_cell_counts"] == {cell: 2 for cell in metadata.REQUIRED_CELLS}


@pytest.mark.parametrize("change", ["unknown_kind", "extra_path", "blank_evidence", "duplicate_relation", "self_relation"])
def test_malformed_relations_reject(change):
    payload = complete()
    row = payload["parents"][0]
    edge = {"other_parent_id": payload["parents"][1]["parent_id"], "kind": "alias", "evidence_ref": "receipt"}
    row["relations"] = [edge]
    if change == "unknown_kind":
        edge["kind"] = "independent"
    elif change == "extra_path":
        edge["path"] = "data/not-read.wav"
    elif change == "blank_evidence":
        edge["evidence_ref"] = ""
    elif change == "duplicate_relation":
        row["relations"].append(dict(edge))
    else:
        edge["other_parent_id"] = row["parent_id"]
    with pytest.raises(ValueError):
        parse(payload)


@pytest.mark.parametrize("value", [[], "receipt", [""], ["receipt", "receipt"]])
def test_missing_or_malformed_top_level_provenance_rejects(value):
    payload = complete()
    payload["provenance_refs"] = value
    with pytest.raises(ValueError, match="Provenance references"):
        parse(payload)


def test_exact_byte_hash_differs_from_normalized_metadata_binding():
    payload = complete()
    first = metadata.parse_selection_metadata(encode(payload)).to_dict()
    pretty = metadata.parse_selection_metadata(json.dumps(payload, indent=2).encode("utf-8")).to_dict()
    assert first["sidecar_sha256"] != pretty["sidecar_sha256"]
    assert first["metadata_canonical_sha256"] == pretty["metadata_canonical_sha256"]
    normalized = json.dumps(first["metadata_snapshot"], sort_keys=True, separators=(",", ":"))
    assert first["metadata_canonical_sha256"] == hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def test_frozen_report_does_not_share_mutable_returned_metadata():
    payload = complete()
    before = deepcopy(payload)
    snapshot = metadata.parse_selection_metadata(encode(payload))
    before_json, before_hash = snapshot.report_json, snapshot.sha256
    returned = snapshot.to_dict()
    returned["metadata_snapshot"]["parents"][0]["evidence_refs"].append("changed")
    returned["proposed_unit_support"].clear()
    assert payload == before
    assert snapshot.report_json == before_json and snapshot.sha256 == before_hash
    assert snapshot.to_dict() != returned
    with pytest.raises(FrozenInstanceError):
        snapshot.report_json = "changed"


def test_opaque_references_and_identities_are_preserved_without_file_or_link_io():
    payload = complete()
    payload["provenance_refs"] = ["https://example.invalid/provenance", "D:\\not-read\\producer.json"]
    payload["parents"][0]["evidence_refs"] = ["https://example.invalid/evidence"]
    payload["parents"][0]["parent_id"] = "opaque parent identity Ω"
    raw = encode(payload)
    with patch("builtins.open", side_effect=AssertionError("Referenced content opened")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("Referenced content read")), \
            patch.object(Path, "read_text", side_effect=AssertionError("Referenced content read")):
        report = metadata.parse_selection_metadata(raw).to_dict()
    assert report["metadata_snapshot"]["provenance_refs"] == sorted(payload["provenance_refs"])
    assert any(row["parent_id"] == "opaque parent identity Ω" for row in report["metadata_snapshot"]["parents"])
