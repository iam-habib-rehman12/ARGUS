"""Generated metadata boundary, unresolved topology and immutable receipts."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from argus.evaluation.generated_resampling_feasibility import REQUIRED_CELLS, analyze_generated_support
from argus.governance import b5_generated_metadata as metadata


def parent(index, *, unit=0, section="00", label="normal"):
    return {
        "parent_id": f"synthetic:parent:{index}", "role": "model_selection_source",
        "domain": "source", "section": section, "label": label,
        "recording_id": f"synthetic:recording:{index}",
        "session_id": f"synthetic:session:{unit}", "machine_id": f"synthetic:machine:{unit}",
        "proposed_unit_id": f"synthetic:unit:{unit}",
        "evidence_refs": [f"synthetic:evidence:{index}"], "relations": [],
    }


def complete():
    return {
        "schema_version": 1, "mode": metadata.MODE,
        "parents": [parent(f"{unit}:{cell}", unit=unit, section=cell.split(":")[0], label=cell.split(":")[1])
                    for unit in range(2) for cell in REQUIRED_CELLS],
    }


def relation(other, kind="alias", evidence="synthetic:evidence:relation"):
    return {"other_parent_id": other["parent_id"], "kind": kind, "evidence_ref": evidence}


def snapshot_parent(report, parent_id):
    return next(row for row in report["metadata_snapshot"]["parents"] if row["parent_id"] == parent_id)


def test_complete_generated_topology_preserves_whole_units_across_all_cells_without_claims():
    snapshot = metadata.review_generated_metadata(complete())
    report = snapshot.to_dict()
    assert report["generated_support_complete"] is True
    assert report["status"] == "GENERATED_SUPPORT_AVAILABLE"
    assert report["parent_count"] == 12
    assert report["required_cell_counts"] == {cell: 2 for cell in REQUIRED_CELLS}
    assert report["support_units"] == {f"synthetic:unit:{unit}": list(REQUIRED_CELLS) for unit in range(2)}
    assert report["proposed_unit_cell_counts"] == {
        f"synthetic:unit:{unit}": {cell: 1 for cell in REQUIRED_CELLS} for unit in range(2)
    }
    feasibility = analyze_generated_support(report["support_units"], replicates=20000)
    assert feasibility["single_draw_missing_any_cell_probability_exact"]["numerator"] == "0"
    assert not report["unknowns_by_parent"] and not report["contradictions"] and not report["blockers"]
    for field in ("lineage_evidence_authenticated", "real_unit_independence_verified",
                  "relationship_completeness_verified", "audio_byte_hashes_verified",
                  "real_metadata_accessed", "noise_metadata_accessed", "real_data_accessed",
                  "scores_accessed", "metadata_access_authorised", "research_execution_authorised",
                  "research_method_adopted", "confidence_intervals_computed",
                  "scientific_acceptance_evaluated", "groups_inferred_or_repaired"):
        assert report[field] is False
    assert report["real_data_queries_used"] == report["real_data_query_budget"] == 0
    assert snapshot.sha256 == hashlib.sha256(snapshot.report_json.encode()).hexdigest()


@pytest.mark.parametrize("role", ["normal_validation_source", "reserved_target_adaptation_normal",
                                  "final_source_test", "final_target_test",
                                  "model_train_source_normal", "threshold_calibration_source"])
def test_protected_and_nonselection_roles_reject_before_other_values(role):
    payload = complete()
    payload["parents"][0]["role"] = role
    payload["parents"][0]["evidence_refs"] = object()
    with pytest.raises(ValueError, match="Only model_selection_source"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("domain", ["target", None, True])
def test_non_source_domains_reject(domain):
    payload = complete()
    payload["parents"][0]["domain"] = domain
    with pytest.raises(ValueError, match="Only model_selection_source"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("extra", ["path", "waveform", "scores", "audio_sha256", "sample_bounds"])
def test_extra_content_fields_reject(extra):
    payload = complete()
    payload["parents"][0][extra] = "data/forbidden.wav"
    with pytest.raises(ValueError, match="allowlist exactly"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("change", ["bool_schema", "wrong_schema", "enabled_mode", "extra_path",
                                   "no_parents", "too_many_parents", "tuple_parents", "missing_field"])
def test_schema_and_generated_resource_limits_reject(change):
    payload = complete()
    if change == "bool_schema":
        payload["schema_version"] = True
    elif change == "wrong_schema":
        payload["schema_version"] = 2
    elif change == "enabled_mode":
        payload["mode"] = "real_metadata_access"
    elif change == "extra_path":
        payload["path"] = "data/forbidden.json"
    elif change == "no_parents":
        payload["parents"] = []
    elif change == "too_many_parents":
        payload["parents"] *= metadata.MAX_GENERATED_PARENTS + 1
    elif change == "tuple_parents":
        payload["parents"] = tuple(payload["parents"])
    else:
        payload["parents"][0].pop("recording_id")
    with pytest.raises(ValueError):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("identifier", ["real-parent", "synthetic:", "synthetic:/audio.wav",
                                       "synthetic:C:\\audio.wav", "synthetic:two words",
                                       "synthetic:new\nline", None, True, "synthetic:" + "a" * 160])
def test_real_pathlike_empty_and_unbounded_parent_identifiers_reject(identifier):
    payload = complete()
    payload["parents"][0]["parent_id"] = identifier
    with pytest.raises(ValueError, match="distinct opaque synthetic"):
        metadata.review_generated_metadata(payload)


def test_duplicate_parent_ids_reject_even_if_other_fields_differ():
    payload = complete()
    payload["parents"][1]["parent_id"] = payload["parents"][0]["parent_id"]
    with pytest.raises(ValueError, match="distinct opaque synthetic"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("field", ["recording_id", "session_id", "machine_id", "proposed_unit_id"])
def test_nonsynthetic_lineage_cannot_become_generated_evidence(field):
    payload = complete()
    payload["parents"][0][field] = "machine-real"
    with pytest.raises(ValueError, match="null or opaque synthetic"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("field", ["recording_id", "session_id", "machine_id", "proposed_unit_id", "evidence_refs"])
def test_unknown_lineage_group_and_missing_evidence_remain_explicit_and_block_support(field):
    payload = complete()
    row = payload["parents"][0]
    row[field] = [] if field == "evidence_refs" else None
    report = metadata.review_generated_metadata(payload).to_dict()
    assert report["unknowns_by_parent"][row["parent_id"]] == [field]
    assert snapshot_parent(report, row["parent_id"])[field] == row[field]
    assert report["generated_support_complete"] is False and report["support_units"] is None
    assert "unknown_lineage_group_or_evidence" in report["blockers"]
    assert report["groups_inferred_or_repaired"] is False
    if field == "proposed_unit_id":
        assert report["unassigned_proposed_unit_parent_count"] == 1


@pytest.mark.parametrize("field", ["recording_id", "session_id", "machine_id"])
def test_known_dependence_spanning_proposed_units_blocks_without_merging(field):
    payload = complete()
    first, other = payload["parents"][0], payload["parents"][6]
    other[field] = first[field]
    report = metadata.review_generated_metadata(payload).to_dict()
    conflicts = [item for item in report["contradictions"] if item["lineage_field"] == field]
    assert len(conflicts) == 1
    assert conflicts[0]["kind"] == "known_lineage_spans_proposed_units"
    assert conflicts[0]["proposed_unit_ids"] == ["synthetic:unit:0", "synthetic:unit:1"]
    assert report["proposed_unit_count"] == 2 and report["support_units"] is None
    assert snapshot_parent(report, other["parent_id"])[field] == first[field]


@pytest.mark.parametrize("kind", sorted(metadata.RELATION_KINDS))
def test_declared_relation_spanning_units_blocks_with_its_evidence(kind):
    payload = complete()
    first, other = payload["parents"][0], payload["parents"][6]
    first["relations"] = [relation(other, kind)]
    first["evidence_refs"].append("synthetic:evidence:relation")
    report = metadata.review_generated_metadata(payload).to_dict()
    assert report["support_units"] is None
    assert report["contradictions"] == [{
        "kind": "relation_spans_proposed_units", "parent_id": first["parent_id"],
        "other_parent_id": other["parent_id"], "relation_kind": kind,
        "evidence_ref": "synthetic:evidence:relation",
        "proposed_unit_ids": ["synthetic:unit:0", "synthetic:unit:1"],
    }]


def test_relation_inside_whole_unit_is_preserved_without_inferring_completeness():
    payload = complete()
    first, other = payload["parents"][0], payload["parents"][1]
    first["relations"] = [relation(other)]
    first["evidence_refs"].append("synthetic:evidence:relation")
    report = metadata.review_generated_metadata(payload).to_dict()
    assert report["generated_support_complete"] is True
    assert snapshot_parent(report, first["parent_id"])["relations"] == first["relations"]
    assert report["relationship_completeness_verified"] is False


def test_dangling_relation_and_missing_relation_evidence_are_reported_as_contradictions():
    payload = complete()
    row = payload["parents"][0]
    row["relations"] = [relation({"parent_id": "synthetic:parent:absent"})]
    report = metadata.review_generated_metadata(payload).to_dict()
    assert {item["kind"] for item in report["contradictions"]} == {
        "dangling_relation_endpoint", "relation_evidence_not_declared",
    }
    assert report["support_units"] is None
    assert report["required_cell_counts"] == {cell: 2 for cell in REQUIRED_CELLS}


@pytest.mark.parametrize("change", ["unknown_kind", "real_endpoint", "path_evidence", "extra_field",
                                   "duplicate", "self_relation", "too_many", "tuple_list"])
def test_malformed_relations_reject(change):
    payload = complete()
    row, other = payload["parents"][0], payload["parents"][1]
    edge = relation(other)
    row["relations"] = [edge]
    if change == "unknown_kind":
        edge["kind"] = "unrelated"
    elif change == "real_endpoint":
        edge["other_parent_id"] = "real:parent"
    elif change == "path_evidence":
        edge["evidence_ref"] = "data/evidence.json"
    elif change == "extra_field":
        edge["path"] = "data/audio.wav"
    elif change == "duplicate":
        row["relations"].append(dict(edge))
    elif change == "self_relation":
        edge["other_parent_id"] = row["parent_id"]
    elif change == "too_many":
        row["relations"] *= metadata.MAX_RELATIONS_PER_PARENT + 1
    else:
        row["relations"] = tuple(row["relations"])
    with pytest.raises(ValueError):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("refs", [["real:evidence"], ["synthetic:evidence:a"] * 2,
                                  ["synthetic:evidence:a"] * 33, ("synthetic:evidence:a",)])
def test_malformed_or_unbounded_evidence_references_reject(refs):
    payload = complete()
    payload["parents"][0]["evidence_refs"] = refs
    with pytest.raises(ValueError, match="Evidence references"):
        metadata.review_generated_metadata(payload)


@pytest.mark.parametrize("section,label", [("03", "normal"), ("00", "unknown"), (0, "normal"), ("00", True)])
def test_invalid_section_or_class_rejects_without_omitting_a_cell(section, label):
    payload = complete()
    payload["parents"][0].update(section=section, label=label)
    with pytest.raises(ValueError, match="explicit required section and class"):
        metadata.review_generated_metadata(payload)


def test_original_missing_cell_blocks_support_without_creating_or_renormalizing_it():
    payload = complete()
    missing = REQUIRED_CELLS[-1]
    payload["parents"] = [row for row in payload["parents"] if f"{row['section']}:{row['label']}" != missing]
    report = metadata.review_generated_metadata(payload).to_dict()
    assert report["original_missing_cells"] == [missing]
    assert report["required_cell_counts"][missing] == 0
    assert set(report["required_cell_counts"]) == set(REQUIRED_CELLS)
    assert report["support_units"] is None
    assert "original_required_cell_absent" in report["blockers"]


@pytest.mark.parametrize("unit_count", [1, 65])
def test_generated_unit_count_bounds_do_not_establish_a_real_sample_size_rule(unit_count):
    payload = {"schema_version": 1, "mode": metadata.MODE, "parents": [
        parent(index, unit=index % unit_count, section=REQUIRED_CELLS[index % 6].split(":")[0],
               label=REQUIRED_CELLS[index % 6].split(":")[1]) for index in range(max(6, unit_count))
    ]}
    report = metadata.review_generated_metadata(payload).to_dict()
    assert report["proposed_unit_count"] == unit_count
    assert report["support_units"] is None
    assert "generated_unit_count_outside_2_to_64" in report["blockers"]
    assert report["real_unit_independence_verified"] is False


def test_opaque_proposed_group_names_are_preserved_but_not_silently_relabelled_for_feasibility():
    payload = complete()
    payload["parents"][0]["proposed_unit_id"] = "synthetic:group:example"
    report = metadata.review_generated_metadata(payload).to_dict()
    assert snapshot_parent(report, payload["parents"][0]["parent_id"])["proposed_unit_id"] == "synthetic:group:example"
    assert report["unsupported_feasibility_unit_ids"] == ["synthetic:group:example"]
    assert "unsupported_feasibility_unit_identifier" in report["blockers"]
    assert report["support_units"] is None


def test_snapshot_is_immutable_and_input_and_output_mutations_cannot_change_it():
    payload = complete()
    before = deepcopy(payload)
    snapshot = metadata.review_generated_metadata(payload)
    original_json, original_hash = snapshot.report_json, snapshot.sha256
    assert payload == before
    payload["parents"][0]["evidence_refs"].append("synthetic:evidence:later")
    returned = snapshot.to_dict()
    returned["metadata_snapshot"]["parents"][0]["relations"].append({"path": "data/forbidden.wav"})
    returned["support_units"].clear()
    assert snapshot.report_json == original_json and snapshot.sha256 == original_hash
    assert snapshot.to_dict() != returned
    with pytest.raises(FrozenInstanceError):
        snapshot.report_json = "changed"


def test_canonical_snapshot_is_order_invariant_and_binds_metadata_changes():
    payload = complete()
    row, other = payload["parents"][0], payload["parents"][1]
    row["evidence_refs"] += ["synthetic:evidence:relation", "synthetic:evidence:other"]
    row["relations"] = [relation(other), relation(other, "related_channel", "synthetic:evidence:other")]
    ordered = metadata.review_generated_metadata(payload)
    reversed_payload = deepcopy(payload)
    reversed_payload["parents"].reverse()
    for row in reversed_payload["parents"]:
        row["evidence_refs"].reverse()
        row["relations"].reverse()
    reordered = metadata.review_generated_metadata(reversed_payload)
    assert reordered == ordered
    normalized = ordered.to_dict()["metadata_snapshot"]
    expected = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert ordered.to_dict()["input_canonical_sha256"] == expected
    reversed_payload["parents"][0]["recording_id"] = "synthetic:recording:changed"
    changed = metadata.review_generated_metadata(reversed_payload)
    assert changed.sha256 != ordered.sha256
    assert changed.to_dict()["input_canonical_sha256"] != expected


def test_in_memory_review_performs_no_file_io_and_accepts_no_file_argument():
    payload = complete()
    with patch("builtins.open", side_effect=AssertionError("Unexpected file read")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected metadata read")), \
            patch.object(Path, "read_text", side_effect=AssertionError("Unexpected metadata read")):
        assert metadata.review_generated_metadata(payload).to_dict()["generated_support_complete"]
    with pytest.raises(TypeError):
        metadata.review_generated_metadata(payload, path="data/forbidden.json")
    with pytest.raises(ValueError):
        metadata.review_generated_metadata(Path("data/forbidden.json"))
