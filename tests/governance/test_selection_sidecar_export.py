"""ADMIN buffer projection checks with generated CSVs, never real split content."""

import csv
from dataclasses import FrozenInstanceError
import hashlib
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from argus.data.split import SPLIT_COLUMNS
from argus.governance import selection_sidecar_export as export
from argus.governance.selection_metadata import parse_selection_metadata


def selected(index="one", *, section="00", label="normal"):
    return {
        "file_id": f"generated-selected-{index}", "relative_path": f"selected-path-{index}.wav",
        "file_sha256": f"selected-audio-hash-not-forwarded-{index}", "section": section, "domain": "source",
        "provided_partition": "source_test", "task_role": "test", "condition_label": label,
        "parent_recording_lineage": f"upstream-lineage-not-mapped-{index}", "exact_duplicate_group_id": "none",
        "split_role": "model_selection_source", "access_class": "development",
        "assignment_stratum": f"not-forwarded-stratum-{index}", "assignment_rank": "1",
        "assignment_key": f"not-forwarded-assignment-{index}",
    }


def nonselected(role="final_source_test", sentinel="NONSELECTED_PRIVATE_SENTINEL"):
    row = {column: f"{sentinel}-{column}" for column in SPLIT_COLUMNS}
    row["split_role"] = role
    return row


def encode(rows, *, header=SPLIT_COLUMNS, newline="\n"):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=header, lineterminator=newline)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def canonical_hash(raw):
    return hashlib.sha256(raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()


def prepare(rows):
    raw = encode(rows)
    return export.prepare_selection_sidecar_export(raw, canonical_hash(raw), "generated-administrative-provenance")


def test_administrative_projection_contains_only_selected_approved_fields_and_explicit_unknowns():
    row = selected(label="anomaly")
    result = prepare([nonselected(), row, nonselected("normal_validation_source", "SECOND_PRIVATE_SENTINEL")])
    payload = result.to_dict()
    sidecar, receipt = payload["sidecar"], payload["producer_receipt"]
    assert set(sidecar) == {"schema_version", "parents", "provenance_refs"}
    assert len(sidecar["parents"]) == receipt["selected_parent_count"] == 1
    parent = sidecar["parents"][0]
    assert parent["parent_id"] == row["file_id"] and parent["label"] == "anomaly"
    assert parent["domain"] == "source" and parent["role"] == "model_selection_source"
    for field in ("recording_id", "session_id", "machine_id", "proposed_unit_id"):
        assert parent[field] is None
    assert parent["relations"] == []
    assert "generated-administrative-provenance" in parent["evidence_refs"]
    assert any(row["file_id"] in reference for reference in parent["evidence_refs"])
    rendered = result.sidecar_bytes.decode("utf-8") + result.producer_receipt_json
    for private in ("NONSELECTED_PRIVATE_SENTINEL", "SECOND_PRIVATE_SENTINEL", "final_source_test", "normal_validation_source",
                    row["relative_path"], row["file_sha256"], row["parent_recording_lineage"], row["assignment_key"]):
        assert private not in rendered
    assert set(receipt).isdisjoint({"total_row_count", "nonselected_row_count", "protected_row_count", "role_counts"})
    assert receipt["access_permission_granted_by_codec"] is False
    assert receipt["administrative_access_authority_authenticated"] is False
    assert receipt["independence_verified"] is False
    assert "protected_metadata_unread" not in receipt
    assert "administratively parsed" in receipt["source_handling_note"]
    assert parse_selection_metadata(result.sidecar_bytes).to_dict()["parent_count"] == 1


@pytest.mark.parametrize("role", ["model_train_source_normal", "normal_validation_source", "threshold_calibration_source",
                                  "reserved_target_adaptation_normal", "final_source_test", "final_target_test"])
def test_nonselected_values_are_not_interpreted_or_forwarded_after_routing(role):
    result = prepare([nonselected(role), selected()])
    assert "NONSELECTED_PRIVATE_SENTINEL" not in result.sidecar_bytes.decode("utf-8")
    assert "NONSELECTED_PRIVATE_SENTINEL" not in result.producer_receipt_json
    assert result.to_dict()["producer_receipt"]["selected_parent_count"] == 1


def test_actual_selected_counts_are_not_manufactured_from_configured_counts_or_nonselected_population():
    selected_rows = [selected(index, section=("00", "01", "02")[index], label="anomaly") for index in range(3)]
    few = prepare([nonselected(), *selected_rows])
    many = prepare([*(nonselected(sentinel=f"IGNORED_{index}") for index in range(101)), *selected_rows])
    assert few.sidecar_bytes != many.sidecar_bytes  # Whole shared-source provenance digest changes.
    for result in (few, many):
        assert len(result.to_dict()["sidecar"]["parents"]) == 3
        assert result.to_dict()["producer_receipt"]["selected_parent_count"] == 3
        assert [row["parent_id"] for row in result.to_dict()["sidecar"]["parents"]] == sorted(row["file_id"] for row in selected_rows)
    assert [row["label"] for row in few.to_dict()["sidecar"]["parents"]] == ["anomaly"] * 3


def test_raw_and_canonical_hashes_follow_crlf_and_lone_cr_normalization():
    variants = [encode([selected(), nonselected()], newline=newline) for newline in ("\n", "\r\n", "\r")]
    expected = canonical_hash(variants[0])
    results = [export.prepare_selection_sidecar_export(raw, expected, "same-provenance") for raw in variants]
    assert len({result.sidecar_bytes for result in results}) == 1
    assert len({result.to_dict()["producer_receipt"]["source_raw_sha256"] for result in results}) == 3
    for raw, result in zip(variants, results):
        receipt = result.to_dict()["producer_receipt"]
        assert receipt["source_canonical_lf_sha256"] == expected
        assert receipt["source_raw_sha256"] == hashlib.sha256(raw).hexdigest()
        assert receipt["source_byte_count"] == len(raw)
        assert receipt["sidecar_sha256"] == hashlib.sha256(result.sidecar_bytes).hexdigest()


def test_expected_hash_mismatch_stops_before_csv_projection():
    raw = encode([selected()])
    with patch.object(export.csv, "reader", side_effect=AssertionError("Wrong shared source parsed")), \
            pytest.raises(ValueError, match="canonical SHA-256 differs"):
        export.prepare_selection_sidecar_export(raw, "0" * 64, "provenance")


@pytest.mark.parametrize("expected", [None, True, "", "g" * 64, "A" * 64, "a" * 63])
def test_malformed_hash_declarations_reject(expected):
    with pytest.raises(ValueError, match="expected canonical SHA-256"):
        export.prepare_selection_sidecar_export(encode([selected()]), expected, "provenance")


@pytest.mark.parametrize("provenance", [None, "", "  ", True, "reference\nline"])
def test_missing_or_malformed_provenance_reject(provenance):
    raw = encode([selected()])
    with pytest.raises(ValueError, match="opaque provenance"):
        export.prepare_selection_sidecar_export(raw, canonical_hash(raw), provenance)


@pytest.mark.parametrize("raw", [b"", "csv-text", bytearray(b"csv-text")])
def test_codec_requires_nonempty_immutable_bytes(raw):
    with pytest.raises(ValueError, match="nonempty bytes"):
        export.prepare_selection_sidecar_export(raw, "0" * 64, "provenance")


def test_software_byte_capacity_rejects_before_decoding_or_parsing(monkeypatch):
    assert export.MAX_SPLIT_BYTES == 64 * 1024 * 1024
    monkeypatch.setattr(export, "MAX_SPLIT_BYTES", 4)
    with patch.object(export.csv, "reader", side_effect=AssertionError("Oversize buffer parsed")), \
            pytest.raises(ValueError, match="software capacity"):
        export.prepare_selection_sidecar_export(b"12345", "0" * 64, "provenance")


def test_invalid_utf8_rejects_before_csv_projection():
    with pytest.raises(ValueError, match="UTF-8 CSV"):
        export.prepare_selection_sidecar_export(b"\xff", "0" * 64, "provenance")


@pytest.mark.parametrize("change", ["missing_header", "duplicate_header", "reordered_header", "extra_header",
                                   "missing_row_field", "extra_row_field", "blank_row", "unclosed_quote"])
def test_exact_csv_header_width_and_syntax_are_required(change):
    raw = encode([selected()])
    lines = raw.decode("utf-8").splitlines()
    if change == "missing_header":
        raw = (lines[1] + "\n").encode()
    elif change == "duplicate_header":
        fields = lines[0].split(",")
        fields[0] = fields[1]
        raw = (",".join(fields) + "\n" + lines[1] + "\n").encode()
    elif change == "reordered_header":
        fields = lines[0].split(",")
        fields[0], fields[1] = fields[1], fields[0]
        raw = (",".join(fields) + "\n" + lines[1] + "\n").encode()
    elif change == "extra_header":
        raw = (lines[0] + ",extra\n" + lines[1] + ",value\n").encode()
    elif change == "missing_row_field":
        raw = (lines[0] + "\n" + ",".join(lines[1].split(",")[:-1]) + "\n").encode()
    elif change == "extra_row_field":
        raw = (lines[0] + "\n" + lines[1] + ",extra\n").encode()
    elif change == "blank_row":
        raw += b"\n"
    else:
        raw = (lines[0] + '\n"unclosed').encode()
    with pytest.raises(ValueError):
        export.prepare_selection_sidecar_export(raw, canonical_hash(raw), "provenance")


@pytest.mark.parametrize("field,value", [("domain", "target"), ("section", "03"), ("condition_label", ""),
                                        ("condition_label", "unknown"), ("provided_partition", "train"),
                                        ("task_role", "train"), ("access_class", "fit")])
def test_selected_role_and_condition_semantics_reject(field, value):
    row = selected()
    row[field] = value
    with pytest.raises(ValueError, match="source-selection role/condition"):
        prepare([row, nonselected()])


@pytest.mark.parametrize("role", ["", "unknown_role", "model_selection_source "])
def test_unknown_or_blank_routing_roles_cannot_silently_disappear(role):
    row = nonselected()
    row["split_role"] = role
    with pytest.raises(ValueError, match="routing role"):
        prepare([row, selected()])


@pytest.mark.parametrize("parent_id", ["", "  ", "id\nline"])
def test_selected_parent_identities_require_opaque_nonempty_values(parent_id):
    row = selected()
    row["file_id"] = parent_id
    with pytest.raises(ValueError, match="distinct opaque"):
        prepare([row])


def test_duplicate_selected_id_rejects_even_when_labels_differ():
    first, second = selected(label="normal"), selected(label="anomaly")
    with pytest.raises(ValueError, match="distinct opaque"):
        prepare([first, nonselected(), second])


def test_empty_selection_rejects_without_manufacturing_parents():
    with pytest.raises(ValueError, match="no source-selection rows"):
        prepare([nonselected(), nonselected("reserved_target_adaptation_normal")])


def test_quoted_selected_identity_is_projected_verbatim_without_filename_semantics():
    row = selected()
    row["file_id"] = "generated, opaque Ω identity"
    result = prepare([row])
    assert result.to_dict()["sidecar"]["parents"][0]["parent_id"] == row["file_id"]
    assert result.to_dict()["sidecar"]["parents"][0]["recording_id"] is None


def test_no_file_or_evidence_io_occurs_in_administrative_buffer_codec():
    raw = encode([selected(), nonselected()])
    expected = canonical_hash(raw)
    with patch("builtins.open", side_effect=AssertionError("Unexpected upstream/output open")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected content read")), \
            patch.object(Path, "read_text", side_effect=AssertionError("Unexpected content read")), \
            patch.object(Path, "write_bytes", side_effect=AssertionError("Unexpected output write")):
        result = export.prepare_selection_sidecar_export(raw, expected, "https://example.invalid/opaque-provenance")
    receipt = result.to_dict()["producer_receipt"]
    assert receipt["upstream_file_io_performed_by_codec"] is False
    assert receipt["output_file_io_performed_by_codec"] is False
    assert receipt["evidence_references_followed"] is False


def test_export_outputs_and_fresh_dictionary_snapshots_are_immutable():
    result = prepare([selected(), nonselected()])
    before_bytes, before_receipt = result.sidecar_bytes, result.producer_receipt_json
    returned = result.to_dict()
    returned["sidecar"]["parents"].clear()
    returned["producer_receipt"]["selected_parent_count"] = 999
    assert result.sidecar_bytes == before_bytes and result.producer_receipt_json == before_receipt
    assert result.to_dict() != returned
    with pytest.raises(FrozenInstanceError):
        result.sidecar_bytes = b"changed"


def test_supplied_provenance_equal_to_derived_reference_remains_one_opaque_reference():
    raw = encode([selected()])
    expected = canonical_hash(raw)
    provenance = f"administrative-shared-split-canonical-sha256:{expected}"
    result = export.prepare_selection_sidecar_export(raw, expected, provenance)
    assert result.to_dict()["sidecar"]["provenance_refs"] == [provenance]
