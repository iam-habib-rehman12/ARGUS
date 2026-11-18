"""Generated buffers for the administrative two-file projection boundary."""

import csv
from dataclasses import FrozenInstanceError, replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from argus.data.split import SPLIT_COLUMNS
from argus.governance import matched_reference_input_projection as projection


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def csv_bytes(columns, rows, newline="\n"):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns, lineterminator=newline)
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def canonical_sha(raw):
    return hashlib.sha256(raw.decode().replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest()


def machine_rows():
    rows = []
    for role in projection.MACHINE_ROLES:
        for section in ("00", "01", "02"):
            for label in (("normal", "anomaly") if role == "model_selection_source" else ("normal",)):
                identity = f"generated-{role}-{section}-{label}"
                row = dict.fromkeys(SPLIT_COLUMNS, "generated-declaration")
                row.update(file_id=identity, relative_path=f"data/raw/generated/{identity}.wav", file_sha256=digest(identity),
                           split_role=role, section=section, domain="source", condition_label=label,
                           provided_partition="train" if role == "model_train_source_normal" else "source_test",
                           task_role="train" if role == "model_train_source_normal" else "test",
                           access_class={"model_train_source_normal": "fit", "threshold_calibration_source": "calibration",
                                         "model_selection_source": "development"}[role],
                           parent_recording_lineage="unknown", exact_duplicate_group_id="none")
                rows.append(row)
    return rows


def project_machine(rows, newline="\n"):
    raw = csv_bytes(SPLIT_COLUMNS, rows, newline)
    return projection.project_machine_inputs(raw, expected_canonical_sha256=canonical_sha(raw),
                                             provenance_ref="generated-fixture-evidence")


@pytest.fixture
def archive_roles():
    return projection.ArchiveRoleBinding((digest("generated-train-archive"),),
                                         (digest("generated-eval-archive"),), digest("generated-role-config"))


def noise_row(archive, identity):
    row = dict.fromkeys(projection.DEMAND_AUDIT_COLUMNS, "generated-declaration")
    row.update(file_id=identity, source_version="generated-version", archive_sha256=archive,
               archive_name=f"generated-{archive}.zip", archive_relative_path=f"data/raw/generated/{archive}.zip",
               archive_member_path=f"generated-{identity}.wav", relative_path=f"data/raw/generated/{identity}.wav",
               expected_file_sha256=digest(identity), observed_file_sha256=digest(identity),
               expected_size_bytes="32044", observed_size_bytes="32044", expected_crc32="123456ab", observed_crc32="123456ab",
               integrity_status="verified", decode_status="ok", error_code="none", error_detail="none",
               container="WAV_RIFF", compression_type="NONE", compression_name="not compressed", sample_width_bytes="2",
               bit_depth="16", pcm_subtype="PCM_S16LE", sample_rate_hz="16000", channel_count="1", frame_count="16000",
               sample_count="16000", duration_seconds="1.000000000", decoded_audio_bytes="32000", peak_absolute="2048",
               peak_fraction_full_scale="0.062500000", rms="1024", rms_fraction_full_scale="0.031250000",
               digital_endpoint_hit="false", near_full_scale_candidate="false", silent_candidate="false", is_exact_duplicate="false",
               exact_duplicate_group_id="none", exact_duplicate_group_size="1", duplicate_across_archives="false",
               candidate_status="candidate_unreviewed", admitted_for_augmentation="false")
    return row


def noise_rows(roles):
    return [noise_row(roles.training_archive_sha256s[0], "generated-train-channel-01"),
            noise_row(roles.training_archive_sha256s[0], "generated-train-channel-02"),
            noise_row(roles.evaluation_archive_sha256s[0], "generated-eval-channel-01"),
            noise_row(roles.evaluation_archive_sha256s[0], "generated-eval-channel-02")]


def project_noise(rows, roles, newline="\n"):
    raw = csv_bytes(projection.DEMAND_AUDIT_COLUMNS, rows, newline)
    return projection.project_noise_inputs(raw, expected_canonical_sha256=canonical_sha(raw),
                                           provenance_ref="generated-fixture-evidence", archive_roles=roles)


def test_machine_routes_before_interpreting_protected_values_and_excludes_calibration_anomalies():
    rows = machine_rows()
    for role in ("normal_validation_source", "reserved_target_adaptation_normal", "final_source_test", "final_target_test"):
        protected = dict.fromkeys(SPLIT_COLUMNS, "PRIVATE_PROTECTED_SENTINEL")
        protected["split_role"] = role
        rows.append(protected)
    calibration_anomaly = dict.fromkeys(SPLIT_COLUMNS, "PRIVATE_CALIBRATION_ANOMALY_SENTINEL")
    calibration_anomaly.update(split_role="threshold_calibration_source", condition_label="anomaly")
    rows.append(calibration_anomaly)
    result = project_machine(rows)
    package = json.loads(result.package_bytes)
    receipt = json.loads(result.receipt_json)
    assert len(package["records"]) == 12
    assert receipt["projected_parent_count"] == 12
    for excluded in ("PRIVATE_PROTECTED_SENTINEL", "PRIVATE_CALIBRATION_ANOMALY_SENTINEL", "normal_validation_source",
                     "reserved_target_adaptation_normal", "final_source_test", "final_target_test"):
        assert excluded not in result.package_bytes.decode() + result.receipt_json
    assert receipt["protected_rows_values_or_counts_forwarded"] is False
    assert receipt["cross_protected_identity_isolation_verified"] is False
    assert package["sample_metadata_present_in_source"] is False
    assert all(row["parent_recording_lineage"] == "unknown" and row["exact_duplicate_group_id"] == "none"
               for row in package["records"])


@pytest.mark.parametrize("field,value", [
    ("domain", "target"), ("condition_label", "anomaly"), ("section", "03"), ("access_class", "development"),
    ("provided_partition", "source_test"), ("file_sha256", "not-a-hash"),
    ("relative_path", "../outside.wav"), ("relative_path", "D:/outside.wav"),
    ("relative_path", "data/raw/./generated.wav"), ("relative_path", "data/raw/secret.env"),
    ("relative_path", "data/raw/folder./generated.wav"), ("relative_path", "data/raw/folder /generated.wav"),
    ("relative_path", "data/raw/CON.wav"), ("relative_path", "data/raw/COM1/generated.wav"),
    ("relative_path", "data/raw/generated?.wav"),
])
def test_machine_semantics_and_paths_reject_before_any_io(field, value):
    rows = machine_rows()
    rows[0][field] = value
    with patch.object(Path, "open", side_effect=AssertionError("file I/O")), \
            patch("builtins.open", side_effect=AssertionError("file I/O")), pytest.raises(ValueError):
        project_machine(rows)


@pytest.mark.parametrize("field", ["file_id", "file_sha256", "relative_path", "parent_recording_lineage", "exact_duplicate_group_id"])
def test_machine_duplicate_and_cross_role_lineage_declarations_stop(field):
    rows = machine_rows()
    if field in {"parent_recording_lineage", "exact_duplicate_group_id"}:
        rows[0][field] = "generated-known-group"
    rows[3][field] = rows[0][field]  # First calibration row crosses the training role.
    with pytest.raises(ValueError, match="duplicate|crosses"):
        project_machine(rows)


def test_machine_path_case_alias_and_missing_required_cell_stop():
    rows = machine_rows()
    rows[1]["relative_path"] = rows[0]["relative_path"].replace("generated-model", "GENERATED-MODEL")
    with pytest.raises(ValueError, match="aliases"):
        project_machine(rows)
    with pytest.raises(ValueError, match="required"):
        project_machine(machine_rows()[:-1])


def test_machine_known_lineage_can_repeat_within_role_without_inventing_independence():
    rows = machine_rows()
    rows[0]["parent_recording_lineage"] = rows[1]["parent_recording_lineage"] = "generated-known-parent"
    result = project_machine(rows)
    assert json.loads(result.receipt_json)["independence_verified"] is False
    assert sum(row["parent_recording_lineage"] == "generated-known-parent" for row in json.loads(result.package_bytes)["records"]) == 2


@pytest.mark.parametrize("group", ["unknown", "not_provided", "generated-duplicate-group"])
def test_training_requires_the_existing_none_duplicate_group_declaration(group):
    rows = machine_rows()
    rows[0]["exact_duplicate_group_id"] = group
    with pytest.raises(ValueError, match="Training parent duplicate"):
        project_machine(rows)


def test_buffer_hash_pins_and_exact_schema_are_required():
    raw = csv_bytes(SPLIT_COLUMNS, machine_rows())
    with pytest.raises(ValueError, match="SHA-256"):
        projection.project_machine_inputs(raw, expected_canonical_sha256=digest("other"), provenance_ref="generated-evidence")
    malformed = raw.replace(b"file_id,relative_path", b"relative_path,file_id", 1)
    with pytest.raises(ValueError, match="schema"):
        projection.project_machine_inputs(malformed, expected_canonical_sha256=canonical_sha(malformed), provenance_ref="generated-evidence")
    extra = raw + b"extra,fields\n"
    with pytest.raises(ValueError, match="missing or extra"):
        projection.project_machine_inputs(extra, expected_canonical_sha256=canonical_sha(extra), provenance_ref="generated-evidence")


@pytest.mark.parametrize("raw", [b"", "not-bytes", None])
def test_machine_rejects_missing_or_wrong_buffer_types(raw):
    with pytest.raises(ValueError, match="buffer"):
        projection.project_machine_inputs(raw, expected_canonical_sha256="0" * 64, provenance_ref="generated-evidence")


def test_machine_software_capacity_and_malformed_csv_guard(monkeypatch):
    raw = csv_bytes(SPLIT_COLUMNS, machine_rows())
    monkeypatch.setattr(projection, "MAX_MACHINE_INPUT_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="capacity"):
        projection.project_machine_inputs(raw, expected_canonical_sha256=canonical_sha(raw), provenance_ref="generated-evidence")
    monkeypatch.setattr(projection, "MAX_MACHINE_INPUT_BYTES", len(raw) * 2)
    malformed = raw + b'"unterminated\n'
    with pytest.raises(ValueError, match="malformed"):
        projection.project_machine_inputs(malformed, expected_canonical_sha256=canonical_sha(malformed), provenance_ref="generated-evidence")


def test_unknown_routing_role_is_not_discarded_as_an_approved_protected_role():
    rows = machine_rows()
    rows.append(dict.fromkeys(SPLIT_COLUMNS, "UNKNOWN_PRIVATE_ROUTING_ROLE"))
    with pytest.raises(ValueError, match="routing") as error:
        project_machine(rows)
    assert "UNKNOWN_PRIVATE_ROUTING_ROLE" not in str(error.value)


def test_canonical_lf_pin_accepts_crlf_and_raw_receipts_remain_distinct(archive_roles):
    machine_lf, machine_crlf = project_machine(machine_rows()), project_machine(machine_rows(), "\r\n")
    noise_lf, noise_crlf = project_noise(noise_rows(archive_roles), archive_roles), project_noise(noise_rows(archive_roles), archive_roles, "\r\n")
    assert machine_lf.package_bytes == machine_crlf.package_bytes
    assert noise_lf.package_bytes == noise_crlf.package_bytes
    assert json.loads(machine_lf.receipt_json)["source_raw_sha256"] != json.loads(machine_crlf.receipt_json)["source_raw_sha256"]


def test_noise_all_sibling_files_inherit_role_and_warnings_do_not_exclude(archive_roles):
    rows = noise_rows(archive_roles)
    rows[0]["near_full_scale_candidate"] = "true"
    result = project_noise(rows, archive_roles)
    package = json.loads(result.package_bytes)
    assert len(package["records"]) == 4
    assert all(row["admitted_for_augmentation"] == "false" for row in package["records"])
    for row in package["records"]:
        expected = projection.TRAIN_NOISE_ROLE if row["archive_sha256"] in archive_roles.training_archive_sha256s else projection.EVAL_NOISE_ROLE
        assert row["pool_role"] == expected
        assert row["eligible_under_carried_forward_rule"] is True
    warning = next(row for row in package["records"] if row["file_id"] == rows[0]["file_id"])
    assert warning["near_full_scale_candidate"] == "true"
    assert json.loads(result.receipt_json)["channels_selected_or_mixed"] is False


@pytest.mark.parametrize("field", ["silent_candidate", "digital_endpoint_hit", "is_exact_duplicate"])
def test_noise_training_unusable_stops_while_evaluation_excludes_same_declaration(archive_roles, field):
    rows = noise_rows(archive_roles)
    rows[0][field] = "true"
    with pytest.raises(ValueError, match="Training noise"):
        project_noise(rows, archive_roles)
    rows[0][field] = "false"
    rows[2][field] = "true"
    result = project_noise(rows, archive_roles)
    excluded = next(row for row in json.loads(result.package_bytes)["records"] if row["file_id"] == rows[2]["file_id"])
    assert excluded["eligible_under_carried_forward_rule"] is False
    assert excluded["eligibility_exclusion_reasons"] == [field]
    assert json.loads(result.receipt_json)["eligible_candidate_counts"][projection.EVAL_NOISE_ROLE] == 1


@pytest.mark.parametrize("field,value", [
    ("integrity_status", "unknown"), ("decode_status", "unreadable"),
    ("observed_size_bytes", "32043"), ("observed_crc32", "123456ac"),
    ("observed_file_sha256", "f" * 64), ("sample_rate_hz", "8000"), ("channel_count", "2"),
    ("sample_count", "15999"), ("decoded_audio_bytes", "2"), ("duration_seconds", "1.5"),
    ("frame_count", "0"), ("rms", "nan"), ("near_full_scale_candidate", "unrecognized"),
    ("relative_path", "data/raw/../outside.wav"),
])
def test_noise_integrity_dimension_and_level_declarations_stop(archive_roles, field, value):
    rows = noise_rows(archive_roles)
    rows[0][field] = value
    with patch.object(Path, "open", side_effect=AssertionError("file I/O")), \
            patch("builtins.open", side_effect=AssertionError("file I/O")), pytest.raises(ValueError):
        project_noise(rows, archive_roles)


def test_noise_archive_assignment_and_file_digest_isolation(archive_roles):
    with pytest.raises(ValueError, match="overlap"):
        projection.validate_archive_role_binding(replace(archive_roles, evaluation_archive_sha256s=archive_roles.training_archive_sha256s))
    rows = noise_rows(archive_roles)
    rows[2]["expected_file_sha256"] = rows[2]["observed_file_sha256"] = rows[0]["observed_file_sha256"]
    rows[2]["silent_candidate"] = "true"  # Excluded rows cannot hide cross-role byte overlap.
    with pytest.raises(ValueError, match="digests overlap"):
        project_noise(rows, archive_roles)
    rows = noise_rows(archive_roles)
    rows[0]["archive_sha256"] = digest("unassigned")
    with pytest.raises(ValueError, match="outside"):
        project_noise(rows, archive_roles)
    with pytest.raises(ValueError, match="cover"):
        project_noise(noise_rows(archive_roles)[:2], archive_roles)


@pytest.mark.parametrize("groups", [(), [], ([],), ("invalid",)])
def test_archive_binding_validation_rejects_missing_mutable_or_invalid_hashes(archive_roles, groups):
    with pytest.raises(ValueError):
        projection.validate_archive_role_binding(replace(archive_roles, training_archive_sha256s=groups))


def test_noise_path_identity_and_empty_eligible_pool_guards(archive_roles):
    rows = noise_rows(archive_roles)
    rows[1]["relative_path"] = rows[0]["relative_path"].replace("generated-train", "GENERATED-TRAIN")
    with pytest.raises(ValueError, match="aliases"):
        project_noise(rows, archive_roles)
    rows = noise_rows(archive_roles)
    rows[2]["silent_candidate"] = rows[3]["silent_candidate"] = "true"
    with pytest.raises(ValueError, match="Both noise roles"):
        project_noise(rows, archive_roles)


@pytest.mark.parametrize("field", ["silent_candidate", "digital_endpoint_hit", "is_exact_duplicate"])
def test_unknown_candidate_flags_follow_existing_training_stop_and_evaluation_exclusion(archive_roles, field):
    rows = noise_rows(archive_roles)
    rows[0][field] = "unknown"
    with pytest.raises(ValueError, match="Training noise"):
        project_noise(rows, archive_roles)
    rows[0][field] = "false"
    rows[2][field] = "unknown"
    package = json.loads(project_noise(rows, archive_roles).package_bytes)
    unknown = next(row for row in package["records"] if row["file_id"] == rows[2]["file_id"])
    assert unknown[field] == "unknown"
    assert unknown["eligible_under_carried_forward_rule"] is False


def test_unknown_near_full_scale_warning_is_preserved_without_eligibility_change(archive_roles):
    rows = noise_rows(archive_roles)
    rows[0]["near_full_scale_candidate"] = "unknown"
    package = json.loads(project_noise(rows, archive_roles).package_bytes)
    unknown = next(row for row in package["records"] if row["file_id"] == rows[0]["file_id"])
    assert unknown["near_full_scale_candidate"] == "unknown"
    assert unknown["eligible_under_carried_forward_rule"] is True


def test_noise_archive_coordinates_cannot_alias_across_roles_or_disagree_with_digest(archive_roles):
    rows = noise_rows(archive_roles)
    rows[2]["archive_relative_path"] = rows[0]["archive_relative_path"]
    with pytest.raises(ValueError, match="conflicting"):
        project_noise(rows, archive_roles)
    rows = noise_rows(archive_roles)
    rows[1]["archive_name"] = "different-name.zip"
    with pytest.raises(ValueError, match="contradicts"):
        project_noise(rows, archive_roles)


def test_cross_machine_noise_declared_byte_overlap_stops_without_file_io(archive_roles):
    machine = project_machine(machine_rows())
    noise = project_noise(noise_rows(archive_roles), archive_roles)
    projection.validate_machine_noise_byte_isolation(machine, noise)
    rows = noise_rows(archive_roles)
    rows[2]["expected_file_sha256"] = rows[2]["observed_file_sha256"] = machine_rows()[0]["file_sha256"]
    rows[2]["silent_candidate"] = "true"
    overlapping = project_noise(rows, archive_roles)
    with patch("builtins.open", side_effect=AssertionError("file I/O")), pytest.raises(ValueError, match="Machine and noise"):
        projection.validate_machine_noise_byte_isolation(machine, overlapping)


def test_projection_and_archive_binding_are_immutable(archive_roles):
    result = project_machine(machine_rows())
    with pytest.raises(FrozenInstanceError):
        result.package_bytes = b"changed"
    with pytest.raises(FrozenInstanceError):
        archive_roles.role_config_sha256 = digest("changed")
    assert result.package_sha256 == json.loads(result.receipt_json)["package_sha256"]
