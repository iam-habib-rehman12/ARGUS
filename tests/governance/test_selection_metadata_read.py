"""Generated-file witnesses for the durable single-attempt read kernel."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import threading
from unittest.mock import patch

import pytest

from argus.governance import selection_metadata_read as reader


def payload(*, role="model_selection_source"):
    return {"schema_version": 1, "provenance_refs": ["fixture-provenance"], "parents": [{
        "parent_id": "fixture-parent-1", "role": role, "domain": "source",
        "section": "00", "label": "normal", "recording_id": None,
        "session_id": None, "machine_id": None, "proposed_unit_id": None,
        "evidence_refs": [], "relations": [],
    }]}


@pytest.fixture
def binding(tmp_path):
    source = tmp_path / "generated-selection-sidecar.json"
    source.write_bytes(json.dumps(payload()).encode("utf-8"))
    return reader.SelectionMetadataReadBinding(
        grant_id="fixture-grant-1", input_path=source,
        producer_identity="Generated fixture producer",
        producer_provenance="Synthetic unit-test metadata; no recording source",
        output_directory=tmp_path / "generated-output",
    )


@pytest.mark.parametrize("field,value", [
    ("input_path", None), ("input_path", Path("relative.json")),
    ("producer_identity", None), ("producer_identity", " "),
    ("producer_provenance", None), ("producer_provenance", ""),
    ("output_directory", None), ("output_directory", Path("relative-output")),
    ("grant_id", "../replacement"), ("grant_id", ""),
])
def test_missing_or_unsafe_bindings_reject_before_output_debit_or_input_io(binding, field, value):
    invalid = replace(binding, **{field: value})
    with patch("builtins.open", side_effect=AssertionError("Unexpected content or receipt open")), \
            patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output creation")), \
            pytest.raises(ValueError, match="complete exact"):
        reader.read_bound_selection_metadata_once(invalid)


def test_input_cannot_be_any_derived_output_path(binding):
    for destination in (binding.debit_path, binding.report_path, binding.outcome_path):
        with patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output creation")), \
                pytest.raises(ValueError, match="cannot be a debit"):
            reader.read_bound_selection_metadata_once(replace(binding, input_path=destination))


def test_resolved_input_alias_of_debit_rejects_before_output_creation(binding):
    alias = binding.input_path.parent / "generated-debit-alias.json"
    original_resolve = Path.resolve

    def resolved(path, *args, **kwargs):
        return binding.debit_path if path == alias else original_resolve(path, *args, **kwargs)

    with patch.object(Path, "resolve", resolved), \
            patch.object(Path, "mkdir", side_effect=AssertionError("Output created before alias rejection")), \
            patch("builtins.open", side_effect=AssertionError("Content opened before alias rejection")), \
            pytest.raises(ValueError, match="cannot be a debit"):
        reader.read_bound_selection_metadata_once(replace(binding, input_path=alias))


def test_debit_path_is_derived_and_binding_is_frozen(binding):
    with pytest.raises(TypeError):
        reader.SelectionMetadataReadBinding(
            grant_id=binding.grant_id, input_path=binding.input_path,
            producer_identity=binding.producer_identity, producer_provenance=binding.producer_provenance,
            output_directory=binding.output_directory, debit_path=binding.output_directory / "alternate.json",
        )
    with pytest.raises(FrozenInstanceError):
        binding.grant_id = "another-grant"


def test_parent_path_traversal_is_rejected_before_any_io(binding):
    for field in ("input_path", "output_directory"):
        invalid = replace(binding, **{field: binding.input_path.parent / "child" / ".." / "alias"})
        with patch("builtins.open", side_effect=AssertionError("Unexpected content or receipt open")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected output creation")), \
                pytest.raises(ValueError, match="complete exact"):
            reader.read_bound_selection_metadata_once(invalid)


def test_debit_is_flushed_and_fsynced_before_exactly_one_input_open_and_same_buffer_hash(binding):
    raw = binding.input_path.read_bytes()
    original_open, original_fsync = open, os.fsync
    input_opens, fsync_calls = [], []
    consumed = []
    original_parse = reader.parse_selection_metadata

    def tracked_fsync(fd):
        fsync_calls.append(fd)
        return original_fsync(fd)

    def tracked_open(path, mode="r", *args, **kwargs):
        if Path(path) == binding.input_path:
            assert mode == "rb"
            assert fsync_calls, "input opened before durable debit"
            with original_open(binding.debit_path, "rb") as receipt:
                assert json.load(receipt)["queries_spent"] == 1
            input_opens.append(path)
        return original_open(path, mode, *args, **kwargs)

    def tracked_parse(buffer):
        consumed.append(buffer)
        return original_parse(buffer)

    with patch("builtins.open", tracked_open), patch.object(reader.os, "fsync", tracked_fsync), \
            patch.object(reader, "parse_selection_metadata", tracked_parse):
        result = reader.read_bound_selection_metadata_once(binding)
    assert len(input_opens) == 1 and consumed == [raw]
    outcome = json.loads(result.outcome_json)
    assert outcome["sidecar_sha256"] == hashlib.sha256(raw).hexdigest()
    assert outcome["metadata_report_sha256"] == result.report.sha256
    assert outcome["input_content_opens"] == 1
    assert outcome["authority_authenticated_by_kernel"] is False
    assert binding.report_path.read_text(encoding="utf-8") == result.report.report_json
    assert binding.outcome_path.read_text(encoding="utf-8") == result.outcome_json


def test_successful_result_is_frozen_and_delivered_from_memory(binding):
    result = reader.read_bound_selection_metadata_once(binding)
    original = result.to_dict()
    with patch("builtins.open", side_effect=AssertionError("Report delivery reread a file")):
        changed = result.to_dict()
        changed["metadata_report"]["metadata_snapshot"]["parents"].clear()
        changed["read_outcome"]["status"] = "forged"
        assert result.to_dict() == original
    with pytest.raises(FrozenInstanceError):
        result.outcome_json = "changed"
    with pytest.raises(FrozenInstanceError):
        result.report.report_json = "changed"


def test_failed_content_open_spends_attempt_without_refund_or_retry(binding):
    missing = replace(binding, input_path=binding.input_path.parent / "generated-missing-sidecar.json")
    with pytest.raises(FileNotFoundError):
        reader.read_bound_selection_metadata_once(missing)
    assert json.loads(missing.debit_path.read_bytes())["queries_spent"] == 1
    failure = json.loads(missing.outcome_path.read_bytes())
    assert failure["status"] == "FAILED_ATTEMPT_SPENT"
    assert failure["failure_stage"] == "content_open_and_read" and failure["refunded"] is False
    with patch("builtins.open", side_effect=AssertionError("Retry attempted an input open")), \
            pytest.raises(ValueError, match="already spent"):
        reader.read_bound_selection_metadata_once(missing)


def test_partial_content_read_failure_retains_spent_debit_and_records_failure(binding):
    original_open = open
    reads = []

    class GeneratedPartialFailure:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def read(self, amount):
            reads.append(amount)
            raise OSError("generated interrupted partial read")

    def interrupted_open(path, mode="r", *args, **kwargs):
        if Path(path) == binding.input_path:
            return GeneratedPartialFailure()
        return original_open(path, mode, *args, **kwargs)

    with patch("builtins.open", interrupted_open), pytest.raises(OSError, match="partial read"):
        reader.read_bound_selection_metadata_once(binding)
    assert reads == [reader.MAX_SIDECAR_BYTES + 1]
    assert json.loads(binding.debit_path.read_bytes())["queries_spent"] == 1
    assert json.loads(binding.outcome_path.read_bytes())["failure_stage"] == "content_open_and_read"
    assert not binding.report_path.exists()


@pytest.mark.parametrize("raw", [b"{", b'{"schema_version":1,"schema_version":1}',
                                 json.dumps(payload(role="final_source_test")).encode("utf-8")])
def test_parse_duplicate_keys_and_protected_roles_leave_debit_spent(binding, raw):
    binding.input_path.write_bytes(raw)
    with pytest.raises(ValueError):
        reader.read_bound_selection_metadata_once(binding)
    assert binding.debit_path.exists() and not binding.report_path.exists()
    failure = json.loads(binding.outcome_path.read_bytes())
    assert failure["failure_stage"] == "metadata_parse_and_validation"
    assert failure["queries_spent"] == 1 and failure["retry_permitted"] is False


def test_oversized_input_is_bounded_to_one_limit_plus_one_read_and_spends_attempt(binding):
    class GeneratedOversizeStream:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def read(self, amount):
            reads.append(amount)
            return b" " * amount

    original_open = open
    reads = []
    def tracked_open(path, mode="r", *args, **kwargs):
        if Path(path) == binding.input_path:
            assert mode == "rb"
            return GeneratedOversizeStream()
        return original_open(path, mode, *args, **kwargs)

    with patch("builtins.open", tracked_open), pytest.raises(ValueError):
        reader.read_bound_selection_metadata_once(binding)
    assert reads == [reader.MAX_SIDECAR_BYTES + 1]
    assert binding.debit_path.exists() and not binding.report_path.exists()
    assert json.loads(binding.outcome_path.read_bytes())["queries_spent"] == 1


def test_partial_debit_or_fsync_failure_prevents_input_open_and_remains_spent(binding):
    with patch.object(reader.os, "fsync", side_effect=OSError("generated fsync failure")), \
            pytest.raises(OSError, match="fsync failure"):
        reader.read_bound_selection_metadata_once(binding)
    assert binding.debit_path.exists()
    assert not binding.report_path.exists() and not binding.outcome_path.exists()
    with patch("builtins.open", side_effect=AssertionError("Partial debit was ignored")), \
            pytest.raises(ValueError, match="already spent"):
        reader.read_bound_selection_metadata_once(binding)


def test_existing_partial_debit_rejects_before_input_without_parsing_receipt(binding):
    binding.output_directory.mkdir()
    binding.debit_path.write_bytes(b"{")
    with patch("builtins.open", side_effect=AssertionError("Existing debit or input was read")), \
            pytest.raises(ValueError, match="already spent"):
        reader.read_bound_selection_metadata_once(binding)
    assert binding.debit_path.read_bytes() == b"{"


@pytest.mark.parametrize("existing", ["report_path", "outcome_path"])
def test_existing_output_is_not_replaced_or_followed(binding, existing):
    binding.output_directory.mkdir()
    getattr(binding, existing).write_bytes(b"generated existing evidence")
    with patch("builtins.open", side_effect=AssertionError("Existing output or input opened")), \
            pytest.raises(ValueError, match="destination already exists"):
        reader.read_bound_selection_metadata_once(binding)
    assert not binding.debit_path.exists()
    assert getattr(binding, existing).read_bytes() == b"generated existing evidence"


def test_concurrent_attempts_have_one_winner_and_exactly_one_input_open(binding):
    start = threading.Barrier(2)
    original_open = open
    input_opens = []
    def tracked_open(path, mode="r", *args, **kwargs):
        if Path(path) == binding.input_path:
            input_opens.append(path)
        return original_open(path, mode, *args, **kwargs)
    def attempt():
        start.wait()
        try:
            return reader.read_bound_selection_metadata_once(binding)
        except ValueError as error:
            return error
    with patch("builtins.open", tracked_open), ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(attempt) for _ in range(2)]
        outcomes = [future.result(timeout=10) for future in futures]
    assert sum(isinstance(result, reader.SelectionMetadataReadResult) for result in outcomes) == 1
    assert sum(isinstance(result, ValueError) for result in outcomes) == 1
    assert len(input_opens) == 1
    assert json.loads(binding.debit_path.read_bytes())["queries_spent"] == 1


@pytest.mark.parametrize("failure_path", ["report_path", "outcome_path"])
def test_output_write_failure_keeps_debit_and_does_not_refund(binding, failure_path):
    original_write = reader._write_exclusive
    destination = getattr(binding, failure_path)
    def fail_write(path, buffer):
        if path == destination:
            raise OSError("generated output write failure")
        return original_write(path, buffer)
    with patch.object(reader, "_write_exclusive", fail_write), \
            pytest.raises(OSError, match="output write failure"):
        reader.read_bound_selection_metadata_once(binding)
    assert json.loads(binding.debit_path.read_bytes())["queries_spent"] == 1
    with patch("builtins.open", side_effect=AssertionError("Failed output revived attempt")), \
            pytest.raises(ValueError, match="already spent"):
        reader.read_bound_selection_metadata_once(binding)
