"""Generated/source-only witnesses for the fixed one-attempt metadata admission."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
import threading
from unittest.mock import patch

import pytest

from argus.governance import selection_metadata_admission as admission
from argus.governance import selection_metadata_read as reader
from argus.governance import selection_sidecar_production as producer

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SIDECAR_SHA256 = "c1b1e11aa893c59471809965b7473c08c1963d4288e520f6d79ed7adc0daf9ba"
EXECUTION_RECEIPT_PATH = (
    "outputs/b5_selection_metadata_stage_01_v1/"
    "b5-selection-metadata-stage-01-scope-v1.admission_execution.json"
)


def generated_raw():
    return json.dumps({"schema_version": 1, "provenance_refs": ["generated-test-provenance"], "parents": [{
        "parent_id": "generated-selection-parent", "role": "model_selection_source", "domain": "source",
        "section": "00", "label": "normal", "recording_id": None, "session_id": None,
        "machine_id": None, "proposed_unit_id": None, "evidence_refs": [], "relations": [],
    }]}, sort_keys=True).encode("utf-8")


@pytest.fixture
def generated_binding(tmp_path):
    raw = generated_raw()
    source = tmp_path / "generated-selection-metadata.json"
    source.write_bytes(raw)
    return reader.SelectionMetadataReadBinding(
        grant_id="generated-selection-grant", input_path=source,
        producer_identity="Generated unit-test metadata producer",
        producer_provenance="Generated test provenance with no real recording source",
        output_directory=tmp_path / "generated-metadata-report",
        expected_input_sha256=hashlib.sha256(raw).hexdigest(),
    )


def generated_read_result():
    raw = generated_raw()
    report = reader.parse_selection_metadata(raw)
    outcome = {"schema_version": 1, "record_kind": "selection_metadata_read_outcome", "status": "COMPLETED",
               "queries_spent": 1, "refunded": False, "retry_permitted": False,
               "sidecar_sha256": hashlib.sha256(raw).hexdigest(), "metadata_report_sha256": report.sha256,
               "input_content_opens": 1, "authority_authenticated_by_kernel": False}
    return reader.SelectionMetadataReadResult(report, json.dumps(outcome, sort_keys=True))


@pytest.fixture
def source_binding_root(tmp_path):
    relatives = (set(admission.REQUIRED_BINDING_SOURCES) | producer.SOURCE_PATHS
                 | producer.APPROVAL_SOURCE_PATHS | {admission.INPUT_BINDING_PATH, producer.PROPOSAL_PATH})
    assert all(Path(relative).parts[0] not in {"data", "results", "outputs"} for relative in relatives)
    for relative in relatives:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    return tmp_path


def rewrite_generated_binding(root, monkeypatch, change):
    """Test-only re-pin for semantic checks; never alter the project binding."""
    path = root / admission.INPUT_BINDING_PATH
    payload = json.loads(path.read_bytes())
    change(payload)
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    monkeypatch.setattr(admission, "INPUT_BINDING_SHA256", hashlib.sha256(raw).hexdigest())


def test_valid_admission_reads_source_documents_only_and_keeps_input_unopened():
    original_read = Path.read_bytes
    reads = []

    def read(path):
        relative = path.relative_to(ROOT)
        assert relative.parts[0] not in {"data", "results", "outputs"}, "real metadata content was read"
        reads.append(relative.as_posix())
        return original_read(path)

    with patch.object(Path, "read_bytes", read), \
            patch("builtins.open", side_effect=AssertionError("real content or audit opened")), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or output written")):
        inspected = admission.inspect_selection_metadata_admission(ROOT)
    assert admission.INPUT_BINDING_PATH in reads
    assert set(admission.REQUIRED_BINDING_SOURCES) <= set(reads)
    assert inspected["status"] == "READ_SCOPE_AND_PRODUCER_BINDINGS_VERIFIED"
    assert inspected["grant_id"] == admission.GRANT_ID
    assert inspected["approved_attempt_allowance"] == 1
    assert inspected["new_attempt_allowance_created"] is False
    assert inspected["live_execution_accounting_inspected"] is False
    assert inspected["data_content_read_by_inspector"] is False
    assert inspected["gate0_passed"] is False
    assert inspected["research_execution_authorised"] is False
    assert admission.EXPECTED_INPUT_SHA256 == EXPECTED_SIDECAR_SHA256
    assert admission.EXECUTION_RECEIPT_PATH == EXECUTION_RECEIPT_PATH


def test_edited_binding_bytes_cannot_enable_an_attempt(source_binding_root):
    path = source_binding_root / admission.INPUT_BINDING_PATH
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("keys,value", [
    (("status",), "APPROVED_NEW_ALLOWANCE"),
    (("decision_id",), "generated-other-decision"),
    (("grant_id",), "generated-reset-ledger"),
    (("input_path",), "outputs/other-selection-sidecar.json"),
    (("expected_input_sha256",), "0" * 64),
    (("declared_input_byte_count",), 1),
    (("output_directory",), "outputs/other-grant-ledger"),
    (("producer_identity",), "generated-unverified-producer"),
    (("producer_provenance_ref",), "generated-unverified-provenance"),
    (("producer_result_evidence",), "generated-unverified-result"),
    (("approved_attempt_allowance",), 2),
    (("approved_attempt_allowance",), True),
    (("new_attempt_allowance_created",), True),
    (("query_policy", "additional_content_opens"), 1),
    (("query_policy", "debit_before_content_open"), False),
    (("query_policy", "expected_hash_checked_in_single_buffer_before_parse"), False),
    (("query_policy", "failures_spend_attempt"), False),
    (("query_policy", "refunds"), True),
    (("query_policy", "retries"), 1),
    (("scope", "audio_noise_or_scores_access"), True),
    (("scope", "domain"), "target"),
    (("scope", "follow_evidence_references"), True),
    (("scope", "gate0_passed"), True),
    (("scope", "groups_inferred"), True),
    (("scope", "institutional_authority_authenticated"), True),
    (("scope", "model_or_threshold_fitting"), True),
    (("scope", "real_feasibility_or_inference"), True),
    (("scope", "role"), "final_source_test"),
    (("scope", "shared_split_or_manifest_read"), True),
])
def test_binding_semantic_drift_rejected_with_test_only_repin(source_binding_root, monkeypatch, keys, value):
    def change(payload):
        item = payload
        for key in keys[:-1]:
            item = item[key]
        item[keys[-1]] = value

    rewrite_generated_binding(source_binding_root, monkeypatch, change)
    with pytest.raises(ValueError):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("source", [
    "docs/audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json",
    "docs/audits/b5_sidecar_export_2026_11_18_v1/approval.json",
    "docs/b5_selection_sidecar_export_result.md",
    "docs/environment/b5_selection_sidecar_activation_v1_verification_2026_11_18.json",
    "src/argus/governance/selection_sidecar_export.py",
    "src/argus/governance/selection_sidecar_production.py",
])
def test_bound_historical_scope_producer_result_or_source_drift_rejected(source_binding_root, source):
    path = source_binding_root / source
    path.write_bytes(path.read_bytes() + b"\nGenerated test-only source drift.\n")
    with pytest.raises(ValueError, match="SHA-256"):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("reason", ["missing", "extra_data_path", "invalid_hash"])
def test_binding_source_inventory_and_digests_are_fixed(source_binding_root, monkeypatch, reason):
    def change(payload):
        if reason == "missing":
            payload["source_bindings"].pop("AGENTS.md")
        elif reason == "extra_data_path":
            payload["source_bindings"]["data/splits/generated-unapproved.csv"] = "0" * 64
        else:
            payload["source_bindings"]["AGENTS.md"] = "invalid"

    rewrite_generated_binding(source_binding_root, monkeypatch, change)
    with pytest.raises(ValueError):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("capture", [
    "2026-11-18T06:21:09", "2026-11-18T11:21:09+05:00", "2026-11-17T06:21:09+00:00", "invalid",
])
def test_binding_capture_requires_utc_and_the_recorded_date(source_binding_root, monkeypatch, capture):
    rewrite_generated_binding(source_binding_root, monkeypatch, lambda payload: payload.update(captured_utc=capture))
    with pytest.raises(ValueError):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("reason", ["approval_hash", "exception_not_approved", "producer_code_hash"])
def test_producer_snapshot_semantic_drift_rejected_after_test_only_repin(source_binding_root, monkeypatch, reason):
    path = source_binding_root / admission.PRODUCER_SNAPSHOT_PATH
    snapshot = json.loads(path.read_bytes())
    if reason == "approval_hash":
        snapshot["administrative_approval"]["approval_sha256"] = "0" * 64
    elif reason == "exception_not_approved":
        snapshot["boundaries_at_verification_time"]["administrative_metadata_exception_approved"] = False
    else:
        snapshot["software_preflight"]["source_hashes"]["src/argus/governance/selection_sidecar_export.py"] = "0" * 64
    raw = json.dumps(snapshot, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)

    def change(payload):
        payload["source_bindings"][admission.PRODUCER_SNAPSHOT_PATH] = hashlib.sha256(raw).hexdigest()

    rewrite_generated_binding(source_binding_root, monkeypatch, change)
    with pytest.raises(ValueError, match="producer evidence"):
        admission.inspect_selection_metadata_admission(source_binding_root)


@pytest.mark.parametrize("digest", ["", "invalid", "A" * 64, "a" * 63, "a" * 65, True, 1, []])
def test_bad_expected_digest_stops_before_debit_or_content_open(generated_binding, digest):
    binding = replace(generated_binding, expected_input_sha256=digest)
    with patch("builtins.open", side_effect=AssertionError("input or receipt opened")), \
            patch.object(Path, "mkdir", side_effect=AssertionError("output created")), \
            pytest.raises(ValueError):
        reader.read_bound_selection_metadata_once(binding)


def test_digest_mismatch_is_charged_before_parse_and_cannot_retry(generated_binding):
    binding = replace(generated_binding, expected_input_sha256="0" * 64)
    with patch.object(reader, "parse_selection_metadata", side_effect=AssertionError("unbound bytes parsed")), \
            pytest.raises(ValueError, match="SHA-256"):
        reader.read_bound_selection_metadata_once(binding)
    assert json.loads(binding.debit_path.read_bytes())["queries_spent"] == 1
    assert not binding.report_path.exists()
    failure = json.loads(binding.outcome_path.read_bytes())
    assert failure["queries_spent"] == 1
    assert failure["refunded"] is False
    with patch("builtins.open", side_effect=AssertionError("mismatched input retried")), \
            pytest.raises(reader.SelectionMetadataAttemptUnavailable):
        reader.read_bound_selection_metadata_once(binding)


def test_expected_digest_binds_raw_bytes_and_uses_the_same_parse_buffer(generated_binding):
    raw = generated_binding.input_path.read_bytes()
    original_parse = reader.parse_selection_metadata
    buffers = []

    def parse(buffer):
        buffers.append(buffer)
        return original_parse(buffer)

    with patch.object(reader, "parse_selection_metadata", parse):
        result = reader.read_bound_selection_metadata_once(generated_binding)
    assert buffers == [raw]
    assert json.loads(result.outcome_json)["sidecar_sha256"] == generated_binding.expected_input_sha256


def test_semantically_equal_sidecar_with_edited_raw_bytes_fails_digest(generated_binding):
    generated_binding.input_path.write_bytes(generated_raw() + b"\n")
    with patch.object(reader, "parse_selection_metadata", side_effect=AssertionError("edited bytes parsed")), \
            pytest.raises(ValueError, match="SHA-256"):
        reader.read_bound_selection_metadata_once(generated_binding)
    assert generated_binding.debit_path.exists() and not generated_binding.report_path.exists()


@pytest.mark.parametrize("intent", [False, None, 0, 1, "yes"])
def test_execution_requires_explicit_boolean_intent_before_any_io(intent):
    with patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch("builtins.open", side_effect=AssertionError("content or output opened")), \
            patch.object(admission, "inspect_selection_metadata_admission", side_effect=AssertionError("source inspection ran")), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            pytest.raises(ValueError, match="Explicit execution"):
        admission.read_admitted_selection_metadata_once(ROOT, execute=intent)


def test_omitted_intent_keeps_metadata_attempt_unused():
    with patch.object(admission, "inspect_selection_metadata_admission", side_effect=AssertionError("source inspection ran")), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            pytest.raises(ValueError, match="Explicit execution"):
        admission.read_admitted_selection_metadata_once(ROOT)


def test_conceptual_grant_ledger_is_fixed_to_the_original_checkout():
    assert admission.PROJECT_ROOT == Path("D:/FYP/Argus")


def test_redirected_root_stops_before_inspection_kernel_or_writes(tmp_path):
    clone_root = tmp_path / "generated-cloned-Argus-checkout"
    clone_source = clone_root / "src/argus/governance/selection_metadata_admission.py"
    clone_source.parent.mkdir(parents=True)
    clone_source.write_bytes((ROOT / "src/argus/governance/selection_metadata_admission.py").read_bytes())
    with patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch.object(admission, "inspect_selection_metadata_admission", side_effect=AssertionError("source inspection ran")), \
            patch.object(admission, "inspect_b5_software_preflight", side_effect=AssertionError("preflight ran")), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            pytest.raises(ValueError, match="redirect"):
        admission.read_admitted_selection_metadata_once(clone_root, execute=True)


@pytest.mark.parametrize("stage", ["admission", "preflight"])
def test_failed_source_admission_or_preflight_never_activates_kernel(stage):
    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission") as inspected, \
            patch.object(admission, "inspect_b5_software_preflight") as preflight, \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read")):
        if stage == "admission":
            inspected.side_effect = ValueError("generated admission failure")
        else:
            inspected.return_value = {"generated_source_only": True}
            preflight.side_effect = ValueError("generated preflight failure")
        with pytest.raises(ValueError, match="generated .* failure"):
            admission.read_admitted_selection_metadata_once(ROOT, execute=True)
        inspected.assert_called_once_with(ROOT)
        if stage == "admission":
            preflight.assert_not_called()
        else:
            preflight.assert_called_once_with(ROOT)


def test_unavailable_metadata_attempt_never_writes_a_competing_audit():
    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value={"generated_source_only": True}), \
            patch.object(admission, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(admission, "read_bound_selection_metadata_once",
                         side_effect=reader.SelectionMetadataAttemptUnavailable("generated unavailable grant")) as kernel, \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("loser wrote execution audit")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch.object(admission.os.path, "lexists", return_value=False), \
            pytest.raises(reader.SelectionMetadataAttemptUnavailable, match="generated unavailable grant"):
        admission.read_admitted_selection_metadata_once(ROOT, execute=True)
    assert kernel.call_count == 1


def test_existing_metadata_execution_audit_blocks_read_without_replacement():
    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value={"generated_source_only": True}), \
            patch.object(admission, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("execution audit replaced")), \
            patch.object(admission.os.path, "lexists", return_value=True), \
            pytest.raises(ValueError, match="already exists"):
        admission.read_admitted_selection_metadata_once(ROOT, execute=True)


def test_successful_admitted_read_uses_fixed_digest_and_memory_only_audit():
    read_result = generated_read_result()
    source_admission = {"generated_source_only": True, "grant_id": admission.GRANT_ID}
    preflight_receipt = {"generated_source_only": True, "working_tree_clean": False}
    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value=source_admission) as inspected, \
            patch.object(admission, "inspect_b5_software_preflight", return_value=preflight_receipt) as preflight, \
            patch.object(admission, "read_bound_selection_metadata_once", return_value=read_result) as kernel, \
            patch.object(admission, "_write_exclusive") as write, \
            patch.object(admission.os.path, "lexists", return_value=False), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("input or output content read")), \
            patch("builtins.open", side_effect=AssertionError("real content opened")):
        result = admission.read_admitted_selection_metadata_once(ROOT, execute=True)
    inspected.assert_called_once_with(ROOT)
    preflight.assert_called_once_with(ROOT)
    kernel.assert_called_once_with(reader.SelectionMetadataReadBinding(
        admission.GRANT_ID, ROOT / admission.SIDECAR_PATH, admission.PRODUCER_IDENTITY,
        admission.PRODUCER_PROVENANCE_REF, ROOT / admission.OUTPUT_DIRECTORY, EXPECTED_SIDECAR_SHA256))
    assert result.read_result is read_result
    audit = json.loads(result.execution_receipt_json)
    assert audit["status"] == "COMPLETED_APPROVED_METADATA_STAGE"
    assert audit["admission"] == source_admission
    assert audit["source_environment"] == preflight_receipt
    assert audit["metadata_attempts_spent"] == 1 and audit["metadata_content_opens"] == 1
    assert audit["read_outcome"] == json.loads(read_result.outcome_json)
    assert audit["metadata_report_sha256"] == read_result.report.sha256
    assert audit["input_and_report_not_reopened"] is True
    assert audit["audio_noise_features_or_scores_read"] is False
    assert audit["shared_split_or_manifest_reopened"] is False
    assert audit["research_execution_authorised"] is False
    assert audit["retry_permitted"] is False and audit["refunded"] is False
    write.assert_called_once_with(ROOT / admission.EXECUTION_RECEIPT_PATH, result.execution_receipt_json.encode("utf-8"))
    with pytest.raises(FrozenInstanceError):
        result.execution_receipt_json = "forged"


@pytest.mark.parametrize("spent", [False, True])
def test_failed_read_audit_inspects_existence_only_and_never_retries(spent):
    receipt = ROOT / admission.EXECUTION_RECEIPT_PATH
    debit = ROOT / admission.OUTPUT_DIRECTORY / f"{admission.GRANT_ID}.debit.json"
    existence_queries = []

    def lexists(path):
        assert path in {receipt, debit}, "unexpected existence query"
        existence_queries.append(path)
        return spent if path == debit else False

    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value={"generated_source_only": True}), \
            patch.object(admission, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=ValueError("generated read failure")) as kernel, \
            patch.object(admission, "_write_exclusive") as write, \
            patch.object(admission.os.path, "lexists", lexists), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("input or output reread")), \
            patch("builtins.open", side_effect=AssertionError("content reopened")), \
            pytest.raises(ValueError, match="generated read failure"):
        admission.read_admitted_selection_metadata_once(ROOT, execute=True)
    assert kernel.call_count == 1
    assert existence_queries == [receipt, debit]
    write.assert_called_once()
    assert write.call_args.args[0] == receipt
    audit = json.loads(write.call_args.args[1])
    assert audit["status"] == "FAILED_METADATA_READ_NO_RETRY"
    assert audit["metadata_attempts_spent"] == int(spent)
    assert audit["failure_type"] == "ValueError"
    assert audit["retry_permitted"] is False and audit["refunded"] is False


def test_initial_summary_preserves_unknowns_and_does_not_grant_independence_or_research():
    report = generated_read_result().report
    with patch.object(Path, "read_bytes", side_effect=AssertionError("summary reread source")), \
            patch("builtins.open", side_effect=AssertionError("summary reopened metadata or report")):
        summary = admission.summarize_selection_metadata_report(report)
    assert summary["status"] == "STRUCTURAL_DECLARATIONS_UNRESOLVED"
    assert summary["parent_count"] == 1 and summary["proposed_unit_count"] == 0
    assert summary["unassigned_proposed_unit_parent_count"] == 1
    assert summary["unknown_parent_count"] == 1
    for field in ("recording_id", "session_id", "machine_id", "proposed_unit_id"):
        assert summary["unknown_field_counts"][field] == 1
    assert len(summary["original_missing_cells"]) == 5
    for field in ("real_unit_independence_verified", "relationship_completeness_verified",
                  "audio_byte_hashes_verified", "scientific_acceptance_evaluated"):
        assert summary[field] is False


def test_concurrent_generated_read_wrappers_preserve_the_winning_audit(tmp_path, monkeypatch):
    raw = generated_raw()
    source = tmp_path / admission.SIDECAR_PATH
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    receipt = tmp_path / admission.EXECUTION_RECEIPT_PATH
    monkeypatch.setattr(admission, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(admission, "EXPECTED_INPUT_SHA256", hashlib.sha256(raw).hexdigest())
    original_kernel = admission.read_bound_selection_metadata_once
    original_write = admission._write_exclusive
    original_open = open
    barrier = threading.Barrier(2)
    audit_writes, input_opens = [], []

    def kernel(binding):
        assert binding.input_path == source
        barrier.wait(timeout=10)
        return original_kernel(binding)

    def write(path, payload):
        assert path == receipt
        audit_writes.append(payload)
        return original_write(path, payload)

    def tracked_open(path, mode="r", *args, **kwargs):
        if Path(path) == source:
            assert mode == "rb"
            input_opens.append(path)
        return original_open(path, mode, *args, **kwargs)

    def execute():
        try:
            return admission.read_admitted_selection_metadata_once(tmp_path, execute=True)
        except reader.SelectionMetadataAttemptUnavailable as error:
            return error

    with patch.object(admission, "inspect_selection_metadata_admission", return_value={"generated_source_only": True}), \
            patch.object(admission, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(admission, "read_bound_selection_metadata_once", kernel), \
            patch.object(admission, "_write_exclusive", write), patch("builtins.open", tracked_open), \
            ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result(timeout=10) for future in [pool.submit(execute), pool.submit(execute)]]
    assert sum(isinstance(result, reader.SelectionMetadataAttemptUnavailable) for result in results) == 1
    winner, = [result for result in results if isinstance(result, admission.AdmittedSelectionMetadataReadResult)]
    assert len(input_opens) == 1
    assert audit_writes == [winner.execution_receipt_json.encode("utf-8")]
    assert receipt.read_bytes() == audit_writes[0]
    assert json.loads(audit_writes[0])["status"] == "COMPLETED_APPROVED_METADATA_STAGE"


def test_cli_defaults_to_source_only_review_without_reading_or_debiting(capsys):
    from argus.models import matched_reference_preflight

    script = ROOT / "scripts/read_b5_selection_metadata.py"
    main = runpy.run_path(str(script))["main"]
    source_admission = {"generated_source_only": True, "grant_id": admission.GRANT_ID}
    with patch.object(sys, "argv", [str(script)]), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value=source_admission) as inspected, \
            patch.object(matched_reference_preflight, "inspect_b5_software_preflight",
                         return_value={"source_hashes": {}, "working_tree_clean": False}) as preflight, \
            patch.object(admission, "read_admitted_selection_metadata_once", side_effect=AssertionError("metadata read activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch("builtins.open", side_effect=AssertionError("content or output opened")):
        assert main() == 0
    inspected.assert_called_once_with(ROOT)
    preflight.assert_called_once_with(ROOT)
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "SOURCE_ONLY_METADATA_ADMISSION_REVIEW"
    assert result["admission"] == source_admission
    assert result["attempt_spent_by_this_review"] is False
    assert result["data_content_read_by_this_review"] is False


@pytest.mark.parametrize("arguments", [
    ["--input-path", "generated-other.json"], ["--output-directory", "generated-other-ledger"],
    ["--grant-id", "generated-reset-grant"], ["--execute=yes"], ["--retry"],
])
def test_cli_cannot_redirect_paths_grant_or_enable_retries(arguments, capsys):
    script = ROOT / "scripts/read_b5_selection_metadata.py"
    main = runpy.run_path(str(script))["main"]
    with patch.object(sys, "argv", [str(script), *arguments]), \
            patch.object(admission, "inspect_selection_metadata_admission", side_effect=AssertionError("source inspection ran")), \
            patch.object(admission, "read_admitted_selection_metadata_once", side_effect=AssertionError("metadata read activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    capsys.readouterr()


@pytest.mark.parametrize("relative", [
    "outputs/b5_selection_sidecar_producer_v1/selection_metadata.json",
    "outputs/b5_selection_metadata_stage_01_v1",
    EXECUTION_RECEIPT_PATH,
])
def test_bound_sidecar_ledger_or_audit_link_redirect_stops_before_read(relative, tmp_path):
    target = ROOT / relative
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        return tmp_path / "generated-redirect" if path == target else original_resolve(path, *args, **kwargs)

    with patch.object(admission, "PROJECT_ROOT", ROOT), \
            patch.object(admission, "inspect_selection_metadata_admission", return_value={"generated_source_only": True}), \
            patch.object(admission, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(admission, "read_bound_selection_metadata_once", side_effect=AssertionError("kernel activated")), \
            patch.object(admission, "_write_exclusive", side_effect=AssertionError("attempt or audit written")), \
            patch.object(Path, "resolve", resolve), \
            pytest.raises(ValueError, match="redirect"):
        admission.read_admitted_selection_metadata_once(ROOT, execute=True)
