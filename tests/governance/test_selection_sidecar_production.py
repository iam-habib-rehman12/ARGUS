"""Generated exporter and source-only tests of the fixed administrative grant."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import runpy
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from argus.data.split import SPLIT_COLUMNS
from argus.governance import selection_sidecar_production as production

ROOT = Path(__file__).resolve().parents[2]


def generated_csv():
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=SPLIT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    selected = dict.fromkeys(SPLIT_COLUMNS, "fixture")
    selected.update(file_id="generated-selected-parent", split_role="model_selection_source", domain="source",
                    section="00", condition_label="normal", provided_partition="source_test",
                    task_role="test", access_class="development")
    writer.writerow(selected)
    protected = dict.fromkeys(SPLIT_COLUMNS, "hidden-generated-sentinel")
    protected["split_role"] = "final_source_test"
    writer.writerow(protected)
    return buffer.getvalue().encode("utf-8")


@pytest.fixture
def export_binding(tmp_path):
    raw = generated_csv()
    source = tmp_path / "generated-shared-split.csv"
    source.write_bytes(raw)
    return production.AdministrativeExportBinding(source, hashlib.sha256(raw).hexdigest(),
        "generated-producer-source-only", tmp_path / "generated-export", "generated-admin-grant")


@pytest.fixture
def source_approval_root(tmp_path):
    """Copy only source documents, never the bound shared table or its outputs."""
    relatives = (production.SOURCE_PATHS | production.APPROVAL_SOURCE_PATHS
                 | {production.PROPOSAL_PATH, production.APPROVAL_PATH})
    assert all(Path(relative).parts[0] not in {"data", "results", "outputs"} for relative in relatives)
    for relative in relatives:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    return tmp_path


def rewrite_test_approval(root, monkeypatch, change):
    """Re-pin a generated mutation only to exercise semantic validation."""
    path = root / production.APPROVAL_PATH
    payload = json.loads(path.read_bytes())
    change(payload)
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    monkeypatch.setattr(production, "APPROVAL_SHA256", hashlib.sha256(raw).hexdigest())


def generated_prepared():
    raw = generated_csv()
    return production.prepare_selection_sidecar_export(
        raw, hashlib.sha256(raw).hexdigest(), "generated-mocked-administrative-producer")


def test_generated_export_has_one_open_and_no_protected_values(export_binding):
    original_open = open
    opens = []

    def tracked(path, mode="r", *args, **kwargs):
        if Path(path) == export_binding.input_path:
            opens.append(path)
            debit = export_binding.output_directory / (export_binding.grant_id + ".debit.json")
            assert debit.is_file()
        return original_open(path, mode, *args, **kwargs)

    with patch("builtins.open", tracked):
        result = production.export_bound_split_once(export_binding)
    assert len(opens) == 1
    assert b"hidden-generated-sentinel" not in result.sidecar_bytes
    assert "hidden-generated-sentinel" not in result.producer_receipt_json
    saved = export_binding.output_directory / "selection_metadata.json"
    assert saved.read_bytes() == result.sidecar_bytes
    outcome = json.loads((export_binding.output_directory / (export_binding.grant_id + ".outcome.json")).read_bytes())
    assert outcome["shared_metadata_bytes_read"] is True
    assert outcome["approved_sidecar_read_attempt_spent"] is False
    with patch("builtins.open", side_effect=AssertionError("retry opened content")), pytest.raises(ValueError, match="already exists"):
        production.export_bound_split_once(export_binding)


@pytest.mark.parametrize("reason", ["hash_mismatch", "invalid_csv", "missing_file"])
def test_failed_administrative_attempt_remains_spent(export_binding, reason):
    binding = export_binding
    if reason == "hash_mismatch":
        binding = replace(binding, expected_canonical_sha256="0" * 64)
    elif reason == "invalid_csv":
        export_binding.input_path.write_bytes(b"invalid\n")
        binding = replace(binding, expected_canonical_sha256=hashlib.sha256(b"invalid\n").hexdigest())
    else:
        binding = replace(binding, input_path=export_binding.input_path.parent / "missing.csv")
    with pytest.raises((ValueError, FileNotFoundError)):
        production.export_bound_split_once(binding)
    debit = binding.output_directory / (binding.grant_id + ".debit.json")
    assert debit.is_file() and not (binding.output_directory / "selection_metadata.json").exists()
    with patch("builtins.open", side_effect=AssertionError("failed grant retried")), pytest.raises(ValueError, match="already exists"):
        production.export_bound_split_once(binding)


@pytest.mark.parametrize("field,value", [("input_path", None), ("provenance_ref", ""), ("output_directory", Path("relative")),
                                      ("grant_id", "../reset"), ("expected_canonical_sha256", "invalid")])
def test_missing_bindings_stop_before_output_or_source_io(export_binding, field, value):
    with patch("builtins.open", side_effect=AssertionError("unexpected open")), \
            patch.object(Path, "mkdir", side_effect=AssertionError("unexpected output")), \
            pytest.raises(ValueError, match="complete exact"):
        production.export_bound_split_once(replace(export_binding, **{field: value}))


def test_concurrent_generated_calls_have_one_export_winner(export_binding):
    barrier = threading.Barrier(2)

    def execute():
        barrier.wait()
        try:
            return production.export_bound_split_once(export_binding)
        except ValueError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result(timeout=10) for future in [pool.submit(execute), pool.submit(execute)]]
    assert sum(isinstance(value, ValueError) for value in results) == 1
    assert (export_binding.output_directory / "selection_metadata.json").is_file()


@pytest.mark.parametrize("execute", [False, None, 0, 1, "yes"])
def test_current_public_entry_requires_explicit_execution_before_any_io(execute):
    with patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch("builtins.open", side_effect=AssertionError("table opened")), \
            patch.object(Path, "mkdir", side_effect=AssertionError("debit written")), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            pytest.raises(ValueError, match="Explicit execution"):
        production.export_approved_shared_split_once(ROOT, execute=execute)


def test_omitted_execution_intent_cannot_activate_kernel():
    with patch.object(production, "inspect_administrative_export_approval", side_effect=AssertionError("approval read")), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            pytest.raises(ValueError, match="Explicit execution"):
        production.export_approved_shared_split_once(ROOT)


def test_valid_approval_inspection_reads_only_exact_source_documents():
    allowed = {ROOT / relative for relative in (production.SOURCE_PATHS | production.APPROVAL_SOURCE_PATHS
                                               | {production.PROPOSAL_PATH, production.APPROVAL_PATH})}
    original_read = Path.read_bytes
    reads = []

    def read(path):
        assert path in allowed, "non-source content was read"
        reads.append(path)
        return original_read(path)

    with patch.object(Path, "read_bytes", read), \
            patch("builtins.open", side_effect=AssertionError("shared table opened")), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")):
        inspected = production.inspect_administrative_export_approval(ROOT)
    assert set(reads) == allowed
    assert inspected["approval_id"] == production.GRANT_ID
    assert inspected["approval_sha256"] == production.APPROVAL_SHA256
    assert inspected["administrative_attempts_approved"] == 1
    assert inspected["protected_role_metadata_read_exception"] is True
    assert inspected["existing_sidecar_read_attempt_must_remain_unused"] is True
    assert inspected["gate0_passed"] is False
    assert inspected["institutional_authority_authenticated"] is False


def test_edited_approval_bytes_cannot_grant_access(source_approval_root):
    path = source_approval_root / production.APPROVAL_PATH
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="approval SHA-256 mismatch"):
        production.inspect_administrative_export_approval(source_approval_root)


@pytest.mark.parametrize("keys,value", [
    (("approval_id",), "generated-other-grant"),
    (("status",), "APPROVED_UNLIMITED_ACCESS"),
    (("authority",), "generated-other-owner"),
    (("question",), "generated-shorter-question"),
    (("exact_reply",), "Approve one-attempt scope"),
    (("administrative_attempts_approved",), 2),
    (("administrative_attempts_approved",), True),
    (("input_path",), "data/splits/other.csv"),
    (("expected_canonical_sha256",), "0" * 64),
    (("output_directory",), "outputs/other-ledger"),
    (("projection_role",), "final_source_test"),
    (("projection_domain",), "target"),
    (("protected_role_metadata_read_exception",), ["final_source_test"]),
    (("query_policy", "debit_before_open"), False),
    (("query_policy", "failures_spend_attempt"), False),
    (("query_policy", "refunds"), True),
    (("retries",), 1),
    (("scope_limits", "audio_noise_or_scores_access"), True),
    (("scope_limits", "existing_sidecar_read_attempt_must_remain_unused"), False),
    (("scope_limits", "other_input_reads"), 1),
    (("scope_limits", "protected_rows_or_summaries_in_outputs"), True),
    (("scope_limits", "split_reassignment"), True),
    (("scope_limits", "training_calibration_or_inference"), True),
    (("gate0_passed",), True),
    (("institutional_authority_authenticated",), True),
])
def test_approval_semantic_drift_rejected_even_with_test_only_repin(source_approval_root, monkeypatch, keys, value):
    def change(payload):
        item = payload
        for key in keys[:-1]:
            item = item[key]
        item[keys[-1]] = value

    rewrite_test_approval(source_approval_root, monkeypatch, change)
    with pytest.raises(ValueError, match="scope or exact human decision differs"):
        production.inspect_administrative_export_approval(source_approval_root)


@pytest.mark.parametrize("capture", ["2026-11-18T05:53:34", "2026-11-18T10:53:34+05:00", "invalid"])
def test_approval_capture_requires_valid_utc(source_approval_root, monkeypatch, capture):
    rewrite_test_approval(source_approval_root, monkeypatch,
                          lambda payload: payload.update(captured_utc=capture))
    with pytest.raises(ValueError):
        production.inspect_administrative_export_approval(source_approval_root)


@pytest.mark.parametrize("reason", ["missing", "extra", "malformed_digest"])
def test_approval_source_inventory_and_hash_format_are_fixed(source_approval_root, monkeypatch, reason):
    def change(payload):
        if reason == "missing":
            payload["source_bindings"].pop("AGENTS.md")
        elif reason == "extra":
            payload["source_bindings"]["data/splits/other.csv"] = "0" * 64
        else:
            payload["source_bindings"]["AGENTS.md"] = "invalid"

    rewrite_test_approval(source_approval_root, monkeypatch, change)
    with pytest.raises(ValueError, match="source inventory differs|source SHA-256 mismatch"):
        production.inspect_administrative_export_approval(source_approval_root)


def test_approval_source_byte_drift_rejected(source_approval_root):
    path = source_approval_root / "docs/b5_selection_sidecar_export.md"
    path.write_bytes(path.read_bytes() + b"\nGenerated test-only drift.\n")
    with pytest.raises(ValueError, match="approval source SHA-256 mismatch"):
        production.inspect_administrative_export_approval(source_approval_root)


def test_root_redirection_stops_before_approval_preflight_or_kernel(tmp_path):
    with patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch.object(production, "inspect_b5_software_preflight", side_effect=AssertionError("preflight ran")), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")), \
            pytest.raises(ValueError, match="cannot redirect the fixed project root"):
        production.export_approved_shared_split_once(tmp_path, execute=True)


@pytest.mark.parametrize("stage", ["approval", "preflight"])
def test_admission_failure_stops_before_kernel_or_writes(stage):
    with patch.object(production, "inspect_administrative_export_approval") as approval, \
            patch.object(production, "inspect_b5_software_preflight") as preflight, \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read")):
        if stage == "approval":
            approval.side_effect = ValueError("generated approval failure")
        else:
            approval.return_value = {"generated_source_only": True}
            preflight.side_effect = ValueError("generated preflight failure")
        with pytest.raises(ValueError, match="generated .* failure"):
            production.export_approved_shared_split_once(ROOT, execute=True)
        approval.assert_called_once_with(ROOT)
        if stage == "approval":
            preflight.assert_not_called()
        else:
            preflight.assert_called_once_with(ROOT)


def test_approved_execution_uses_fixed_binding_and_memory_only_audit():
    prepared = generated_prepared()
    source_inspection = {"approval_id": production.GRANT_ID, "generated_source_only": True}
    source_preflight = {"working_tree_clean": False, "generated_source_only": True}
    with patch.object(production, "inspect_administrative_export_approval", return_value=source_inspection) as approval, \
            patch.object(production, "inspect_b5_software_preflight", return_value=source_preflight) as preflight, \
            patch.object(production, "export_bound_split_once", return_value=prepared) as kernel, \
            patch.object(production, "_write_exclusive") as write, \
            patch.object(Path, "read_bytes", side_effect=AssertionError("input or output content read")), \
            patch("builtins.open", side_effect=AssertionError("real content opened")), \
            patch.object(Path, "exists", return_value=False), patch.object(Path, "is_symlink", return_value=False):
        result = production.export_approved_shared_split_once(ROOT, execute=True)
    approval.assert_called_once_with(ROOT)
    preflight.assert_called_once_with(ROOT)
    provenance = f"{production.GRANT_ID}:approval-sha256:{production.APPROVAL_SHA256}"
    kernel.assert_called_once_with(production.AdministrativeExportBinding(
        ROOT / production.SPLIT_PATH, production.EXPECTED_CANONICAL_SHA256, provenance,
        ROOT / production.OUTPUT_DIRECTORY, production.GRANT_ID))
    assert result.prepared is prepared
    audit = json.loads(result.execution_receipt_json)
    assert audit["approval"] == source_inspection
    assert audit["source_environment"] == source_preflight
    assert audit["producer_receipt"] == json.loads(prepared.producer_receipt_json)
    assert audit["status"] == "EXPORTED_SELECTION_ONLY_SIDECAR"
    assert audit["administrative_attempts_spent"] == 1
    assert audit["approved_sidecar_read_attempts_spent"] == 0
    assert audit["sidecar_output_content_reopened"] is False
    assert audit["protected_rows_values_or_summaries_forwarded"] is False
    assert "hidden-generated-sentinel" not in result.execution_receipt_json
    write.assert_called_once_with(ROOT / production.EXECUTION_RECEIPT_PATH, result.execution_receipt_json.encode("utf-8"))


@pytest.mark.parametrize("spent", [False, True])
def test_kernel_failure_audit_uses_existence_only_and_never_retries(spent):
    receipt = ROOT / production.EXECUTION_RECEIPT_PATH
    debit = ROOT / production.OUTPUT_DIRECTORY / (production.GRANT_ID + ".debit.json")

    def exists(path):
        assert path in {receipt, debit}, "unexpected existence query"
        return spent if path == debit else False

    with patch.object(production, "inspect_administrative_export_approval", return_value={}), \
            patch.object(production, "inspect_b5_software_preflight", return_value={}), \
            patch.object(production, "export_bound_split_once", side_effect=ValueError("generated kernel failure")) as kernel, \
            patch.object(production, "_write_exclusive") as write, \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read after failure")), \
            patch("builtins.open", side_effect=AssertionError("content reopened after failure")), \
            patch.object(Path, "exists", exists), patch.object(Path, "is_symlink", return_value=False), \
            pytest.raises(ValueError, match="generated kernel failure"):
        production.export_approved_shared_split_once(ROOT, execute=True)
    assert kernel.call_count == 1
    write.assert_called_once()
    assert write.call_args.args[0] == receipt
    failure = json.loads(write.call_args.args[1])
    assert failure["status"] == "FAILED_ADMINISTRATIVE_EXPORT_NO_RETRY"
    assert failure["administrative_attempts_spent"] == int(spent)
    assert failure["protected_role_metadata_access"] == "not_reverified_after_failure"
    assert failure["refund"] is False and failure["retries"] == 0
    assert failure["approved_sidecar_read_attempts_spent"] == 0


def test_existing_execution_receipt_blocks_kernel_without_replacement():
    with patch.object(production, "inspect_administrative_export_approval", return_value={}), \
            patch.object(production, "inspect_b5_software_preflight", return_value={}), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("receipt replaced")), \
            patch.object(Path, "exists", return_value=True), \
            pytest.raises(ValueError, match="execution receipt already exists"):
        production.export_approved_shared_split_once(ROOT, execute=True)


def test_unavailable_attempt_does_not_write_a_competing_execution_audit():
    with patch.object(production, "inspect_administrative_export_approval", return_value={}), \
            patch.object(production, "inspect_b5_software_preflight", return_value={}), \
            patch.object(production, "export_bound_split_once",
                         side_effect=production.AdministrativeAttemptUnavailable("generated unavailable attempt")) as kernel, \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("loser wrote an audit")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read")), \
            patch.object(Path, "exists", return_value=False), patch.object(Path, "is_symlink", return_value=False), \
            pytest.raises(production.AdministrativeAttemptUnavailable, match="generated unavailable attempt"):
        production.export_approved_shared_split_once(ROOT, execute=True)
    assert kernel.call_count == 1


def test_concurrent_generated_wrappers_preserve_the_winning_execution_audit(tmp_path, monkeypatch):
    raw = generated_csv()
    source = tmp_path / production.SPLIT_PATH
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    receipt = tmp_path / production.EXECUTION_RECEIPT_PATH
    receipt.parent.mkdir(parents=True)
    monkeypatch.setattr(production, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(production, "EXPECTED_CANONICAL_SHA256", hashlib.sha256(raw).hexdigest())
    original_kernel = production.export_bound_split_once
    original_write = production._write_exclusive
    barrier = threading.Barrier(2)
    audit_writes = []

    def kernel(binding):
        assert binding.input_path == source
        barrier.wait(timeout=10)
        return original_kernel(binding)

    def write(path, payload):
        if path == receipt:
            audit_writes.append(payload)
        return original_write(path, payload)

    def execute():
        try:
            return production.export_approved_shared_split_once(tmp_path, execute=True)
        except production.AdministrativeAttemptUnavailable as error:
            return error

    with patch.object(production, "inspect_administrative_export_approval", return_value={"generated_source_only": True}), \
            patch.object(production, "inspect_b5_software_preflight", return_value={"generated_source_only": True}), \
            patch.object(production, "export_bound_split_once", kernel), \
            patch.object(production, "_write_exclusive", write), ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result(timeout=10) for future in [pool.submit(execute), pool.submit(execute)]]
    assert sum(isinstance(result, production.AdministrativeAttemptUnavailable) for result in results) == 1
    winner, = [result for result in results if isinstance(result, production.ApprovedAdministrativeExportResult)]
    assert audit_writes == [winner.execution_receipt_json.encode("utf-8")]
    assert receipt.read_bytes() == audit_writes[0]
    assert json.loads(audit_writes[0])["status"] == "EXPORTED_SELECTION_ONLY_SIDECAR"


@pytest.mark.parametrize("relative", [production.SPLIT_PATH, production.OUTPUT_DIRECTORY, production.EXECUTION_RECEIPT_PATH])
def test_link_redirected_bound_paths_stop_before_kernel(relative, tmp_path):
    target = ROOT / relative
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        return tmp_path / "generated-redirect" if path == target else original_resolve(path, *args, **kwargs)

    with patch.object(production, "inspect_administrative_export_approval", return_value={}), \
            patch.object(production, "inspect_b5_software_preflight", return_value={}), \
            patch.object(production, "export_bound_split_once", side_effect=AssertionError("kernel activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")), \
            patch.object(Path, "resolve", resolve), \
            pytest.raises(ValueError, match="cannot be redirected through links"):
        production.export_approved_shared_split_once(ROOT, execute=True)


def test_new_cli_defaults_to_source_only_review(capsys):
    from argus.models import matched_reference_preflight

    script = ROOT / "scripts/export_b5_selection_sidecar.py"
    main = runpy.run_path(str(script))["main"]
    with patch.object(sys, "argv", [str(script)]), \
            patch.object(production, "inspect_administrative_export_approval", return_value={"generated_source_only": True}), \
            patch.object(matched_reference_preflight, "inspect_b5_software_preflight",
                         return_value={"source_hashes": {}, "working_tree_clean": False}), \
            patch.object(production, "export_approved_shared_split_once", side_effect=AssertionError("export activated")), \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")):
        assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "APPROVED_SOURCE_ONLY_REVIEW"
    assert result["data_content_read_by_this_review"] is False
    assert result["attempt_spent_by_this_review"] is False
    assert result["execution_accounting_inspected"] is False
    assert result["gate0_passed"] is False


def test_copied_export_cli_refuses_execution_before_admission_or_content_io(tmp_path, capsys):
    from argus.models import matched_reference_preflight

    script = tmp_path / "generated-cloned-checkout/scripts/export_b5_selection_sidecar.py"
    script.parent.mkdir(parents=True)
    script.write_bytes((ROOT / "scripts/export_b5_selection_sidecar.py").read_bytes())
    main = runpy.run_path(str(script))["main"]
    with patch.object(sys, "argv", [str(script), "--execute"]), \
            patch.object(production, "inspect_administrative_export_approval", side_effect=AssertionError("producer admission ran")) as approval, \
            patch.object(matched_reference_preflight, "inspect_b5_software_preflight", side_effect=AssertionError("preflight ran")) as preflight, \
            patch.object(production, "export_approved_shared_split_once", side_effect=AssertionError("export activated")) as export, \
            patch.object(production, "_write_exclusive", side_effect=AssertionError("attempt or output written")), \
            patch.object(Path, "read_bytes", side_effect=AssertionError("metadata or audit content read")), \
            patch.object(Path, "open", side_effect=AssertionError("metadata or audit content opened")), \
            patch("builtins.open", side_effect=AssertionError("metadata or ledger opened")), \
            pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    approval.assert_not_called()
    preflight.assert_not_called()
    export.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bound to D:/FYP/Argus; copied checkouts are review-only" in captured.err


def test_source_only_review_does_not_activate_export():
    command = [sys.executable, "-B", str(ROOT / "scripts/review_selection_sidecar_export.py")]
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)["administrative_export_proposal"]
    assert result["administrative_metadata_access_authorised"] is False
    assert result["protected_role_metadata_would_be_read"] is True
    assert result["existing_sidecar_read_attempts_spent"] == 0
    assert subprocess.run([*command, "--export"], capture_output=True).returncode == 2


def test_editing_proposal_flag_cannot_become_authority(tmp_path):
    target = tmp_path / production.PROPOSAL_PATH
    target.parent.mkdir(parents=True)
    payload = json.loads((ROOT / production.PROPOSAL_PATH).read_bytes())
    payload["administrative_metadata_access_authorised"] = True
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="editing flags"):
        production.inspect_administrative_export_proposal(tmp_path)
