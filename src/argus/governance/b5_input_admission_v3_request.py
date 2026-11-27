"""Review the exact proposed v3 metadata batch from source evidence only."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from argus.governance import b5_input_admission as historical
from argus.governance.matched_reference_input_projection import (
    MAX_MACHINE_INPUT_BYTES, MAX_NOISE_INPUT_BYTES,
)
from argus.governance.matched_reference_input_read_v3 import CONTRACT_ID
from argus.governance.matched_reference_machine_paths_v3 import (
    FROZEN_SOURCES, PACKAGE_KIND, PATH_CONTRACT, inspect_machine_path_binding,
)
from argus.models.matched_reference_preflight import inspect_b5_software_preflight


REQUEST_ID = "b5-matched-reference-input-admission-03-v3"
REQUEST_PATH = "configs/evaluation/b5_matched_reference_input_admission_v3.json"
OUTPUT_DIRECTORY = "outputs/b5_matched_reference_input_admission_v3"
INVOCATION_PATH = "outputs/b5_matched_reference_input_admission_v3.invocation.json"
APPROVAL_PATH = "docs/audits/b5_input_admission_v3_2026_11_27/approval.json"
REVIEW_PATH = "docs/b5_input_admission_v3_readiness.md"
SOURCE_PATHS = historical.SOURCE_PATHS | FROZEN_SOURCES | {
    historical.PROPOSAL_PATH,
    PATH_CONTRACT,
    REVIEW_PATH,
    "docs/environment/b5_machine_path_v3_verification_2026_11_25.json",
    "scripts/review_b5_input_admission_v3.py",
    "src/argus/governance/b5_input_admission_v3_execution.py",
    "src/argus/governance/b5_input_admission_v3_request.py",
    "src/argus/governance/matched_reference_input_diagnostics_v2.py",
    "src/argus/governance/matched_reference_input_read_v3.py",
    "src/argus/governance/matched_reference_machine_paths_v3.py",
    "tests/governance/test_b5_input_admission_v3_request.py",
    "tests/governance/test_matched_reference_machine_paths_v3.py",
}


def expected_request() -> dict[str, object]:
    """Build the requested scope from the adopted protocol and existing source pins."""
    request = historical.expected_request()
    request.update(
        schema_version=3,
        request_id=REQUEST_ID,
        status="PENDING_EXACT_METADATA_SCOPE",
        prepared_date="2026-11-27",
        reader_contract_id=CONTRACT_ID,
        machine_package_kind=PACKAGE_KIND,
        machine_path_contract=PATH_CONTRACT,
        output_directory=OUTPUT_DIRECTORY,
        invocation_path=INVOCATION_PATH,
        approval_path=APPROVAL_PATH,
        prior_v2_closure="docs/audits/b5_input_admission_v2_2026_11_25/closure.json",
    )
    request["inputs"][0]["byte_capacity"] = MAX_MACHINE_INPUT_BYTES
    request["inputs"][1]["byte_capacity"] = MAX_NOISE_INPUT_BYTES
    request["output_names"] = [
        name.replace(historical.REQUEST_ID, REQUEST_ID, 1)
        for name in request["output_names"]
    ]
    request["query_policy"]["initial_report_delivery"] = "returned_buffers_only"
    request["query_policy"]["durable_invocation_before_kernel"] = True
    return request


def _source_bytes(root: Path, relative: str) -> bytes:
    path = root / relative
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError(f"V3 source file is missing or redirected: {relative}")
    return path.read_bytes()


def inspect_request(root: Path, *, require_committed: bool = False) -> dict[str, object]:
    """Verify the proposed scope without inspecting metadata, audio or live receipts."""
    root = root.resolve()
    raw = _source_bytes(root, REQUEST_PATH)
    request = json.loads(raw, object_pairs_hook=historical._unique_keys,
                         parse_constant=historical._reject_constant)
    expected = expected_request()
    if (type(request) is not dict or set(request) != set(expected) | {"source_bindings"}
            or historical._canonical({key: request[key] for key in expected})
            != historical._canonical(expected)):
        raise ValueError("V3 request differs from the proposed fixed scope")
    pins = request["source_bindings"]
    if type(pins) is not dict or set(pins) != SOURCE_PATHS:
        raise ValueError("V3 request source inventory differs")
    for relative, pin in pins.items():
        if hashlib.sha256(_source_bytes(root, relative)).hexdigest() != pin:
            raise ValueError(f"V3 source SHA-256 mismatch: {relative}")

    historical.inspect_b5_input_admission_request(root)
    machine_paths = inspect_machine_path_binding(root)
    preflight = inspect_b5_software_preflight(root, require_committed=require_committed)
    return {
        "status": "SOURCE_READY_REAL_METADATA_NO_GO",
        "request_id": REQUEST_ID,
        "request_sha256": hashlib.sha256(raw).hexdigest(),
        "inputs": request["inputs"],
        "output_directory": OUTPUT_DIRECTORY,
        "invocation_path": INVOCATION_PATH,
        "approval_path": APPROVAL_PATH,
        "query_policy": request["query_policy"],
        "limits": request["limits"],
        "machine_path_binding": asdict(machine_paths),
        "prior_v2_grant_closed": True,
        "checked_request_source_bindings": len(pins),
        "producing_commit": preflight["producing_commit"],
        "working_tree_clean": preflight["working_tree_clean"],
    }
