"""Invoke the reviewed v3 metadata kernel once after scoped approval."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

from argus.governance import b5_input_admission_v3_request as request
from argus.governance import b5_input_admission_v3_seal as seal
from argus.governance.b5_input_admission import (
    ARCHIVE_ROLE_CONFIG, ARCHIVE_ROLE_CONFIG_SHA256, NOISE_CANONICAL_SHA256, NOISE_PATH,
    PROJECT_ROOT, SPLIT_CANONICAL_SHA256, SPLIT_PATH, _canonical, _reject_constant, _unique_keys,
)
from argus.governance.matched_reference_input_diagnostics_v2 import diagnostic_failure_record
from argus.governance.matched_reference_input_projection import ArchiveRoleBinding
from argus.governance.matched_reference_input_read import (
    MatchedReferenceInputAttemptUnavailable, MatchedReferenceInputReadBinding,
    MatchedReferenceInputReadFailed, MatchedReferenceInputReadResult, _unredirected,
)
from argus.governance.matched_reference_input_read_v3 import (
    MatchedReferenceInputReadBindingV3, read_bound_matched_reference_inputs_once,
)
from argus.governance.matched_reference_machine_paths_v3 import MachinePathBinding
from argus.governance.selection_metadata_read import _write_exclusive


def _check_approval(root: Path, approval_pin: str, review: dict[str, object]) -> None:
    raw = request._source_bytes(root, request.APPROVAL_PATH)
    if hashlib.sha256(raw).hexdigest() != approval_pin:
        raise ValueError("V3 approval digest differs")
    decision = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    fields = {"schema_version", "request_id", "request_sha256", "reviewed_commit",
              "scope_approved", "reviewer", "decision_date", "exact_decision"}
    if (type(decision) is not dict or set(decision) != fields
            or type(decision["schema_version"]) is not int or decision["schema_version"] != 3
            or decision["request_id"] != request.REQUEST_ID
            or decision["request_sha256"] != review["request_sha256"]
            or decision["scope_approved"] is not True
            or any(type(decision[key]) is not str or not decision[key].strip()
                   for key in ("reviewer", "decision_date", "exact_decision"))
            or type(decision["reviewed_commit"]) is not str
            or not re.fullmatch(r"[0-9a-f]{40}", decision["reviewed_commit"])):
        raise ValueError("V3 approval must identify the exact reviewed scope and its decision")
    committed = subprocess.check_output(
        ["git", "show", f"{decision['reviewed_commit']}:{request.REQUEST_PATH}"], cwd=root,
    )
    if hashlib.sha256(committed).hexdigest() != decision["request_sha256"]:
        raise ValueError("V3 request differs from the approved reviewed commit")


def execute_once(root: Path) -> MatchedReferenceInputReadResult:
    """Use only the fixed original checkout, metadata paths and destination."""
    approval_pin = seal.APPROVAL_SHA256
    if type(approval_pin) is not str or not re.fullmatch(r"[0-9a-f]{64}", approval_pin):
        raise PermissionError("V3 requires approval of the exact metadata exceptions")
    if root != PROJECT_ROOT:
        raise ValueError("V3 execution requires the fixed original project root")
    _unredirected(root)
    review = request.inspect_request(root, require_committed=True)
    _check_approval(root, approval_pin, review)

    role_source = request._source_bytes(root, ARCHIVE_ROLE_CONFIG)
    if hashlib.sha256(role_source).hexdigest() != ARCHIVE_ROLE_CONFIG_SHA256:
        raise ValueError("V3 archive-role source digest differs")
    groups = tomllib.loads(role_source.decode())["archive_groups"]
    archive_roles = ArchiveRoleBinding(
        tuple(groups["training"]), tuple(groups["evaluation"]), ARCHIVE_ROLE_CONFIG_SHA256,
    )
    binding = MatchedReferenceInputReadBindingV3(
        MatchedReferenceInputReadBinding(
            request.REQUEST_ID,
            root / SPLIT_PATH, SPLIT_CANONICAL_SHA256,
            root / NOISE_PATH, NOISE_CANONICAL_SHA256,
            f"{request.REQUEST_ID}:approval-sha256:{approval_pin}",
            root / request.OUTPUT_DIRECTORY, archive_roles,
        ),
        MachinePathBinding(**review["machine_path_binding"]),
    )
    invocation = root / request.INVOCATION_PATH
    _unredirected(invocation)
    try:
        _write_exclusive(invocation, _canonical({
            "schema_version": 3,
            "grant_id": request.REQUEST_ID,
            "request_sha256": review["request_sha256"],
            "approval_sha256": approval_pin,
            "producing_commit": review["producing_commit"],
            "status": "INVOKED_BEFORE_KERNEL_RESERVATION",
        }).encode())
    except FileExistsError:
        raise MatchedReferenceInputAttemptUnavailable("V3 invocation is already spent") from None

    try:
        return read_bound_matched_reference_inputs_once(binding)
    except MatchedReferenceInputReadFailed:
        raise
    except Exception as error:
        outcome_json = _canonical({
            "schema_version": 3,
            "grant_id": request.REQUEST_ID,
            "status": "FAILED_ATTEMPT_SPENT_BEFORE_METADATA_CONTENT_OPEN",
            "input_content_open_attempts": 0,
            "packages_admitted": False,
            "diagnostic": diagnostic_failure_record(error),
        })
    raise MatchedReferenceInputReadFailed(outcome_json) from None
