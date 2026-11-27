"""Verify the fixed B5 machine panel without exposing or caching waveform samples."""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess

from argus.audio.matched_reference_waveform_buffers import (
    RECORDING_SAMPLES, RECORDING_WINDOWS, SAMPLE_RATE_HZ, WINDOW_SAMPLES,
    verify_machine_waveform_buffer,
)
from argus.data.leakage import validate_development_identity
from argus.governance import b5_waveform_verification_seal as seal
from argus.governance.b5_input_admission import PROJECT_ROOT, _canonical
from argus.governance.b5_input_admission_v3_request import OUTPUT_DIRECTORY as ADMISSION_OUTPUT
from argus.governance.matched_reference_admitted_packages import (
    CLOSURE_PATH, CLOSURE_SHA256, ClosedAdmission, _object, _pinned_object,
    inspect_closed_admission, load_admitted_packages,
)
from argus.governance.matched_reference_input_projection import _relative
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.matched_reference_preflight import inspect_b5_software_preflight


SCOPE_ID = "b5-machine-waveform-verification-v1"
SCOPE_PATH = "configs/evaluation/b5_machine_waveform_verification_v1.json"
APPROVAL_PATH = "docs/audits/b5_machine_waveform_verification_v1/approval.json"
DESTINATION = "outputs/b5_machine_waveform_verification_v1"
MAX_WAV_BYTES = 4 * 1024 * 1024
COHORT_OPERATIONS = {
    "model_train_source_normal": "model_fitting",
    "threshold_calibration_source": "normal_only_threshold_fitting",
    "model_selection_source": "model_comparison",
}
SOURCE_PATHS = (
    "docs/b5_machine_waveform_verification_scope.md",
    "scripts/review_b5_machine_waveform_verification.py",
    "src/argus/governance/b5_waveform_verification.py",
    "src/argus/governance/matched_reference_admitted_packages.py",
    "src/argus/audio/matched_reference_waveform_buffers.py",
    "tests/governance/test_b5_waveform_verification.py",
)


@dataclass(frozen=True)
class Artifact:
    buffer_key: str
    relative_path: str
    sha256: str
    maximum_bytes: int


class WaveformVerificationFailed(ValueError):
    """A failed attempt with only bounded, aggregate accounting."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__("B5 machine waveform verification stopped")


def _source_bytes(root: Path, relative: str | Path) -> bytes:
    path = root / relative
    _unredirected(path)
    return path.read_bytes()


def _artifacts(binding: ClosedAdmission, outcome: dict) -> tuple[Artifact, ...]:
    prefix = f"{ADMISSION_OUTPUT}/{binding.grant_id}"
    return (
        Artifact("outcome_bytes", f"{prefix}.outcome.json", binding.outcome_sha256, 1024 * 1024),
        Artifact("audit_bytes", f"{prefix}.audit.json", outcome["audit_sha256"], 1024 * 1024),
        Artifact("machine_bytes", f"{ADMISSION_OUTPUT}/machine_inputs.json",
                 outcome["machine_package_sha256"], 128 * 1024 * 1024),
        Artifact("noise_bytes", f"{ADMISSION_OUTPUT}/noise_inputs.json",
                 outcome["noise_package_sha256"], 128 * 1024 * 1024),
    )


def expected_scope(root: Path, binding: ClosedAdmission) -> dict:
    closure = _pinned_object(_source_bytes(root, CLOSURE_PATH), CLOSURE_SHA256, "Admission closure")
    artifacts = _artifacts(binding, closure["initial_outcome"])
    return {
        "schema_version": 1,
        "scope_id": SCOPE_ID,
        "admission_grant_id": binding.grant_id,
        "admission_closure_sha256": CLOSURE_SHA256,
        "artifacts_in_read_order": [asdict(artifact) for artifact in artifacts],
        "machine_role_checks": COHORT_OPERATIONS.copy(),
        "machine_wav": {"channels": 1, "sample_width_bytes": 2, "sample_rate_hz": SAMPLE_RATE_HZ,
                        "samples": RECORDING_SAMPLES, "windows": RECORDING_WINDOWS,
                        "window_samples": WINDOW_SAMPLES, "maximum_bytes_per_parent": MAX_WAV_BYTES},
        "maximum_attempts": 1,
        "maximum_content_opens_per_artifact_or_parent": 1,
        "stop_on_first_failure": True,
        "destination": DESTINATION,
        "noise_audio_open_budget": 0,
        "experiment_query_budget": 0,
        "source_sha256": {path: hashlib.sha256(_source_bytes(root, path)).hexdigest()
                          for path in SOURCE_PATHS},
    }


def inspect_scope(root: Path, *, require_committed: bool = False) -> dict:
    """Review source and closure only, before inspecting any runtime path."""
    root = root.resolve()
    binding = inspect_closed_admission(root)
    raw = _source_bytes(root, SCOPE_PATH)
    scope = _object(raw)
    if _canonical(scope) != _canonical(expected_scope(root, binding)):
        raise ValueError("B5 waveform request differs from the fixed reviewed scope")
    preflight = inspect_b5_software_preflight(root, require_committed=require_committed)
    return {"scope": scope, "scope_sha256": hashlib.sha256(raw).hexdigest(),
            "producing_commit": preflight["producing_commit"],
            "working_tree_clean": preflight["working_tree_clean"],
            "activation_seal_installed": seal.APPROVAL_SHA256 is not None}


def _read_once(path: Path, maximum_bytes: int, account_open) -> bytes:
    _unredirected(path)
    named = path.stat()
    if not stat.S_ISREG(named.st_mode) or named.st_size > maximum_bytes:
        raise ValueError("Input is not a bounded regular file")
    account_open()
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(named, opened):
            raise ValueError("Input file identity changed before reading")
        _unredirected(path)
        payload = stream.read(maximum_bytes + 1)
    if len(payload) > maximum_bytes:
        raise ValueError("Input exceeded its byte capacity")
    return payload


def _verify_batch(
    root: Path, binding: ClosedAdmission, artifacts: tuple[Artifact, ...],
    destination: Path, scope_sha256: str, producing_commit: str,
) -> dict:
    """Run the fixed machine-only batch after the caller establishes authority."""
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    attempted = Counter()
    verified = Counter()
    current = "debit"

    def opened():
        attempted[current] += 1

    try:
        _write_exclusive(destination / "debit.json", _canonical({
            "scope_id": SCOPE_ID, "scope_sha256": scope_sha256,
            "producing_commit": producing_commit, "attempts_spent": 1,
        }).encode())
        current = "admitted_artifacts"
        buffers = {}
        for artifact in artifacts:
            payload = _read_once(root / artifact.relative_path, artifact.maximum_bytes, opened)
            if hashlib.sha256(payload).hexdigest() != artifact.sha256:
                raise ValueError("Artifact digest differs from the approved scope")
            buffers[artifact.buffer_key] = payload
        current = "validate_package_roles_and_paths"
        packages = load_admitted_packages(binding, **buffers)
        planned = []
        for parent in packages.machine_parents:
            operation = COHORT_OPERATIONS[parent.identity.split_role]
            validate_development_identity(parent.identity, operation=operation)
            relative = _relative(parent.repository_relative_path, raw_audio=True)
            path = root / relative
            if not path.is_relative_to(root / binding.machine_paths.raw_root_relative_path):
                raise ValueError("Machine path falls outside the bound raw root")
            planned.append((parent, operation, path))
        current = "machine_waveforms"
        lineage = []
        for parent, operation, path in planned:
            waveform = _read_once(path, MAX_WAV_BYTES, opened)
            checked = verify_machine_waveform_buffer(
                packages, file_id=parent.identity.file_id, operation=operation, wav_bytes=waveform,
            )
            verified[parent.identity.split_role] += 1
            lineage.append(asdict(checked))
        current = "publish_result"
        result = {
            "scope_id": SCOPE_ID, "scope_sha256": scope_sha256, "producing_commit": producing_commit,
            "status": "COMPLETED", "attempts_spent": 1, "opened": dict(attempted),
            "verified_machine_parents_by_role": dict(verified),
            "verified_windows": len(lineage) * RECORDING_WINDOWS,
        }
        content = _canonical({**result, "lineage": lineage}).encode()
        prepared = destination / "result.prepared.json"
        _write_exclusive(prepared, content)
        os.link(prepared, destination / "result.json")
        return {**result, "result_sha256": hashlib.sha256(content).hexdigest()}
    except Exception:
        failure = {
            "scope_id": SCOPE_ID, "scope_sha256": scope_sha256, "producing_commit": producing_commit,
            "status": "FAILED_ATTEMPT_SPENT", "attempts_spent": 1, "failure_stage": current,
            "opened": dict(attempted), "verified_machine_parents_by_role": dict(verified),
        }
        try:
            _write_exclusive(destination / "failure.json", _canonical(failure).encode())
        except OSError:
            pass  # The exclusive destination still prevents reuse.
    raise WaveformVerificationFailed(failure) from None


def _verify_approval(root: Path, pin: str, review: dict) -> None:
    approval = _pinned_object(_source_bytes(root, APPROVAL_PATH), pin, "Approval")
    required = {"scope_id", "scope_sha256", "reviewed_commit", "approved_by",
                "decision_date", "exact_decision"}
    if (set(approval) != required or approval["scope_id"] != SCOPE_ID
            or approval["scope_sha256"] != review["scope_sha256"]
            or not all(type(approval[key]) is str and approval[key].strip()
                       for key in ("approved_by", "decision_date", "exact_decision", "reviewed_commit"))
            or not re.fullmatch(r"[0-9a-f]{40}", approval["reviewed_commit"])):
        raise ValueError("Approval must bind the exact waveform verification scope")
    committed = subprocess.check_output(
        ["git", "show", f"{approval['reviewed_commit']}:{SCOPE_PATH}"], cwd=root,
    )
    if hashlib.sha256(committed).hexdigest() != review["scope_sha256"]:
        raise ValueError("Approval does not match the committed waveform scope")


def execute_approved(root: Path) -> dict:
    pin = seal.APPROVAL_SHA256
    if type(pin) is not str or not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise PermissionError("The exact B5 waveform verification scope requires approval")
    if root != PROJECT_ROOT:
        raise ValueError("B5 waveform verification requires the original project root")
    _unredirected(root)
    review = inspect_scope(root, require_committed=True)
    _verify_approval(root, pin, review)
    binding = inspect_closed_admission(root)
    artifacts = tuple(Artifact(**item) for item in review["scope"]["artifacts_in_read_order"])
    return _verify_batch(root, binding, artifacts, root / DESTINATION,
                         review["scope_sha256"], review["producing_commit"])
