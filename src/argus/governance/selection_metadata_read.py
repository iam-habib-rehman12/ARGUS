"""Exclusive one-attempt selection-metadata read kernel.

This low-level binding does not authenticate human authority or safe producer
provenance. A source-backed admission guard must verify those before calling
this kernel. Tests use generated temporary files; no real input is enabled by
constructing a binding or changing an in-memory flag.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

from argus.governance.selection_metadata import (
    MAX_SIDECAR_BYTES, SelectionMetadataReport, parse_selection_metadata,
)

_GRANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class SelectionMetadataReadBinding:
    """Caller-supplied exact input/output binding, not an access permission."""

    grant_id: str
    input_path: Path
    producer_identity: str
    producer_provenance: str
    output_directory: Path
    expected_input_sha256: str | None = None

    @property
    def debit_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.debit.json"

    @property
    def report_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.report.json"

    @property
    def outcome_path(self) -> Path:
        return self.output_directory / f"{self.grant_id}.outcome.json"


@dataclass(frozen=True)
class SelectionMetadataReadResult:
    """Frozen report/outcome returned from memory without a second file read."""

    report: SelectionMetadataReport
    outcome_json: str

    def to_dict(self) -> dict[str, object]:
        return {"metadata_report": self.report.to_dict(), "read_outcome": json.loads(self.outcome_json)}


class SelectionMetadataAttemptUnavailable(ValueError):
    """An existing debit/output rejects a caller before input access."""


def _validate_binding(binding) -> None:
    # Complete this check before any directory creation, receipt or input open.
    if (type(binding) is not SelectionMetadataReadBinding
            or type(binding.grant_id) is not str or not _GRANT_ID.fullmatch(binding.grant_id)
            or not isinstance(binding.input_path, Path) or not binding.input_path.is_absolute()
            or ".." in binding.input_path.parts
            or not isinstance(binding.output_directory, Path) or not binding.output_directory.is_absolute()
            or ".." in binding.output_directory.parts
            or type(binding.producer_identity) is not str or not binding.producer_identity.strip()
            or type(binding.producer_provenance) is not str or not binding.producer_provenance.strip()
            or (binding.expected_input_sha256 is not None
                and (type(binding.expected_input_sha256) is not str
                     or re.fullmatch(r"[0-9a-f]{64}", binding.expected_input_sha256) is None))):
        raise ValueError("Selection metadata read needs complete exact input, producer, output and grant bindings")
    resolved_input = binding.input_path.resolve()
    if resolved_input in tuple(path.resolve() for path in (binding.debit_path, binding.report_path, binding.outcome_path)):
        raise ValueError("Selection metadata input cannot be a debit, report or outcome destination")


def _write_exclusive(path: Path, payload: bytes) -> None:
    """Never replace existing output; durable debit precedes the input open."""
    with open(path, "xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def read_bound_selection_metadata_once(binding: SelectionMetadataReadBinding) -> SelectionMetadataReadResult:
    """Spend one exact grant before one bounded content-open, with no refund.

    Missing bindings stop before all output/input I/O. A source guard must
    separately check authority, exact approved input and producer evidence.
    The exclusively created debit is permanently spent even if its write is
    partial or its fsync fails. Existing debit paths, including partial files,
    reject another attempt before input open. Output paths are derived from
    one bound grant/output pair. The admission guard must pin that pair:
    constructing another output directory does not carry authorization, and
    the kernel alone does not enforce a registry of grants across directories.
    """
    _validate_binding(binding)
    binding.output_directory.mkdir(parents=True, exist_ok=True)
    # Do not read existing receipts/reports to decide whether to retry.
    if os.path.lexists(binding.debit_path):
        raise SelectionMetadataAttemptUnavailable("Selection metadata grant already spent; no retry permitted")
    if os.path.lexists(binding.report_path) or os.path.lexists(binding.outcome_path):
        raise SelectionMetadataAttemptUnavailable("Selection metadata report or outcome destination already exists")
    debit = {
        "schema_version": 1, "record_kind": "selection_metadata_attempt_debit",
        "grant_id": binding.grant_id, "input_path": str(binding.input_path),
        "producer_identity": binding.producer_identity,
        "producer_provenance": binding.producer_provenance,
        "expected_input_sha256": binding.expected_input_sha256,
        "query_unit": "one_attempted_open_of_exact_bound_selection_metadata_sidecar",
        "queries_spent": 1, "refunded": False, "retry_permitted": False,
        "status": "DEBITED_BEFORE_CONTENT_OPEN",
        "authority_authenticated_by_kernel": False,
    }
    try:
        _write_exclusive(binding.debit_path, _canonical(debit).encode("utf-8"))
    except FileExistsError as error:
        # The exclusive create also closes the race after the existence check.
        raise SelectionMetadataAttemptUnavailable("Selection metadata grant already spent; no retry permitted") from error

    stage = "content_open_and_read"
    try:
        with open(binding.input_path, "rb") as stream:
            raw = stream.read(MAX_SIDECAR_BYTES + 1)
        stage = "input_digest_validation"
        if (binding.expected_input_sha256 is not None
                and hashlib.sha256(raw).hexdigest() != binding.expected_input_sha256):
            raise ValueError("Selection metadata input SHA-256 mismatch; attempt spent with no retry")
        stage = "metadata_parse_and_validation"
        report = parse_selection_metadata(raw)
        stage = "report_write"
        _write_exclusive(binding.report_path, report.report_json.encode("utf-8"))
        outcome = {
            "schema_version": 1, "record_kind": "selection_metadata_read_outcome",
            "grant_id": binding.grant_id, "status": "COMPLETED",
            "queries_spent": 1, "refunded": False, "retry_permitted": False,
            "input_content_opens": 1, "sidecar_sha256": hashlib.sha256(raw).hexdigest(),
            "expected_input_sha256": binding.expected_input_sha256,
            "metadata_report_sha256": report.sha256,
            "debit_path": str(binding.debit_path), "report_path": str(binding.report_path),
            "authority_authenticated_by_kernel": False,
        }
        outcome_json = _canonical(outcome)
        stage = "outcome_write"
        _write_exclusive(binding.outcome_path, outcome_json.encode("utf-8"))
        return SelectionMetadataReadResult(report, outcome_json)
    except Exception as error:
        failure = {
            "schema_version": 1, "record_kind": "selection_metadata_read_outcome",
            "grant_id": binding.grant_id, "status": "FAILED_ATTEMPT_SPENT",
            "queries_spent": 1, "refunded": False, "retry_permitted": False,
            "failure_stage": stage, "failure_type": type(error).__name__,
            "authority_authenticated_by_kernel": False,
        }
        try:
            _write_exclusive(binding.outcome_path, _canonical(failure).encode("utf-8"))
        except Exception:
            # Retain the first failure and the exclusive debit. Never replace a
            # partial outcome or refund an attempt when outcome writing fails.
            pass
        raise
