"""ADMINISTRATIVE shared-split buffer projection, not access authorization.

The caller's shared CSV buffer may include protected-role metadata. Parsing
and routing these supplied bytes is administrative processing after access;
it is not a way to read a mixed manifest under a selection-only read grant.
No upstream or output file is opened by this codec. Real use requires a
separately authorized administrative exception and source admission.
"""

import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import re

from argus.data.split import REQUIRED_ROLES, SPLIT_COLUMNS
from argus.governance.selection_metadata import parse_selection_metadata

MAX_SPLIT_BYTES = 64 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _opaque(value) -> bool:
    return (type(value) is str and bool(value.strip())
            and all(ord(character) >= 32 and ord(character) != 127 for character in value))


@dataclass(frozen=True)
class SelectionSidecarExport:
    """Immutable projected sidecar and administrative producer receipt."""

    sidecar_bytes: bytes
    producer_receipt_json: str

    def to_dict(self) -> dict[str, object]:
        return {"sidecar": json.loads(self.sidecar_bytes),
                "producer_receipt": json.loads(self.producer_receipt_json)}


def prepare_selection_sidecar_export(
    raw_split_csv: bytes, expected_canonical_sha256: str, provenance_ref: str,
) -> SelectionSidecarExport:
    """Project source-selection declarations from one supplied ADMIN buffer.

    The expected digest is supplied by a separate source/admission decision.
    This function authenticates neither that decision nor permission to read
    the shared source. Canonical LF hashing matches ``sha256_text_lf`` without
    invoking its file-reading implementation. All produced counts arise from
    selected rows; no configured sample count or lineage identity is invented.
    """
    if (type(raw_split_csv) is not bytes or not raw_split_csv
            or len(raw_split_csv) > MAX_SPLIT_BYTES):
        raise ValueError("Administrative split requires nonempty bytes within software capacity")
    if type(expected_canonical_sha256) is not str or not _SHA256.fullmatch(expected_canonical_sha256):
        raise ValueError("Administrative split requires an expected canonical SHA-256 declaration")
    if not _opaque(provenance_ref):
        raise ValueError("Administrative export requires an opaque provenance reference")
    try:
        text = raw_split_csv.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Administrative split must be UTF-8 CSV") from error
    canonical_text = text.replace("\r\n", "\n").replace("\r", "\n")
    source_canonical_sha256 = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
    if source_canonical_sha256 != expected_canonical_sha256:
        raise ValueError("Administrative split canonical SHA-256 differs from the expected declaration")

    selected = []
    seen_selected_ids = set()
    role_index = SPLIT_COLUMNS.index("split_role")
    try:
        rows = csv.reader(StringIO(canonical_text, newline=""), strict=True)
        header = next(rows, None)
        if header is None or tuple(header) != SPLIT_COLUMNS:
            raise ValueError("Administrative split header must match the exact frozen SPLIT_COLUMNS")
        for fields in rows:
            if len(fields) != len(SPLIT_COLUMNS):
                raise ValueError("Administrative split row has extra or missing CSV fields")
            # The whole shared buffer is administratively parsed. After shape
            # validation, consult routing before interpreting any other values.
            role = fields[role_index]
            if role not in REQUIRED_ROLES:
                raise ValueError("Administrative split row has a missing or unknown routing role")
            if role != "model_selection_source":
                continue
            row = dict(zip(SPLIT_COLUMNS, fields))
            if (row["domain"] != "source" or row["section"] not in ("00", "01", "02")
                    or row["condition_label"] not in ("normal", "anomaly")
                    or row["provided_partition"] != "source_test" or row["task_role"] != "test"
                    or row["access_class"] != "development"):
                raise ValueError("Selected row violates source-selection role/condition semantics")
            parent_id = row["file_id"]
            if not _opaque(parent_id) or parent_id in seen_selected_ids:
                raise ValueError("Selected parent identities must be distinct opaque strings")
            seen_selected_ids.add(parent_id)
            selected.append({
                "parent_id": parent_id, "role": "model_selection_source", "domain": "source",
                "section": row["section"], "label": row["condition_label"],
                "recording_id": None, "session_id": None, "machine_id": None, "proposed_unit_id": None,
                "evidence_refs": [provenance_ref, f"administrative-selection-row:{parent_id}"],
                "relations": [],
            })
    except csv.Error as error:
        raise ValueError("Administrative split has malformed CSV syntax") from error
    if not selected:
        raise ValueError("Administrative split has no source-selection rows to export")

    digest_ref = f"administrative-shared-split-canonical-sha256:{source_canonical_sha256}"
    # References remain opaque and distinct even if a caller uses a digest or
    # row reference as the supplied provenance label. No referenced file opens.
    for parent in selected:
        parent["evidence_refs"] = sorted(set(parent["evidence_refs"]))
    payload = {"schema_version": 1, "parents": sorted(selected, key=lambda parent: parent["parent_id"]),
               "provenance_refs": sorted({provenance_ref, digest_ref})}
    sidecar_bytes = _canonical(payload).encode("utf-8")
    parse_selection_metadata(sidecar_bytes)  # Check the exact approved output format from these same bytes.
    receipt = {
        "schema_version": 1, "record_kind": "administrative_selection_sidecar_buffer_projection",
        "source_access_class": "shared_administrative_split_metadata_buffer",
        "source_raw_sha256": hashlib.sha256(raw_split_csv).hexdigest(),
        "source_canonical_lf_sha256": source_canonical_sha256,
        "source_byte_count": len(raw_split_csv), "source_byte_capacity": MAX_SPLIT_BYTES,
        "selected_parent_count": len(selected), "sidecar_sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
        "sidecar_byte_count": len(sidecar_bytes), "producer_provenance_ref": provenance_ref,
        "projection_role": "model_selection_source",
        "unknown_fields_preserved": ["recording_id", "session_id", "machine_id", "proposed_unit_id"],
        "upstream_file_io_performed_by_codec": False, "output_file_io_performed_by_codec": False,
        "administrative_access_authority_authenticated": False, "access_permission_granted_by_codec": False,
        "nonselected_rows_or_fields_forwarded": False, "lineage_or_groups_inferred": False,
        "independence_verified": False, "evidence_references_followed": False,
        "audio_bytes_read_by_codec": False, "metrics_or_inference_computed": False,
        "source_handling_note": "The shared buffer is supplied and administratively parsed before selection projection. This does not prove protected metadata unread or authorize shared-source access. Real use needs a separately approved administrative exception/source admission; the selection-only read grant is insufficient.",
    }
    return SelectionSidecarExport(sidecar_bytes, _canonical(receipt))
