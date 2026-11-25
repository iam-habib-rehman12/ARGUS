"""Producer-aligned machine paths; pure supplied-buffer projection only.

V1/v2 expected a repository-relative path where the configured producer emits
one relative to its raw root. V3 preserves the exact source path and adds an
explicit repository path under a supplied, source-verified root binding.
No file I/O, real metadata authority or change to the frozen v2 codec.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import PurePosixPath
import tomllib

from argus.governance.matched_reference_input_projection import (
    MatchedReferenceInputProjection, MACHINE_ROLES, REQUIRED_ROLES,
    SPLIT_COLUMNS, MAX_MACHINE_INPUT_BYTES, _MACHINE_FIELDS, _UNKNOWN,
)
from argus.governance.matched_reference_input_projection_v2 import (
    _csv, _opaque, _hash, _relative, _finish, _canonical,
)
from argus.governance.matched_reference_input_diagnostics_v2 import (
    DiagnosticCode, InputAdmissionRejected, sanitize_rejections,
)
from argus.governance.b5_input_admission import _unique_keys, _reject_constant

CONTRACT_ID = 'b5-machine-path-projection-v3'
PACKAGE_KIND = 'matched_reference_machine_input_declarations_v3'
PATH_CONTRACT = 'configs/evaluation/b5_machine_path_contract_v3.json'
MANIFEST_CONFIG = 'configs/data/mimii_due_pump_manifest.toml'
AUDIT_CONFIG = 'configs/data/mimii_due_pump_audio_audit.toml'
FROZEN_SOURCES = frozenset({MANIFEST_CONFIG, AUDIT_CONFIG,
    'src/argus/data/manifest.py', 'src/argus/data/split.py',
    'src/argus/governance/matched_reference_input_projection_v2.py',
    'src/argus/governance/matched_reference_input_read_v2.py',
    'docs/audits/b5_input_admission_v2_2026_11_25/approval.json',
    'docs/audits/b5_input_admission_v2_2026_11_25/closure.json'})


@dataclass(frozen=True)
class MachinePathBinding:
    raw_root_relative_path: str
    machine_type: str
    manifest_id: str
    manifest_config_sha256: str
    audit_config_sha256: str


@sanitize_rejections
def validate_machine_path_binding(binding):
    if type(binding) is not MachinePathBinding:
        raise InputAdmissionRejected(DiagnosticCode.PROVENANCE_INVALID) from None
    if binding.machine_type != 'pump' or binding.manifest_id != 'mimii-due-pump-recordings-v1':
        raise InputAdmissionRejected(DiagnosticCode.PROVENANCE_INVALID) from None
    _hash(binding.manifest_config_sha256, diagnostic_code=DiagnosticCode.PROVENANCE_INVALID)
    _hash(binding.audit_config_sha256, diagnostic_code=DiagnosticCode.PROVENANCE_INVALID)
    root = _relative(binding.raw_root_relative_path)
    if not root.startswith('data/raw/') or len(PurePosixPath(root).parts) < 4:
        raise InputAdmissionRejected(DiagnosticCode.PROVENANCE_INVALID) from None


@sanitize_rejections
def repository_relative_machine_path(source_path, binding, partition):
    validate_machine_path_binding(binding)
    source_path = _relative(source_path)
    parts = PurePosixPath(source_path).parts
    if (len(parts) != 3 or parts[0] != binding.machine_type or parts[1] != partition
            or partition not in {'train', 'source_test'} or PurePosixPath(source_path).suffix != '.wav'):
        raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
    return _relative(binding.raw_root_relative_path + '/' + source_path, raw_audio=True)


def inspect_machine_path_binding(root):
    """Read only fixed source configuration and frozen source pins, never data."""
    contract_path = root / PATH_CONTRACT
    if contract_path.is_symlink() or contract_path.resolve() != contract_path:
        raise ValueError('Machine-path source contract is redirected')
    contract = json.loads(contract_path.read_bytes(),object_pairs_hook=_unique_keys,parse_constant=_reject_constant)
    if (contract['contract_id'] != CONTRACT_ID or type(contract['schema_version']) is not int
            or contract['schema_version'] != 3
            or contract['authority'] != {'real_metadata_execution_enabled': False,
                'real_metadata_query_budget': 0, 'prior_grants_renewed': False,
                'audio_features_scores_or_training_access': False}
            or type(contract['authority']['real_metadata_query_budget']) is not int
            or contract['source_relative_path_basis'] != 'producer_raw_root_relative'
            or contract['mapped_relative_path_field'] != 'repository_relative_path'
            or contract['original_relative_path_preserved'] is not True
            or contract['source_configs'] != [MANIFEST_CONFIG, AUDIT_CONFIG]):
        raise ValueError('Machine-path source contract or pending scope differs')
    if set(contract['frozen_source_sha256']) != FROZEN_SOURCES:
        raise ValueError('Machine-path frozen source inventory differs')
    source = {}
    for relative, pin in contract['frozen_source_sha256'].items():
        if relative not in FROZEN_SOURCES:
            raise ValueError('Machine-path contract cannot introduce data or runtime reads')
        path = root / relative
        if path.is_symlink() or path.resolve() != path:
            raise ValueError('Machine-path source evidence is redirected')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError('Machine-path source pin differs')
        source[relative] = raw
    if set(source) != set(contract['frozen_source_sha256']) or not {MANIFEST_CONFIG, AUDIT_CONFIG} <= source.keys():
        raise ValueError('Machine-path origin configuration binding is incomplete')
    manifest, audit = (tomllib.loads(source[path].decode()) for path in (MANIFEST_CONFIG, AUDIT_CONFIG))
    closure = json.loads(source['docs/audits/b5_input_admission_v2_2026_11_25/closure.json'])
    if closure['execution_closed_in_both_source_copies'] is not True or closure['remaining_batch_attempts'] != 0:
        raise ValueError('Prior metadata allowance must remain closed')
    if (manifest['source']['raw_root_path'] != audit['source']['raw_root_path']
            or manifest['source']['raw_root_path'] != contract['raw_root_relative_path']):
        raise ValueError('Producer and audit raw-root declarations differ')
    binding = MachinePathBinding(manifest['source']['raw_root_path'], manifest['dataset']['machine_type'],
        manifest['manifest_id'], contract['frozen_source_sha256'][MANIFEST_CONFIG],
        contract['frozen_source_sha256'][AUDIT_CONFIG])
    validate_machine_path_binding(binding)
    return binding


def _finish_v3(raw, expected, provenance_ref, records, summary, extra, binding):
    projection = _finish(raw, expected, provenance_ref, PACKAGE_KIND, records, summary,
        {**extra, 'contract_id': CONTRACT_ID, 'machine_path_binding': asdict(binding),
         'source_relative_path_basis': 'producer_raw_root_relative',
         'repository_relative_path_basis': 'bound_raw_root_plus_exact_source_relative_path'})
    package = json.loads(projection.package_bytes)
    package['schema_version'] = 3
    package_bytes = _canonical(package).encode()
    receipt = json.loads(projection.receipt_json)
    receipt.update(schema_version=3, contract_id=CONTRACT_ID,
                   package_sha256=hashlib.sha256(package_bytes).hexdigest(),
                   package_byte_count=len(package_bytes))
    return MatchedReferenceInputProjection(package_bytes, _canonical(receipt))


@sanitize_rejections
def project_machine_inputs(raw_split_csv: bytes, *, expected_canonical_sha256: str,
                           provenance_ref: str, machine_paths: MachinePathBinding) -> MatchedReferenceInputProjection:
    """Project only train normals, calibration normals and source selection.

    Protected/other rows are checked only for CSV shape and routing role. No
    identities, labels, paths, summaries or counts from those rows are exported.
    Isolation against the discarded protected identities remains unverified.
    """
    validate_machine_path_binding(machine_paths)
    records = []
    identities, hashes, paths = set(), set(), set()
    group_roles: dict[tuple[str, str], str] = {}
    role_index = SPLIT_COLUMNS.index("split_role")
    for values, _ in _csv(raw_split_csv, expected_canonical_sha256, provenance_ref,
                          SPLIT_COLUMNS, MAX_MACHINE_INPUT_BYTES):
        role = values[role_index]
        if role not in REQUIRED_ROLES:
            raise InputAdmissionRejected(DiagnosticCode.ROUTING_INVALID) from None
        if role not in MACHINE_ROLES:
            continue
        row = dict(zip(SPLIT_COLUMNS, values))
        condition = row["condition_label"]
        if condition not in {"normal", "anomaly"}:
            raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
        if role == "threshold_calibration_source" and condition == "anomaly":
            continue
        partition, task, access = (("train", "train", "fit") if role == "model_train_source_normal"
                                   else ("source_test", "test", "calibration" if role == "threshold_calibration_source" else "development"))
        if (row["domain"] != "source" or row["section"] not in {"00", "01", "02"}
                or row["provided_partition"] != partition or row["task_role"] != task
                or row["access_class"] != access or (role == "model_train_source_normal" and condition != "normal")):
            raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
        if not _opaque(row["file_id"]):
            raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
        if role == "model_train_source_normal" and row["exact_duplicate_group_id"] != "none":
            raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
        digest = _hash(row["file_sha256"], "parent byte SHA-256")
        path = repository_relative_machine_path(row["relative_path"], machine_paths, partition)
        if row["file_id"] in identities or digest in hashes or path.casefold() in paths:
            raise InputAdmissionRejected(DiagnosticCode.IDENTITY_CONFLICT) from None
        identities.add(row["file_id"])
        hashes.add(digest)
        paths.add(path.casefold())
        for field in ("parent_recording_lineage", "exact_duplicate_group_id"):
            group = row[field]
            if group and not _opaque(group):
                raise InputAdmissionRejected(DiagnosticCode.SEMANTICS_INVALID) from None
            if group.lower() not in _UNKNOWN:
                key = (field, group)
                if key in group_roles and group_roles[key] != role:
                    raise InputAdmissionRejected(DiagnosticCode.IDENTITY_CONFLICT) from None
                group_roles[key] = role
        records.append({**{field: row[field] for field in _MACHINE_FIELDS},
                        "repository_relative_path": path})
    counts = Counter((row["split_role"], row["section"], row["condition_label"]) for row in records)
    required = {(role, section, condition) for role in MACHINE_ROLES for section in ("00", "01", "02")
                for condition in (("normal", "anomaly") if role == "model_selection_source" else ("normal",))}
    if not required <= set(counts):
        raise InputAdmissionRejected(DiagnosticCode.MISSING_REQUIRED_CELL) from None
    summary = {"projected_parent_count": len(records),
               "projected_role_counts": dict(sorted(Counter(row["split_role"] for row in records).items())),
               "protected_rows_values_or_counts_forwarded": False,
               "cross_protected_identity_isolation_verified": False,
               "sample_bounds_verified": False, "physical_relationship_completeness_verified": False}
    extra = {"eligible_roles": list(MACHINE_ROLES), "protected_role_routing_only": True,
             "sample_metadata_present_in_source": False, "sample_bounds_verified": False,
             "training_duplicate_group_declarations_require_none": True,
             "cross_protected_identity_isolation_verified": False}
    return _finish_v3(raw_split_csv, expected_canonical_sha256, provenance_ref,
                      records, summary, extra, machine_paths)

@sanitize_rejections
def validate_machine_noise_byte_isolation(machine_projection, noise_projection):
    if type(machine_projection) is not MatchedReferenceInputProjection or type(noise_projection) is not MatchedReferenceInputProjection:
        raise InputAdmissionRejected(DiagnosticCode.BUFFER_INVALID) from None
    machine, noise = json.loads(machine_projection.package_bytes), json.loads(noise_projection.package_bytes)
    if (machine.get('schema_version') != 3 or machine.get('contract_id') != CONTRACT_ID
            or machine.get('package_kind') != PACKAGE_KIND
            or noise.get('package_kind') != 'matched_reference_noise_input_declarations'):
        raise InputAdmissionRejected(DiagnosticCode.SCHEMA_MISMATCH) from None
    if {_hash(row['file_sha256']) for row in machine['records']} & {_hash(row['observed_file_sha256']) for row in noise['records']}:
        raise InputAdmissionRejected(DiagnosticCode.CROSS_DATASET_CONFLICT) from None
