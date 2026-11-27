"""Validate supplied B5 package buffers against the closed admission record."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib

from argus.data.leakage import RecordingIdentity, validate_development_identity
from argus.governance.b5_input_admission import (
    ARCHIVE_ROLE_CONFIG, ARCHIVE_ROLE_CONFIG_SHA256, NOISE_CANONICAL_SHA256,
    SPLIT_CANONICAL_SHA256, _canonical, _reject_constant, _unique_keys,
)
from argus.governance.b5_input_admission_v3_request import APPROVAL_PATH, REQUEST_ID
from argus.governance.matched_reference_input_projection import (
    ArchiveRoleBinding, EVAL_NOISE_ROLE, MACHINE_ROLES, TRAIN_NOISE_ROLE, _hash,
    _MACHINE_FIELDS, _opaque, _positive, _relative,
)
from argus.governance.matched_reference_input_projection_v2 import validate_archive_role_binding
from argus.governance.matched_reference_input_read_v3 import CONTRACT_ID as READER_CONTRACT
from argus.governance.matched_reference_machine_paths_v3 import (
    CONTRACT_ID as PATH_CONTRACT, MachinePathBinding, PACKAGE_KIND,
    inspect_machine_path_binding, repository_relative_machine_path,
)


CLOSURE_PATH = Path(APPROVAL_PATH).with_name("closure.json")
CLOSURE_SHA256 = "a2ef848bd3b37b65b42abaf4909cc55dffb9a2b16139b5b8f44c2465aea93106"
NOISE_PACKAGE_KIND = "matched_reference_noise_input_declarations"
MACHINE_ROUTING = {
    "model_train_source_normal": ("train", "train", "fit"),
    "threshold_calibration_source": ("source_test", "test", "calibration"),
    "model_selection_source": ("source_test", "test", "development"),
}


@dataclass(frozen=True)
class ClosedAdmission:
    grant_id: str
    outcome_sha256: str
    provenance_ref: str
    split_sha256: str
    noise_source_sha256: str
    machine_paths: MachinePathBinding
    archive_roles: ArchiveRoleBinding


@dataclass(frozen=True)
class MachineParent:
    identity: RecordingIdentity
    repository_relative_path: str


@dataclass(frozen=True)
class NoiseParent:
    file_id: str
    repository_relative_path: str
    file_sha256: str
    archive_sha256: str
    pool_role: str
    eligible: bool
    sample_count: int
    byte_count: int


@dataclass(frozen=True)
class AdmittedPackages:
    grant_id: str
    machine_parents: tuple[MachineParent, ...]
    noise_parents: tuple[NoiseParent, ...]

    def machine_for(self, file_id: str, *, operation: str) -> MachineParent:
        """Resolve a parent and apply the existing development role guard."""
        for parent in self.machine_parents:
            if parent.identity.file_id == file_id:
                validate_development_identity(parent.identity, operation=operation)
                return parent
        raise ValueError("Machine parent is absent from the admitted package")


def _object(raw: bytes) -> dict:
    try:
        parsed = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError("Invalid admitted metadata JSON") from None
    if type(parsed) is not dict:
        raise ValueError("Admitted metadata must be a JSON object")
    return parsed


def _pinned_object(raw: bytes, digest: str, name: str) -> dict:
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != _hash(digest):
        raise ValueError(f"{name} SHA-256 differs from the admitted digest")
    return _object(raw)


def _completed(outcome: dict, grant_id: str) -> bool:
    return (
        type(outcome.get("schema_version")) is int and outcome["schema_version"] == 3
        and outcome.get("contract_id") == READER_CONTRACT
        and outcome.get("record_kind") == "matched_reference_metadata_batch_outcome"
        and outcome.get("grant_id") == grant_id and outcome.get("status") == "COMPLETED"
        and outcome.get("packages_admitted") is True and outcome.get("retry_permitted") is False
        and type(outcome.get("batch_attempts_spent")) is int and outcome["batch_attempts_spent"] == 1
        and type(outcome.get("input_content_open_attempts")) is int
        and outcome["input_content_open_attempts"] == 2
        and _canonical(outcome.get("input_indices_projected")) == "[1,2]"
    )


def inspect_closed_admission(root: Path) -> ClosedAdmission:
    """Bind the completed v3 grant using tracked source evidence only."""
    root = root.resolve()
    closure_path = root / CLOSURE_PATH
    archive_path = root / ARCHIVE_ROLE_CONFIG
    if any(path.resolve() != path or path.is_symlink() for path in (closure_path, archive_path)):
        raise ValueError("Admission source evidence is redirected")
    closure = _pinned_object(closure_path.read_bytes(), CLOSURE_SHA256, "Closure")
    outcome = closure["initial_outcome"]
    if (closure.get("grant_id") != REQUEST_ID or closure.get("source_execution_closed") is not True
            or closure.get("remaining_batch_attempts") != 0 or not _completed(outcome, REQUEST_ID)):
        raise ValueError("The recorded admission is incomplete")
    roles_raw = archive_path.read_bytes()
    if hashlib.sha256(roles_raw).hexdigest() != ARCHIVE_ROLE_CONFIG_SHA256:
        raise ValueError("Archive-role source SHA-256 differs")
    roles = tomllib.loads(roles_raw.decode())["archive_groups"]
    archive_roles = ArchiveRoleBinding(
        tuple(roles["training"]), tuple(roles["evaluation"]), ARCHIVE_ROLE_CONFIG_SHA256,
    )
    return ClosedAdmission(
        REQUEST_ID, hashlib.sha256(_canonical(outcome).encode()).hexdigest(),
        f"{REQUEST_ID}:approval-sha256:{_hash(closure['approval_sha256'])}",
        SPLIT_CANONICAL_SHA256, NOISE_CANONICAL_SHA256,
        inspect_machine_path_binding(root), archive_roles,
    )


def _read_package(raw, outcome, audit, prefix, kind, version, source_digest, provenance):
    digest = outcome.get(f"{prefix}_package_sha256")
    package = _pinned_object(raw, digest, f"{prefix.title()} package")
    receipt = audit.get(f"{prefix}_projection")
    if (
        type(receipt) is not dict or audit.get(f"{prefix}_package_sha256") != digest
        or receipt.get("package_sha256") != digest or receipt.get("package_byte_count") != len(raw)
        or receipt.get("package_kind") != kind or receipt.get("producer_provenance_ref") != provenance
        or receipt.get("source_canonical_lf_sha256") != source_digest
        or package.get("package_kind") != kind or type(package.get("schema_version")) is not int
        or package["schema_version"] != version or package.get("declarations_only") is not True
        or package.get("source_canonical_lf_sha256") != source_digest
        or package.get("provenance_ref") != provenance or type(package.get("records")) is not list
        or not package["records"]
    ):
        raise ValueError(f"{prefix.title()} package metadata differs from its admission receipt")
    return package


def _machine_parents(package, paths) -> tuple[MachineParent, ...]:
    if package.get("contract_id") != PATH_CONTRACT or package.get("machine_path_binding") != asdict(paths):
        raise ValueError("Machine package path binding differs")
    parents = []
    for row in package["records"]:
        if type(row) is not dict or set(row) != set(_MACHINE_FIELDS) | {"repository_relative_path"}:
            raise ValueError("Invalid machine declaration fields")
        identity = RecordingIdentity(**{key: row[key] for key in _MACHINE_FIELDS})
        if (not all(type(row[key]) is str for key in _MACHINE_FIELDS)
                or identity.split_role not in MACHINE_ROLES or identity.section not in {"00", "01", "02"}
                or not _opaque(identity.file_id)
                or (identity.split_role != "model_selection_source" and identity.condition_label != "normal")):
            raise ValueError("Machine declaration falls outside the admitted source roles")
        validate_development_identity(identity, operation="development_cache_write")
        _hash(identity.file_sha256)
        partition, task, access = MACHINE_ROUTING[identity.split_role]
        if (identity.provided_partition, identity.task_role, identity.access_class) != (partition, task, access):
            raise ValueError("Machine declaration routing differs from its role")
        if partition == "train" and identity.exact_duplicate_group_id != "none":
            raise ValueError("Training declaration has a duplicate group")
        mapped = repository_relative_machine_path(identity.relative_path, paths, partition)
        if mapped != row["repository_relative_path"]:
            raise ValueError("Machine declaration path mapping differs")
        parents.append(MachineParent(identity, mapped))
    if any(len(set(values)) != len(parents) for values in (
        (parent.identity.file_id for parent in parents),
        (parent.identity.file_sha256 for parent in parents),
        (parent.repository_relative_path.casefold() for parent in parents),
    )):
        raise ValueError("Machine declarations contain duplicate identities, paths or bytes")
    return tuple(parents)


def _noise_parents(package, roles) -> tuple[NoiseParent, ...]:
    validate_archive_role_binding(roles)
    if (package.get("archive_role_config_id") != roles.role_config_id
            or package.get("archive_role_config_sha256") != roles.role_config_sha256
            or package.get("training_archive_sha256s") != list(roles.training_archive_sha256s)
            or package.get("evaluation_archive_sha256s") != list(roles.evaluation_archive_sha256s)):
        raise ValueError("Noise package archive assignment differs")
    assignment = dict.fromkeys(roles.training_archive_sha256s, TRAIN_NOISE_ROLE)
    assignment.update(dict.fromkeys(roles.evaluation_archive_sha256s, EVAL_NOISE_ROLE))
    parents = []
    for row in package["records"]:
        if type(row) is not dict or not _opaque(row.get("file_id")):
            raise ValueError("Invalid noise declaration fields")
        archive = _hash(row.get("archive_sha256"))
        role = assignment.get(archive)
        eligible = row.get("eligible_under_carried_forward_rule")
        if (role is None or role != row.get("pool_role") or type(eligible) is not bool
                or (role == TRAIN_NOISE_ROLE and not eligible)):
            raise ValueError("Noise declaration falls outside its assigned pool")
        parents.append(NoiseParent(
            row["file_id"], _relative(row.get("relative_path"), raw_audio=True),
            _hash(row.get("observed_file_sha256")), archive, role, eligible,
            _positive(row.get("sample_count"), "noise sample count"),
            _positive(row.get("observed_size_bytes"), "noise byte count"),
        ))
    training = {parent.file_sha256 for parent in parents if parent.pool_role == TRAIN_NOISE_ROLE}
    evaluation = {parent.file_sha256 for parent in parents if parent.pool_role == EVAL_NOISE_ROLE}
    if (training & evaluation or len({parent.file_id for parent in parents}) != len(parents)
            or len({parent.repository_relative_path.casefold() for parent in parents}) != len(parents)):
        raise ValueError("Noise declarations overlap across identities, paths or pools")
    return tuple(parents)


def load_admitted_packages(
    binding: ClosedAdmission, *, outcome_bytes: bytes, audit_bytes: bytes,
    machine_bytes: bytes, noise_bytes: bytes,
) -> AdmittedPackages:
    """Check a complete batch and all hashes before exposing immutable declarations."""
    outcome = _pinned_object(outcome_bytes, binding.outcome_sha256, "Outcome")
    if not _completed(outcome, binding.grant_id):
        raise ValueError("B5 input outcome is not a completed admission")
    audit = _pinned_object(audit_bytes, outcome.get("audit_sha256"), "Audit")
    if (audit.get("grant_id") != binding.grant_id or audit.get("status") != "PROJECTED_PACKAGES_WRITTEN"
            or audit.get("record_kind") != "matched_reference_input_admission_audit"):
        raise ValueError("Audit identity differs from the completed outcome")
    machine = _read_package(machine_bytes, outcome, audit, "machine", PACKAGE_KIND, 3,
                            binding.split_sha256, binding.provenance_ref)
    noise = _read_package(noise_bytes, outcome, audit, "noise", NOISE_PACKAGE_KIND, 1,
                          binding.noise_source_sha256, binding.provenance_ref)
    machine_parents = _machine_parents(machine, binding.machine_paths)
    noise_parents = _noise_parents(noise, binding.archive_roles)
    if ({parent.identity.file_sha256 for parent in machine_parents}
            & {parent.file_sha256 for parent in noise_parents}):
        raise ValueError("Machine and noise declarations share parent bytes")
    return AdmittedPackages(binding.grant_id, machine_parents, noise_parents)
