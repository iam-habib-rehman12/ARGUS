"""Prepare and verify the train-only DEMAND inputs for the paired B5 comparison."""

from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import tomllib
import wave

from argus.audio.due_demand_augmentation import _keyed_rng
from argus.audio.matched_reference_waveform_buffers import RECORDING_SAMPLES, SAMPLE_RATE_HZ
from argus.audio.noise_lineage import ParentNoiseRecording
from argus.governance import b5_training_noise_seal as seal
from argus.governance.b5_input_admission import ARCHIVE_ROLE_CONFIG, PROJECT_ROOT, _canonical
from argus.governance.b5_waveform_verification import Artifact, _artifacts, _read_once, _source_bytes
from argus.governance.matched_reference_admitted_packages import (
    CLOSURE_PATH, CLOSURE_SHA256, ClosedAdmission, NoiseParent, _object, _pinned_object,
    inspect_closed_admission, load_admitted_packages,
)
from argus.governance.matched_reference_input_projection import (
    ArchiveRoleBinding, EVAL_NOISE_ROLE, TRAIN_NOISE_ROLE, _relative,
)
from argus.governance.matched_reference_input_read import _unredirected
from argus.governance.selection_metadata_read import _write_exclusive
from argus.models.matched_reference_preflight import inspect_b5_software_preflight


SCOPE_ID = "b5-training-noise-verification-v1"
SCOPE_PATH = "configs/evaluation/b5_training_noise_verification_v1.json"
APPROVAL_PATH = "docs/audits/b5_training_noise_verification_v1/approval.json"
DESTINATION = "outputs/b5_training_noise_verification_v1"
MACHINE_CLOSURE = "docs/audits/b5_machine_waveform_verification_v1/closure.json"
MACHINE_CLOSURE_SHA256 = "0ac641fef1b16b0b1e85585320b0d7e9c09c12578ab5ccdde9bb227df07b3f0b"
NOISE_AUDIT_CONFIG = "configs/data/demand_noise_audio_audit_v1.toml"
NOISE_ROOT = "data/raw/noise/demand/extracted"
RECIPE_DECISION = "docs/audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json"
DESCRIPTIVE_DECISION = (
    "docs/audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.json"
)
DESCRIPTIVE_SHA256 = "8f6421133365ed6632d158f090c60b947d25844fb35ee432da58deb012246141"
RECIPE_DECISION_SHA256 = "e25a52392df0cad6fd4fd684c98979de8a2cbfbe47ad570909b8cddff526759b"
MAX_WAV_BYTES = 16 * 1024 * 1024
TRAINING_SNRS = (-6.0, 0.0, 6.0, 12.0)
SOURCES = (
    "docs/b5_training_noise_and_paired_comparison.md",
    "docs/noise_source_registry.md",
    ARCHIVE_ROLE_CONFIG, NOISE_AUDIT_CONFIG, DESCRIPTIVE_DECISION, RECIPE_DECISION,
    "configs/models/compact_cnn_v1.toml",
    "configs/preprocessing/mimii_due_pump_features_v1.toml",
    "scripts/review_b5_training_noise_verification.py",
    "src/argus/audio/due_demand_augmentation.py",
    "src/argus/audio/noise_augmentation.py",
    "src/argus/audio/noise_lineage.py",
    "src/argus/data/demand_noise_audio_audit.py",
    "src/argus/governance/b5_training_noise_verification.py",
    "src/argus/governance/b5_waveform_verification.py",
    "src/argus/governance/matched_reference_admitted_packages.py",
    "tests/governance/test_b5_training_noise_verification.py",
)


@dataclass(frozen=True)
class NoiseCrop:
    parent_file_id: str
    parent_file_sha256: str
    archive_sha256: str
    inherited_role: str
    start_sample: int
    end_sample: int


def _ordered_pool(pool: tuple[NoiseParent, ...], role: str) -> list[NoiseParent]:
    if not pool or any(
        parent.pool_role != role or not parent.eligible or parent.sample_count < RECORDING_SAMPLES
        for parent in pool
    ):
        raise ValueError("Crop requires eligible parents from exactly one assigned pool")
    return sorted(pool, key=lambda parent: parent.repository_relative_path)


def _draw_crop(ordered: list[NoiseParent], rng, role: str) -> NoiseCrop:
    parent = ordered[int(rng.integers(len(ordered)))]
    max_start = parent.sample_count - RECORDING_SAMPLES
    start = int(rng.integers(max_start + 1)) if max_start else 0
    return NoiseCrop(parent.file_id, parent.file_sha256, parent.archive_sha256, role,
                     start, start + RECORDING_SAMPLES)


def plan_training_mix(pool: tuple[NoiseParent, ...], *, seed: int, epoch: int,
                      machine_file_id: str) -> tuple[NoiseCrop, float] | None:
    """Carry forward the keyed probability, parent, crop and SNR draw order."""
    ordered = _ordered_pool(pool, TRAIN_NOISE_ROLE)
    rng = _keyed_rng(seed, epoch, machine_file_id, 0)
    if float(rng.random()) >= 0.5:
        return None
    crop = _draw_crop(ordered, rng, TRAIN_NOISE_ROLE)
    return crop, TRAINING_SNRS[int(rng.integers(len(TRAINING_SNRS)))]


def plan_evaluation_crop(pool: tuple[NoiseParent, ...], *, seed: int, condition_index: int,
                         machine_file_id: str) -> NoiseCrop:
    """Plan the one within-seed crop that both arms will receive."""
    if type(condition_index) is not int or not 0 <= condition_index < 4:
        raise ValueError("Evaluation crop requires a noisy-condition index from 0 through 3")
    ordered = _ordered_pool(pool, EVAL_NOISE_ROLE)
    return _draw_crop(ordered, _keyed_rng(seed, condition_index + 100, machine_file_id, 0),
                      EVAL_NOISE_ROLE)


def _training_parents(parents: tuple[NoiseParent, ...], roles: ArchiveRoleBinding) -> tuple[NoiseParent, ...]:
    groups = {TRAIN_NOISE_ROLE: [], EVAL_NOISE_ROLE: []}
    for parent in parents:
        if parent.pool_role not in groups:
            raise ValueError("Noise parent has an unexpected archive role")
        groups[parent.pool_role].append(parent)
    train, reserved = groups[TRAIN_NOISE_ROLE], groups[EVAL_NOISE_ROLE]
    if ({row.archive_sha256 for row in train} != set(roles.training_archive_sha256s)
            or {row.archive_sha256 for row in reserved} != set(roles.evaluation_archive_sha256s)
            or not any(row.eligible for row in reserved)):
        raise ValueError("Noise archive assignments differ from the admitted pools")
    for key in ("file_id", "file_sha256", "archive_sha256"):
        if {getattr(row, key) for row in train} & {getattr(row, key) for row in reserved}:
            raise ValueError("Training and reserved noise declarations overlap")
    for parent in train:
        relative = _relative(parent.repository_relative_path, raw_audio=True)
        if (not parent.eligible or parent.sample_count < RECORDING_SAMPLES
                or parent.byte_count > MAX_WAV_BYTES or not relative.startswith(NOISE_ROOT + "/")):
            raise ValueError("Training noise declaration is outside the verified input scope")
    return tuple(sorted(train, key=lambda parent: parent.repository_relative_path))


def verify_training_noise_buffer(parent: NoiseParent, payload: bytes) -> ParentNoiseRecording:
    if parent.pool_role != TRAIN_NOISE_ROLE or not parent.eligible:
        raise ValueError("This verifier accepts eligible training noise only")
    if (type(payload) is not bytes or len(payload) != parent.byte_count or len(payload) > MAX_WAV_BYTES
            or hashlib.sha256(payload).hexdigest() != parent.file_sha256):
        raise ValueError("Training noise byte count or SHA-256 differs")
    if parent.sample_count < RECORDING_SAMPLES:
        raise ValueError("Noise parent cannot supply one complete machine-length crop")
    try:
        with wave.open(BytesIO(payload), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
                    stream.getnframes(), stream.getcomptype()) != (
                    1, 2, SAMPLE_RATE_HZ, parent.sample_count, "NONE"):
                raise ValueError("Noise PCM format or frame count differs from the admitted declaration")
            if len(stream.readframes(parent.sample_count)) != parent.sample_count * 2 or stream.readframes(1):
                raise ValueError("Noise PCM bytes do not match the declared complete frames")
    except (wave.Error, EOFError):
        raise ValueError("Training noise is not readable PCM WAV") from None
    return ParentNoiseRecording(parent.file_id, parent.file_sha256, parent.archive_sha256,
                                SAMPLE_RATE_HZ, parent.sample_count, TRAIN_NOISE_ROLE)


def expected_scope(root: Path, binding: ClosedAdmission) -> dict:
    closed = _pinned_object(_source_bytes(root, CLOSURE_PATH), CLOSURE_SHA256, "Admission closure")
    machine = _pinned_object(_source_bytes(root, MACHINE_CLOSURE), MACHINE_CLOSURE_SHA256, "Machine closure")
    decision = _pinned_object(_source_bytes(root, RECIPE_DECISION), RECIPE_DECISION_SHA256, "Recipe decision")
    descriptive = _pinned_object(_source_bytes(root, DESCRIPTIVE_DECISION), DESCRIPTIVE_SHA256, "Descriptive decision")
    sources = {path: _source_bytes(root, path) for path in SOURCES}
    raw_root = tomllib.loads(sources[NOISE_AUDIT_CONFIG].decode())["source"]["raw_root_path"]
    archive_assignment = tomllib.loads(sources[ARCHIVE_ROLE_CONFIG].decode())["assignment"]
    recipe = decision["adopted"]["recipe"]
    if (raw_root != NOISE_ROOT or archive_assignment["evaluation_access"]
            != "final_noise_evaluation_only_after_frozen_batch"
            or machine["initial_outcome"]["status"] != "COMPLETED"
            or descriptive["adopted"] is not True or tuple(recipe["training_snr_db"]) != TRAINING_SNRS
            or recipe["augmentation_probability"] != 0.5):
        raise ValueError("B5 machine evidence, archive roles or descriptive scope differs")
    return {
        "schema_version": 1, "scope_id": SCOPE_ID, "destination": DESTINATION,
        "maximum_attempts": 1, "maximum_opens_per_artifact_or_parent": 1,
        "artifact_read_order": [asdict(item) for item in _artifacts(binding, closed["initial_outcome"])],
        "source_machine_verification": {
            "closure": MACHINE_CLOSURE, "sha256": MACHINE_CLOSURE_SHA256,
            "verified_lineage_sha256": machine["initial_outcome"]["result_sha256"],
        },
        "training_audio": {"role": TRAIN_NOISE_ROLE, "root": NOISE_ROOT,
                           "maximum_bytes_per_parent": MAX_WAV_BYTES,
                           "minimum_parent_frames": RECORDING_SAMPLES,
                           "eligibility": "all_pinned_training_archive_members_eligible_under_carried_forward_rule"},
        "noise_audio_open_budgets": {"training": "one_per_admitted_eligible_training_parent", "reserved": 0},
        "machine_audio_open_budget": 0, "experiment_query_budget": 0,
        "paired_comparison_plan": {
            "recipe": recipe,
            "co_primary_metrics": decision["adopted"]["co_primary_metrics"]["metrics"],
            "sections": ["00", "01", "02"], "arms": ["clean", "noise_augmented"],
            "calibration": "own_threshold_clean_source_normals_max_empirical_fpr_0.1",
            "scope": "fixed_source_development_panel_descriptive",
            "report": ["complete_arm_seed_condition_section_grid", "equal_weight_paired_deltas",
                       "clean_section_deltas", "observed_false_positive_rate"],
            "noise_order": "ascending_repository_relative_path_matching_audit_serializer",
            "train_draw_order": "legacy_seed_epoch_machine_id_view_0_probability_parent_crop_snr",
            "evaluation_crop_key": "legacy_seed_noise_condition_index_plus_100_machine_id_view_0",
            "evaluation_pairing": "one_crop_per_seed_condition_machine_parent_reused_by_both_arms",
            "mix": {"full_parent_before_windowing": True, "remove_noise_mean": True, "peak_limit": 0.99,
                    "training_maximum_snr_error_db": 1e-4},
            "reserved_audio_precondition": "all_six_encoder_reference_threshold_states_and_exact_runner_frozen",
            "trained_batch_frozen": False,
        },
        "source_sha256": {path: hashlib.sha256(raw).hexdigest() for path, raw in sources.items()},
    }


def inspect_scope(root: Path, *, require_committed: bool = False) -> dict:
    root = root.resolve()
    raw = _source_bytes(root, SCOPE_PATH)
    scope = _object(raw)
    if _canonical(scope) != _canonical(expected_scope(root, inspect_closed_admission(root))):
        raise ValueError("Training-noise request differs from the fixed scope")
    source = inspect_b5_software_preflight(root, require_committed=require_committed)
    return {"scope": scope, "scope_sha256": hashlib.sha256(raw).hexdigest(),
            "producing_commit": source["producing_commit"], "working_tree_clean": source["working_tree_clean"],
            "approval_seal_installed": seal.APPROVAL_SHA256 is not None}


class TrainingNoiseVerificationFailed(ValueError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__("B5 training-noise verification stopped")


def _verify_batch(root: Path, binding: ClosedAdmission, artifacts: tuple[Artifact, ...],
                  destination: Path, scope_sha256: str, producing_commit: str) -> dict:
    _unredirected(destination)
    destination.mkdir(exist_ok=False)
    initial = {"scope_id": SCOPE_ID, "scope_sha256": scope_sha256,
               "producing_commit": producing_commit, "attempts_spent": 1}
    opened = {"artifacts": 0, "training_noise": 0, "reserved_noise": 0, "machine_audio": 0}
    stage = "debit"
    parents = []

    def artifact_open():
        opened["artifacts"] += 1

    def noise_open():
        opened["training_noise"] += 1

    try:
        _write_exclusive(destination / "debit.json", _canonical(initial).encode())
        stage = "admitted_artifacts"
        buffers = {}
        for artifact in artifacts:
            payload = _read_once(root / artifact.relative_path, artifact.maximum_bytes, artifact_open)
            if hashlib.sha256(payload).hexdigest() != artifact.sha256:
                raise ValueError("Admitted artifact digest differs")
            buffers[artifact.buffer_key] = payload
        stage = "parent_archive_and_byte_isolation"
        packages = load_admitted_packages(binding, **buffers)
        selected = _training_parents(packages.noise_parents, binding.archive_roles)
        stage = "training_noise_waveforms"
        for parent in selected:
            payload = _read_once(root / parent.repository_relative_path, parent.byte_count, noise_open)
            verified = verify_training_noise_buffer(parent, payload)
            parents.append({**asdict(verified), "start_sample": 0, "end_sample": verified.total_samples})
        stage = "publish_result"
        report = {**initial, "status": "COMPLETED", "opened": opened,
                  "verified_training_noise_parents": len(parents),
                  "verified_training_archives": len({parent["archive_group_id"] for parent in parents}),
                  "reserved_pool_check": "declared_ids_archives_and_byte_hashes_only"}
        raw = _canonical({**report, "parent_lineage": parents}).encode()
        prepared = destination / "result.prepared.json"
        _write_exclusive(prepared, raw)
        os.link(prepared, destination / "result.json")
        return {**report, "result_sha256": hashlib.sha256(raw).hexdigest()}
    except Exception:
        report = {**initial, "status": "FAILED_ATTEMPT_SPENT", "failure_stage": stage,
                  "opened": opened, "verified_training_noise_parents": len(parents)}
        try:
            _write_exclusive(destination / "failure.json", _canonical(report).encode())
        except OSError:
            pass
    raise TrainingNoiseVerificationFailed(report) from None


def execute_approved(root: Path) -> dict:
    pin = seal.APPROVAL_SHA256
    if type(pin) is not str or not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise PermissionError("The exact training-noise verification scope requires approval")
    if root != PROJECT_ROOT:
        raise ValueError("Training-noise verification requires the original project root")
    _unredirected(root)
    review = inspect_scope(root, require_committed=True)
    approval = _pinned_object(_source_bytes(root, APPROVAL_PATH), pin, "Approval")
    if (set(approval) != {"scope_id", "scope_sha256", "reviewed_commit", "approved_by",
                          "decision_date", "exact_decision"}
            or approval["scope_id"] != SCOPE_ID or approval["scope_sha256"] != review["scope_sha256"]
            or not all(type(approval[key]) is str and approval[key].strip()
                       for key in ("approved_by", "decision_date", "exact_decision", "reviewed_commit"))
            or not re.fullmatch(r"[0-9a-f]{40}", approval["reviewed_commit"])):
        raise ValueError("Approval must bind the exact training-noise scope")
    reviewed = subprocess.check_output(
        ["git", "show", f"{approval['reviewed_commit']}:{SCOPE_PATH}"], cwd=root,
    )
    if hashlib.sha256(reviewed).hexdigest() != review["scope_sha256"]:
        raise ValueError("Approval does not match the committed scope")
    artifacts = tuple(Artifact(**item) for item in review["scope"]["artifact_read_order"])
    return _verify_batch(root, inspect_closed_admission(root), artifacts, root / DESTINATION,
                         review["scope_sha256"], review["producing_commit"])
