"""Configuration-driven reproducibility checks for the Day 14 checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from importlib import metadata as importlib_metadata
from io import StringIO
import json
from pathlib import Path
import platform
import subprocess
import sys
import tomllib
from typing import Mapping, Sequence


FALSE_SCOPE = {
    "download_data": False,
    "modify_dataset_roles": False,
    "train_new_model": False,
    "select_hyperparameters": False,
    "fit_new_threshold": False,
    "access_target_adaptation": False,
    "access_final_source_test": False,
    "access_final_target_test": False,
}
DIRECT_RUNTIME_PACKAGES = {"numpy", "pillow", "scikit-learn"}


@dataclass(frozen=True)
class ArtifactExpectation:
    """One immutable tracked or required-local checkpoint input."""

    artifact_id: str
    path: Path
    sha256: str
    day: int | None
    tracked: bool
    size_bytes: int | None = None
    required_for_full_checkpoint: bool = True


@dataclass(frozen=True)
class ReproducibilitySpec:
    """Strict Day 14 reproducibility contract."""

    repository_root: Path
    config_path: Path
    checkpoint_id: str
    baseline_commit: str
    protocol_family: str
    replay_receipt_path: Path
    replay_receipt_sha256: str
    minimum_test_count: int
    minimum_repository_candidate_paths: int
    python_major_minor: str
    python_constraint: str
    expected_packages: Mapping[str, str]
    pyproject_path: Path
    runtime_requirements_path: Path
    lock_path: Path
    report_path: Path
    artifact_inventory_path: Path
    environment_path: Path
    tracked_artifacts: tuple[ArtifactExpectation, ...]
    local_artifacts: tuple[ArtifactExpectation, ...]


@dataclass(frozen=True)
class CommandSummary:
    """Machine-readable result of one acceptance command."""

    command: str
    status: str
    observed_count: int


@dataclass(frozen=True)
class CheckpointArtifacts:
    """Deterministic checkpoint files ready for publication."""

    report: Mapping[str, object]
    inventory_csv: str
    environment_json: str


def _require_keys(mapping: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = expected - set(mapping)
    extra = set(mapping) - expected
    if missing or extra:
        raise ValueError(
            f"{name} keys differ from schema; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )


def _repository_path(root: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{name} must be a repository-relative path")
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} escapes the repository") from error
    return path


def _validate_hash(value: object, name: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return text


def sha256_file(path: Path) -> str:
    """Hash a file without loading large local artifacts into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_from_payload(
    payload: Mapping[str, object], repository_root: Path, *, tracked: bool
) -> ArtifactExpectation:
    expected = {"id", "path", "sha256", "day"} if tracked else {
        "id",
        "path",
        "sha256",
        "size_bytes",
        "required_for_full_checkpoint",
    }
    _require_keys(payload, expected, "tracked artifact" if tracked else "local artifact")
    day = int(payload["day"]) if tracked else None
    if tracked and not (1 <= int(day) <= 13):
        raise ValueError("Tracked checkpoint artifact day must be between 1 and 13")
    size = None if tracked else int(payload["size_bytes"])
    if size is not None and size <= 0:
        raise ValueError("Local checkpoint artifact size must be positive")
    return ArtifactExpectation(
        artifact_id=str(payload["id"]),
        path=_repository_path(repository_root, payload["path"], "artifact.path"),
        sha256=_validate_hash(payload["sha256"], "artifact.sha256"),
        day=day,
        tracked=tracked,
        size_bytes=size,
        required_for_full_checkpoint=(
            True if tracked else bool(payload["required_for_full_checkpoint"])
        ),
    )


def load_reproducibility_spec(
    config_path: Path, repository_root: Path
) -> ReproducibilitySpec:
    """Load the frozen Day 14 contract and reject silent scope drift."""

    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _require_keys(
        payload,
        {
            "schema_version",
            "checkpoint_id",
            "baseline_commit",
            "protocol_family",
            "replay",
            "runtime",
            "requirements",
            "output",
            "scope",
            "local_artifacts",
            "tracked_artifacts",
        },
        "configuration",
    )
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported Day 14 checkpoint schema")
    if payload["protocol_family"] != "source_only_domain_generalisation":
        raise ValueError("Day 14 must preserve the strict source-only protocol")
    if payload["scope"] != FALSE_SCOPE:
        raise ValueError("Day 14 scope enables a prohibited operation")
    baseline_commit = str(payload["baseline_commit"])
    if len(baseline_commit) != 40 or any(
        character not in "0123456789abcdef" for character in baseline_commit
    ):
        raise ValueError("baseline_commit must be a lowercase full Git hash")

    replay = payload["replay"]
    runtime = payload["runtime"]
    requirements = payload["requirements"]
    output = payload["output"]
    for value, name in (
        (replay, "replay"),
        (runtime, "runtime"),
        (requirements, "requirements"),
        (output, "output"),
    ):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a TOML table")
    _require_keys(
        replay,
        {
            "receipt_path",
            "receipt_sha256",
            "minimum_test_count",
            "minimum_repository_candidate_paths",
        },
        "replay",
    )
    _require_keys(
        runtime,
        {"python_major_minor", "python_constraint", "packages"},
        "runtime",
    )
    _require_keys(
        requirements,
        {"pyproject_path", "runtime_requirements_path", "lock_path"},
        "requirements",
    )
    _require_keys(
        output,
        {"report_path", "artifact_inventory_path", "environment_path"},
        "output",
    )
    if runtime["python_major_minor"] != "3.12" or runtime["python_constraint"] != ">=3.12,<3.13":
        raise ValueError("Day 14 Python contract changed")
    expected_packages = {
        str(name): str(version) for name, version in runtime["packages"].items()
    }
    if set(expected_packages) != {
        "numpy", "Pillow", "scikit-learn", "scipy", "joblib", "threadpoolctl", "narwhals"
    }:
        raise ValueError("Day 14 expected package set changed")
    tracked = tuple(
        _artifact_from_payload(item, repository_root, tracked=True)
        for item in payload["tracked_artifacts"]
    )
    local = tuple(
        _artifact_from_payload(item, repository_root, tracked=False)
        for item in payload["local_artifacts"]
    )
    all_ids = [artifact.artifact_id for artifact in (*tracked, *local)]
    all_paths = [artifact.path for artifact in (*tracked, *local)]
    if len(tracked) != 23 or len(set(all_ids)) != len(all_ids):
        raise ValueError("Day 14 artifact inventory must contain 23 tracked unique IDs")
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("Day 14 artifact paths must be unique")
    if {artifact.day for artifact in tracked} != set(range(1, 14)):
        raise ValueError("Day 14 tracked inventory must cover every day from 1 to 13")
    if len(local) != 2 or not all(item.required_for_full_checkpoint for item in local):
        raise ValueError("Day 14 requires the archive and feature cache locally")
    minimum_tests = int(replay["minimum_test_count"])
    minimum_paths = int(replay["minimum_repository_candidate_paths"])
    if minimum_tests < 139 or minimum_paths < 171:
        raise ValueError("Day 14 minimum acceptance counts were weakened")

    return ReproducibilitySpec(
        repository_root=repository_root.resolve(),
        config_path=config_path.resolve(),
        checkpoint_id=str(payload["checkpoint_id"]),
        baseline_commit=baseline_commit,
        protocol_family=str(payload["protocol_family"]),
        replay_receipt_path=_repository_path(repository_root, replay["receipt_path"], "replay.receipt_path"),
        replay_receipt_sha256=_validate_hash(replay["receipt_sha256"], "replay.receipt_sha256"),
        minimum_test_count=minimum_tests,
        minimum_repository_candidate_paths=minimum_paths,
        python_major_minor=str(runtime["python_major_minor"]),
        python_constraint=str(runtime["python_constraint"]),
        expected_packages=expected_packages,
        pyproject_path=_repository_path(repository_root, requirements["pyproject_path"], "requirements.pyproject_path"),
        runtime_requirements_path=_repository_path(repository_root, requirements["runtime_requirements_path"], "requirements.runtime_requirements_path"),
        lock_path=_repository_path(repository_root, requirements["lock_path"], "requirements.lock_path"),
        report_path=_repository_path(repository_root, output["report_path"], "output.report_path"),
        artifact_inventory_path=_repository_path(repository_root, output["artifact_inventory_path"], "output.artifact_inventory_path"),
        environment_path=_repository_path(repository_root, output["environment_path"], "output.environment_path"),
        tracked_artifacts=tracked,
        local_artifacts=local,
    )


def _portable_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def verify_replay_receipt(spec: ReproducibilitySpec) -> Mapping[str, object]:
    """Verify the clean-checkout replay identity and methodological scope."""

    if sha256_file(spec.replay_receipt_path) != spec.replay_receipt_sha256:
        raise ValueError("Clean replay receipt SHA-256 mismatch")
    receipt = json.loads(spec.replay_receipt_path.read_text(encoding="utf-8"))
    if receipt["baseline_commit"] != spec.baseline_commit:
        raise ValueError("Clean replay receipt baseline commit mismatch")
    if receipt["status"] != "pass_with_documented_non_independent_reproduction_limit":
        raise ValueError("Clean replay receipt does not record a passing status")
    if receipt["execution"]["independent_non_author_reproduction"] is not False:
        raise ValueError("Day 14 must not fabricate independent reproduction")
    if receipt["execution"]["temporary_clean_worktree_removed"] is not True:
        raise ValueError("Temporary clean replay worktree was not removed")
    if any(receipt["scope_guard"].values()):
        raise ValueError("Clean replay receipt records prohibited scope")
    phases = {phase["id"]: phase for phase in receipt["phases"]}
    expected_phases = {
        "repository_day11_day13",
        "day3_archive_identity",
        "days4_to_7_full_data_replay",
        "replay_path_guard_incident",
        "days8_to_10_preprocessing_replay",
        "day12_model_replay",
    }
    if set(phases) != expected_phases:
        raise ValueError("Clean replay phase set changed")
    for phase_id, phase in phases.items():
        allowed_status = (
            "resolved_without_policy_exception"
            if phase_id == "replay_path_guard_incident"
            else "pass"
        )
        if phase["status"] != allowed_status:
            raise ValueError(f"Clean replay phase {phase_id} did not pass")
    repository_phase = phases["repository_day11_day13"]["observed"]
    if int(repository_phase["test_count"]) < spec.minimum_test_count:
        raise ValueError("Clean replay test count is below the frozen minimum")
    if int(repository_phase["tracked_changes_after_phase"]) != 0:
        raise ValueError("Clean repository replay changed tracked artifacts")
    model_phase = phases["day12_model_replay"]["observed"]
    if model_phase["score_csv_sha256"] != next(
        artifact.sha256
        for artifact in spec.tracked_artifacts
        if artifact.artifact_id == "ocsvm_recording_scores"
    ):
        raise ValueError("Day 12 replay score hash differs from accepted evidence")
    return receipt


def verify_artifact_inventory(
    spec: ReproducibilitySpec, *, include_local: bool
) -> tuple[tuple[Mapping[str, object], ...], str]:
    """Verify all tracked artifacts and optionally the two large local inputs."""

    rows: list[Mapping[str, object]] = []
    artifacts: Sequence[ArtifactExpectation] = (
        (*spec.tracked_artifacts, *spec.local_artifacts)
        if include_local
        else spec.tracked_artifacts
    )
    for artifact in sorted(
        artifacts,
        key=lambda item: (
            99 if item.day is None else item.day,
            item.artifact_id,
        ),
    ):
        if not artifact.path.is_file():
            raise ValueError(f"Checkpoint artifact is missing: {artifact.artifact_id}")
        size = artifact.path.stat().st_size
        if artifact.size_bytes is not None and size != artifact.size_bytes:
            raise ValueError(f"Checkpoint artifact size mismatch: {artifact.artifact_id}")
        observed = sha256_file(artifact.path)
        if observed != artifact.sha256:
            raise ValueError(f"Checkpoint artifact SHA-256 mismatch: {artifact.artifact_id}")
        rows.append(
            {
                "day": "local" if artifact.day is None else artifact.day,
                "artifact_id": artifact.artifact_id,
                "path": _portable_path(artifact.path, spec.repository_root),
                "tracked": str(artifact.tracked).lower(),
                "size_bytes": size,
                "expected_sha256": artifact.sha256,
                "observed_sha256": observed,
                "status": "pass",
            }
        )
    stream = StringIO(newline="")
    fieldnames = (
        "day",
        "artifact_id",
        "path",
        "tracked",
        "size_bytes",
        "expected_sha256",
        "observed_sha256",
        "status",
    )
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return tuple(rows), stream.getvalue()


def _parse_requirement_file(path: Path) -> Mapping[str, str]:
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line or line.count("==") != 1:
            raise ValueError(f"Requirement is not exactly pinned: {line}")
        name, version = line.split("==", maxsplit=1)
        normalized = name.strip().lower()
        if not normalized or normalized in result or not version.strip():
            raise ValueError("Requirement file contains an invalid or duplicate package")
        result[normalized] = version.strip()
    return result


def verify_environment(spec: ReproducibilitySpec) -> Mapping[str, object]:
    """Reconcile the interpreter, installed distributions, and three lock files."""

    observed_python = platform.python_version()
    if f"{sys.version_info.major}.{sys.version_info.minor}" != spec.python_major_minor:
        raise ValueError("Python major/minor differs from Day 14 contract")
    installed: dict[str, str] = {}
    for name, expected in spec.expected_packages.items():
        try:
            observed = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError as error:
            raise ValueError(f"Required distribution is not installed: {name}") from error
        if observed != expected:
            raise ValueError(
                f"Installed distribution version mismatch: {name}={observed}, expected={expected}"
            )
        installed[name] = observed
    runtime_requirements = _parse_requirement_file(spec.runtime_requirements_path)
    lock_requirements = _parse_requirement_file(spec.lock_path)
    expected_normalized = {
        name.lower(): version for name, version in spec.expected_packages.items()
    }
    if runtime_requirements != {
        name: expected_normalized[name] for name in DIRECT_RUNTIME_PACKAGES
    }:
        raise ValueError("requirements.txt differs from approved direct dependencies")
    if lock_requirements != expected_normalized:
        raise ValueError("requirements-lock.txt differs from the exact runtime set")
    pyproject = tomllib.loads(spec.pyproject_path.read_text(encoding="utf-8"))
    project = pyproject["project"]
    if project["requires-python"] != spec.python_constraint:
        raise ValueError("pyproject Python constraint differs from checkpoint")
    pyproject_requirements: dict[str, str] = {}
    for requirement in project["dependencies"]:
        if requirement.count("==") != 1:
            raise ValueError("pyproject runtime dependency is not exactly pinned")
        name, version = requirement.split("==", maxsplit=1)
        pyproject_requirements[name.lower()] = version
    if pyproject_requirements != runtime_requirements:
        raise ValueError("pyproject and requirements.txt direct dependencies disagree")
    return {
        "python": {
            "implementation": platform.python_implementation(),
            "version": observed_python,
            "constraint": spec.python_constraint,
            "status": "pass",
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "logical_cpu_count": __import__("os").cpu_count(),
        },
        "installed_packages": dict(sorted(installed.items())),
        "requirements": {
            "pyproject_sha256": sha256_file(spec.pyproject_path),
            "runtime_requirements_sha256": sha256_file(spec.runtime_requirements_path),
            "lock_sha256": sha256_file(spec.lock_path),
            "direct_dependency_count": len(runtime_requirements),
            "locked_distribution_count": len(lock_requirements),
            "status": "pass",
        },
    }


def verify_baseline_commit(spec: ReproducibilitySpec) -> Mapping[str, object]:
    """Verify that the pushed Day 13 baseline remains in local Git history."""

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=spec.repository_root,
            capture_output=True,
            text=True,
            check=False,
        )

    object_check = run("cat-file", "-e", f"{spec.baseline_commit}^{{commit}}")
    head_ancestor = run("merge-base", "--is-ancestor", spec.baseline_commit, "HEAD")
    origin_ancestor = run(
        "merge-base", "--is-ancestor", spec.baseline_commit, "origin/main"
    )
    if any(result.returncode != 0 for result in (object_check, head_ancestor, origin_ancestor)):
        raise ValueError("Day 13 baseline commit is missing from HEAD or origin/main history")
    return {
        "commit": spec.baseline_commit,
        "commit_object_exists": True,
        "ancestor_of_head": True,
        "ancestor_of_origin_main": True,
        "status": "pass",
    }


def build_reproducibility_checkpoint(
    spec: ReproducibilitySpec,
    *,
    test_summary: CommandSummary,
    policy_summary: CommandSummary,
) -> CheckpointArtifacts:
    """Build the full local Day 14 checkpoint after acceptance commands pass."""

    if test_summary.status != "pass" or test_summary.observed_count < spec.minimum_test_count:
        raise ValueError("Full test suite did not satisfy the Day 14 minimum")
    if (
        policy_summary.status != "pass"
        or policy_summary.observed_count < spec.minimum_repository_candidate_paths
    ):
        raise ValueError("Repository policy did not satisfy the Day 14 minimum")
    receipt = verify_replay_receipt(spec)
    inventory_rows, inventory_csv = verify_artifact_inventory(spec, include_local=True)
    environment = verify_environment(spec)
    baseline = verify_baseline_commit(spec)
    environment_json = json.dumps(
        environment, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    inventory_hash = hashlib.sha256(inventory_csv.encode("utf-8")).hexdigest()
    environment_hash = hashlib.sha256(environment_json.encode("utf-8")).hexdigest()
    module_path = Path(__file__).resolve()
    report = {
        "schema_version": 1,
        "evidence_type": "day14_reproducibility_checkpoint",
        "checkpoint_id": spec.checkpoint_id,
        "status": "pass_with_documented_independence_and_final_data_limits",
        "question": "Can the committed Day 1-13 foundation be reproduced and audited without changing the protocol or accessing protected data?",
        "answer": "Yes on the verified local Windows/Python environment: tracked evidence, full-data preprocessing, tests, metrics and baseline recording scores reproduced. This is not independent non-author reproduction and is not final-performance evidence.",
        "builder": {
            "config_path": _portable_path(spec.config_path, spec.repository_root),
            "config_sha256": sha256_file(spec.config_path),
            "module_path": _portable_path(module_path, spec.repository_root),
            "module_sha256": sha256_file(module_path),
            "deterministic_timestamp_omitted": True,
        },
        "baseline": baseline,
        "clean_replay": {
            "receipt_path": _portable_path(spec.replay_receipt_path, spec.repository_root),
            "receipt_sha256": spec.replay_receipt_sha256,
            "status": receipt["status"],
            "phase_count": len(receipt["phases"]),
            "independent_non_author_reproduction": False,
        },
        "acceptance_commands": {
            "tests": {
                "command": test_summary.command,
                "status": test_summary.status,
                "test_count": test_summary.observed_count,
            },
            "repository_policy": {
                "command": policy_summary.command,
                "status": policy_summary.status,
                "candidate_path_count": policy_summary.observed_count,
            },
        },
        "artifact_verification": {
            "status": "pass",
            "tracked_artifact_count": len(spec.tracked_artifacts),
            "local_artifact_count": len(spec.local_artifacts),
            "verified_byte_count": sum(int(row["size_bytes"]) for row in inventory_rows),
            "inventory_path": _portable_path(spec.artifact_inventory_path, spec.repository_root),
            "inventory_sha256": inventory_hash,
        },
        "environment": {
            **environment,
            "artifact_path": _portable_path(spec.environment_path, spec.repository_root),
            "artifact_sha256": environment_hash,
        },
        "reproduced_evidence": {
            "archive_identity": "exact size, MD5 and SHA-256 pass",
            "recording_manifest": "4209 rows and frozen hash reproduced",
            "audio_audit": "4209 verified/readable recordings and zero exact duplicate groups reproduced",
            "split_and_leakage": "4209 exclusive roles, 960 protected final recordings and frozen leakage hash reproduced",
            "waveform_features_visuals": "frozen Day 8-10 hashes reproduced",
            "binary_metrics": "Day 11 known-answer hash reproduced",
            "ocsvm_baseline": "feature-cache and 240-score hashes, selected parameters and development metrics reproduced",
            "baseline_evaluation": "Day 13 report hash reproduced",
        },
        "contribution_scope": {
            "software_application": "one-command checkpoint over the versioned repository evidence",
            "engineering_contribution": "clean-checkout replay, environment reconciliation and hash inventory",
            "research_contribution": "no new model result; confidence that the weak baseline evidence is reproducible",
            "publication_quality": False,
        },
        "scope_guard": {
            **FALSE_SCOPE,
            "existing_baseline_replayed": True,
            "candidate_grid_expanded": False,
            "threshold_policy_changed": False,
        },
        "known_limitations": [
            "the replay was executed in the primary implementer's workspace with Codex and is not independent non-author reproduction",
            "the full local checkpoint requires the ignored 1.08 GB archive, extracted audio and 19.8 MB feature cache",
            "the verified interpreter is CPython 3.12.13 on Windows AMD64; cross-platform numerical identity is not yet demonstrated",
            "the Day 12 report provenance hash changes when replayed at a later commit, while the accepted recording-score hash remains identical",
            "no target-adaptation, final-source or final-target result was opened",
            "the weak development baseline remains unsuitable for an effectiveness claim",
        ],
        "next_gate": "prospectively define and implement a simple statistical/energy sanity baseline before any deep model",
    }
    return CheckpointArtifacts(
        report=report,
        inventory_csv=inventory_csv,
        environment_json=environment_json,
    )


def write_reproducibility_checkpoint(
    spec: ReproducibilitySpec, artifacts: CheckpointArtifacts
) -> None:
    """Publish portable Day 14 checkpoint files."""

    outputs = (
        (spec.artifact_inventory_path, artifacts.inventory_csv),
        (spec.environment_path, artifacts.environment_json),
        (
            spec.report_path,
            json.dumps(artifacts.report, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
        ),
    )
    for path, text in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
