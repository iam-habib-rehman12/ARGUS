"""Source-only B5 preflight; no dataset, cache or research execution is enabled."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
import platform
import re
import subprocess
import tomllib
from typing import Mapping

from argus.data.leakage import DEVELOPMENT_POLICY_ID, load_leakage_spec

CONFIG_PATH = "configs/experiments/b5_development_preflight_v1.toml"
POLICY_PATH = "configs/leakage/mimii_due_pump_development_v2.toml"
BOUND_CONFIGS = (
    "configs/models/compact_cnn_v1.toml", POLICY_PATH,
    "configs/preprocessing/mimii_due_pump_features_v1.toml",
    "configs/experiments/b5_matched_reference_contract_v1.toml",
    "configs/experiments/b5_matched_reference_comparison_smoke_v1.toml",
    "configs/experiments/b5_matched_reference_training_parity_v1.toml",
    "configs/experiments/b5_matched_reference_augmentation_bridge_v1.toml",
    "configs/experiments/b5_generated_noisy_selection_v1.toml",
    "configs/evaluation/b5_uncertainty_admission_contract_v1.json",
    "configs/evaluation/b5_selection_sidecar_export_v1.json",
    "configs/evaluation/b5_matched_reference_input_admission_v1.json",
    "configs/evaluation/b5_input_admission_diagnostics_v2.json",
    "configs/evaluation/b5_input_admission_reader_v2.json",
    "configs/evaluation/b5_matched_reference_input_admission_v2.json",
    "configs/data/demand_archive_roles_v1.toml",
    "configs/data/demand_noise_audio_audit_v1.toml",
    "configs/splits/mimii_due_pump_primary_v1.toml",
    "configs/experiments/due_demand_b5_augmentation_v1.toml",
    "docs/noise_source_registry.md",
    "docs/audits/b5_selection_readiness_2026_11_18_v1/descriptive_amendment_decision.json",
    "docs/audits/b5_selection_readiness_2026_11_18_v1/protocol_disposition_draft.md",
    "docs/audits/d4_protocol_preparation_2026_11_09_v1/protocol_draft.md",
    "docs/audits/d4_d5_followthrough_2026_11_11_v1/decision_record.json",
    "docs/audits/b5_metadata_access_request_2026_11_15_v1/request_draft.json",
    "docs/b5_metadata_access_request.md",
    "docs/audits/b5_metadata_stage_01_2026_11_15_v1/scope_decision.json",
    "docs/audits/b5_sidecar_export_2026_11_18_v1/approval.json",
    "docs/b5_selection_sidecar_export.md",
    "docs/audits/b5_selection_readiness_2026_11_18_v1/input_binding.json",
    "docs/b5_selection_sidecar_export_result.md",
    "docs/audits/b5_input_admission_activation_2026_11_19_v1/approval.json",
    "docs/audits/b5_input_admission_activation_2026_11_19_v1/closure.json",
    "requirements-lock.txt", "requirements-day22-cnn-lock.txt",
    "requirements-development-tests-lock.txt", "pyproject.toml", "AGENTS.md",
)
BOUND_SCRIPTS = (
    "scripts/preflight_matched_reference_b5.py",
    "scripts/run_matched_reference_comparison_smoke.py",
    "scripts/run_matched_reference_training_parity.py",
    "scripts/run_matched_reference_augmentation_smoke.py",
    "scripts/run_matched_reference_noisy_selection_smoke.py",
    "scripts/review_b5_uncertainty_contract.py",
    "scripts/preview_b5_resampling_feasibility.py",
    "scripts/preview_b5_generated_metadata.py",
    "scripts/review_b5_metadata_scope.py",
    "scripts/review_selection_sidecar_export.py",
    "scripts/export_b5_selection_sidecar.py",
    "scripts/read_b5_selection_metadata.py",
    "scripts/review_b5_input_admission.py",
    "scripts/read_b5_matched_reference_inputs.py",
    "scripts/read_b5_matched_reference_inputs_v2.py",
)


def required_source_paths(root: Path) -> set[str]:
    """Bind all package source, plus the prospective B5 configs, CLIs and locks."""
    return {path.relative_to(root).as_posix() for path in (root / "src/argus").rglob("*.py")} | set(BOUND_CONFIGS) | set(BOUND_SCRIPTS)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def verify_source_environment_commit(
    root: Path, source_hashes: Mapping[str, str], expected_packages: Mapping[str, str],
    python_version: str, *, require_committed: bool = False,
    expected_commit: str | None = None,
) -> dict[str, object]:
    """Check source bytes and installed environment, and observe actual Git state.

    The relaxed mode is only for generated-fixture software checks. The strict
    mode additionally requires every input and this workspace to match HEAD.
    Neither mode authorises real data or establishes dataset lineage.
    """
    if not source_hashes:
        raise ValueError("Preflight requires source bindings")
    paths = {}
    for relative, digest in source_hashes.items():
        candidate = Path(relative)
        path = (root / candidate).resolve()
        if (candidate.is_absolute() or ".." in candidate.parts
                or not path.is_relative_to(root.resolve())
                or candidate.parts[0] in {"data", "results", "outputs"}
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Unsafe preflight source path or hash")
        paths[relative] = path
    for relative, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[relative]:
            raise ValueError(f"Preflight source SHA-256 mismatch: {relative}")
    if platform.python_version() != python_version:
        raise ValueError("Preflight Python version mismatch")
    observed_packages = {}
    for package, expected in expected_packages.items():
        observed = metadata.version(package)
        if observed != expected:
            raise ValueError(f"Preflight environment mismatch: {package}")
        observed_packages[package] = observed
    commit = _git(root, "rev-parse", "HEAD").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Preflight requires a full producing commit identity")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("Preflight producing commit mismatch")
    clean = not _git(root, "status", "--porcelain", "--untracked-files=all").strip()
    unmatched = []
    for relative, path in paths.items():
        try:
            committed = _git(root, "show", f"{commit}:{relative}")
        except subprocess.CalledProcessError:
            unmatched.append(relative)
            continue
        # Git stores LF text while a Windows checkout may have CRLF text. Working
        # bytes were checked against their own pinned hash above; compare the
        # producing commit after the repository's text newline conversion.
        if committed.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
            unmatched.append(relative)
    matched = not unmatched
    if require_committed and (not clean or not matched):
        raise ValueError("Preflight requires clean committed source/configuration inputs")
    return {
        "producing_commit": commit, "working_tree_clean": clean,
        "all_sources_match_producing_commit": matched, "unmatched_commit_paths": unmatched,
        "source_hashes": dict(source_hashes), "python_version": python_version,
        "installed_packages": observed_packages,
    }


def inspect_b5_software_preflight(root: Path, *, require_committed: bool = False,
                                  expected_commit: str | None = None) -> dict[str, object]:
    """Read only source files, policies, locks and Git metadata before B5 fixtures."""
    config = root / CONFIG_PATH
    raw = config.read_bytes()
    payload = tomllib.loads(raw.decode("utf-8"))
    if (set(payload) != {"schema_version", "preflight_id", "development_policy_id", "scope", "environment", "sources"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or payload["preflight_id"] != "b5-development-preflight-v1"
            or payload["development_policy_id"] != DEVELOPMENT_POLICY_ID
            or payload["scope"] != {"mode": "software_preflight_only", "real_data_execution_enabled": False, "real_data_query_budget": 0}
            or payload["scope"]["real_data_execution_enabled"] is not False
            or type(payload["scope"]["real_data_query_budget"]) is not int):
        raise ValueError("B5 preflight scope or policy drifted")
    sources = payload["sources"]
    if set(sources) != required_source_paths(root):
        raise ValueError("B5 preflight source inventory is incomplete or unexpected")
    environment = payload["environment"]
    if set(environment) != {"python_version", "packages"}:
        raise ValueError("B5 preflight environment schema drifted")
    # Reconcile all three included requirement locks; installed versions alone
    # must not silently replace the configured dependency contract.
    locked = {}
    for relative in BOUND_CONFIGS:
        if relative.startswith("requirements-"):
            for line in (root / relative).read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.startswith(("#", "-")):
                    name, version = line.split("==")
                    normalized = name.lower().replace("_", "-")
                    if normalized in locked and locked[normalized] != version:
                        raise ValueError("Conflicting B5 requirement locks")
                    locked[normalized] = version
    if environment["packages"] != locked or environment["python_version"] != "3.12.10":
        raise ValueError("B5 preflight environment does not match the pinned recovery stack")
    receipt = verify_source_environment_commit(
        root, {**sources, CONFIG_PATH: hashlib.sha256(raw).hexdigest()},
        environment["packages"], environment["python_version"],
        require_committed=require_committed, expected_commit=expected_commit,
    )
    load_leakage_spec(root / POLICY_PATH, root)  # Never opens the policy's split paths.
    return {"schema_version": 1, "preflight_id": payload["preflight_id"],
            "development_policy_id": DEVELOPMENT_POLICY_ID, **receipt,
            "scope": payload["scope"], "gate0_passed": False,
            "dataset_lineage_verified": False, "research_execution_authorised": False}
