"""Executable repository and data-governance checks.

The checker operates on Git-tracked paths. Ignore rules remain useful, but the
research boundary is whether a prohibited artifact can enter a commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import tomllib
from typing import Iterable


@dataclass(frozen=True)
class RepositoryPolicy:
    """Normalized repository-boundary configuration."""

    schema_version: int
    policy_id: str
    required_paths: tuple[str, ...]
    restricted_directories: tuple[str, ...]
    allowed_restricted_files: frozenset[str]
    allowed_suffix_rules: tuple[tuple[str, tuple[str, ...]], ...]
    forbidden_basenames: frozenset[str]
    forbidden_suffixes: tuple[str, ...]
    config_scan_globs: tuple[str, ...]
    config_scan_excluded_files: frozenset[str]
    forbidden_path_fragments: tuple[str, ...]


def _normalize_path(value: str) -> str:
    """Return a portable, repository-relative path representation."""

    normalized = PurePosixPath(value.replace("\\", "/")).as_posix()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def load_policy(path: Path) -> RepositoryPolicy:
    """Load and validate a repository policy from TOML."""

    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(f"Unsupported repository policy schema: {schema_version!r}")

    boundaries = payload["tracked_boundaries"]
    structure = payload["structure"]
    file_safety = payload["file_safety"]
    config_safety = payload["config_safety"]

    return RepositoryPolicy(
        schema_version=schema_version,
        policy_id=str(payload["policy_id"]),
        required_paths=tuple(
            _normalize_path(item).rstrip("/")
            for item in structure["required_paths"]
        ),
        restricted_directories=tuple(
            _normalize_path(item).rstrip("/")
            for item in boundaries["restricted_directories"]
        ),
        allowed_restricted_files=frozenset(
            _normalize_path(item)
            for item in boundaries["allowed_restricted_files"]
        ),
        allowed_suffix_rules=tuple(
            (
                _normalize_path(rule["prefix"]).rstrip("/") + "/",
                tuple(str(suffix).lower() for suffix in rule["suffixes"]),
            )
            for rule in file_safety.get("allowed_suffix_rules", ())
        ),
        forbidden_basenames=frozenset(
            str(item).lower() for item in file_safety["forbidden_basenames"]
        ),
        forbidden_suffixes=tuple(
            sorted(
                (str(item).lower() for item in file_safety["forbidden_suffixes"]),
                key=len,
                reverse=True,
            )
        ),
        config_scan_globs=tuple(config_safety["scan_globs"]),
        config_scan_excluded_files=frozenset(
            _normalize_path(item)
            for item in config_safety.get("excluded_files", ())
        ),
        forbidden_path_fragments=tuple(
            config_safety["forbidden_path_fragments"]
        ),
    )


def _is_under(path: str, directory: str) -> bool:
    return path == directory or path.startswith(directory + "/")


def repository_structure_violations(
    repository_root: Path, policy: RepositoryPolicy
) -> tuple[str, ...]:
    """Return required repository paths that are absent or the wrong type."""

    violations: list[str] = []
    for relative_path in policy.required_paths:
        path = repository_root / relative_path
        if not path.is_dir():
            violations.append(f"missing required directory: {relative_path}")
    return tuple(sorted(violations))


def tracked_path_violations(
    tracked_paths: Iterable[str], policy: RepositoryPolicy
) -> tuple[str, ...]:
    """Return violations found among Git-tracked paths."""

    violations: list[str] = []
    for raw_path in tracked_paths:
        path = _normalize_path(raw_path)
        lower_path = path.lower()
        basename = PurePosixPath(lower_path).name

        restricted = any(
            _is_under(path, directory)
            for directory in policy.restricted_directories
        )
        if restricted and path not in policy.allowed_restricted_files:
            violations.append(f"restricted tracked path: {path}")

        if basename in policy.forbidden_basenames:
            violations.append(f"forbidden tracked basename: {path}")

        has_forbidden_suffix = any(
            lower_path.endswith(suffix) for suffix in policy.forbidden_suffixes
        )
        has_allowed_suffix_rule = any(
            path.startswith(prefix)
            and any(lower_path.endswith(suffix) for suffix in allowed_suffixes)
            for prefix, allowed_suffixes in policy.allowed_suffix_rules
        )
        if has_forbidden_suffix and not has_allowed_suffix_rule:
            violations.append(f"forbidden tracked artifact type: {path}")

    return tuple(sorted(set(violations)))


def config_path_violations(
    repository_root: Path, policy: RepositoryPolicy
) -> tuple[str, ...]:
    """Find personal absolute-path fragments in committed configuration areas."""

    violations: list[str] = []
    visited: set[Path] = set()

    for pattern in policy.config_scan_globs:
        for path in repository_root.glob(pattern):
            if not path.is_file() or path in visited:
                continue
            visited.add(path)
            relative_path = path.relative_to(repository_root).as_posix()
            if relative_path in policy.config_scan_excluded_files:
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                violations.append(
                    f"configuration is not valid UTF-8 text: "
                    f"{path.relative_to(repository_root).as_posix()}"
                )
                continue

            for fragment in policy.forbidden_path_fragments:
                if fragment in content:
                    violations.append(
                        f"personal absolute path fragment {fragment!r} in "
                        f"{relative_path}"
                    )

    return tuple(sorted(set(violations)))
