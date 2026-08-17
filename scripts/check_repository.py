"""Check the tracked Argus repository against Day 2 data-governance policy."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.repository import (  # noqa: E402
    config_path_violations,
    load_policy,
    repository_structure_violations,
    tracked_path_violations,
)


def git_tracked_paths(repository_root: Path) -> tuple[str, ...]:
    """Return repository paths currently present in Git's index."""

    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repository_root,
        check=True,
        capture_output=True,
    )
    return tuple(
        item.decode("utf-8")
        for item in result.stdout.split(b"\0")
        if item
    )


def main() -> int:
    policy_path = PROJECT_ROOT / "configs/repository_policy.toml"
    policy = load_policy(policy_path)
    tracked_paths = git_tracked_paths(PROJECT_ROOT)

    violations = [
        *repository_structure_violations(PROJECT_ROOT, policy),
        *tracked_path_violations(tracked_paths, policy),
        *config_path_violations(PROJECT_ROOT, policy),
    ]
    if violations:
        print(f"repository policy: FAIL ({policy.policy_id})")
        for violation in sorted(set(violations)):
            print(f"- {violation}")
        return 1

    print(
        f"repository policy: PASS ({policy.policy_id}; "
        f"{len(tracked_paths)} tracked paths checked)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
