"""Run and publish the Day 14 reproducibility checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.reproducibility import (  # noqa: E402
    CommandSummary,
    build_reproducibility_checkpoint,
    load_reproducibility_spec,
    write_reproducibility_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the Day 1-13 evidence, environment, tests and clean replay."
    )
    parser.add_argument(
        "--config",
        default="configs/reproducibility/day14_checkpoint_v1.toml",
        help="Repository-relative Day 14 checkpoint TOML.",
    )
    return parser.parse_args()


def _run_command(
    arguments: list[str], *, label: str, count_pattern: str
) -> CommandSummary:
    result = subprocess.run(
        arguments,
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = result.stdout + result.stderr
    print(combined, end="" if combined.endswith("\n") else "\n", flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")
    match = re.search(count_pattern, combined)
    if match is None:
        raise RuntimeError(f"{label} output did not contain its acceptance count")
    return CommandSummary(
        command="python " + " ".join(arguments[1:]),
        status="pass",
        observed_count=int(match.group(1)),
    )


def main() -> int:
    args = parse_args()
    config_path = REPOSITORY_ROOT / args.config
    spec = load_reproducibility_spec(config_path, REPOSITORY_ROOT)
    policy = _run_command(
        [sys.executable, "scripts/check_repository.py"],
        label="repository policy",
        count_pattern=r"(\d+) tracked/untracked candidate paths checked",
    )
    tests = _run_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        label="full unit test suite",
        count_pattern=r"Ran (\d+) tests",
    )
    artifacts = build_reproducibility_checkpoint(
        spec,
        test_summary=tests,
        policy_summary=policy,
    )
    write_reproducibility_checkpoint(spec, artifacts)
    report_text = (
        json.dumps(artifacts.report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"checkpoint: {spec.report_path.relative_to(REPOSITORY_ROOT)}")
    print(f"status: {artifacts.report['status']}")
    print(
        "verified artifacts: "
        f"{artifacts.report['artifact_verification']['tracked_artifact_count']} tracked + "
        f"{artifacts.report['artifact_verification']['local_artifact_count']} local"
    )
    print(f"tests: {tests.observed_count} passed")
    print(f"repository candidate paths: {policy.observed_count}")
    print(f"report SHA-256: {hashlib.sha256(report_text.encode('utf-8')).hexdigest()}")
    print("independent non-author reproduction: no")
    print("final source test accessed: no")
    print("final target test accessed: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
