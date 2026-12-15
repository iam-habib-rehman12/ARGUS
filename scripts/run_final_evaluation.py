"""Refuse-by-default entry point for the single-shot final evaluation.

Default invocation performs the gate audit and exits. It opens no audio, no
manifest, no split row, no cache and no checkpoint. Real scoring requires the
gate to pass *and* an explicit ``--execute``; even then it consumes only
already-permitted feature inputs supplied by the caller's environment.

Exit codes
----------
0  gate passed and (if requested) evaluation completed
2  gate refused; every failing check is printed
3  execution requested but refused because a precondition is unmet
4  execution requested on an unimplemented input adapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.governance.final_evaluation_gate import (  # noqa: E402
    FinalEvaluationRefused,
    default_gate_paths,
    evaluate_gate,
    historical_artifact_state,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the single-shot final-evaluation gate. Does not open protected "
            "data unless every precondition passes and --execute is supplied."
        )
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Request the single-shot evaluation. Refused unless the gate passes.",
    )
    parser.add_argument(
        "--authorization",
        default=None,
        help="Override the authorization record path (reviewed record only).",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Override the reviewed protocol path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the gate audit as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = default_gate_paths(REPOSITORY_ROOT)

    authorization_path = (
        Path(args.authorization) if args.authorization else paths["authorization_path"]
    )
    protocol_path = Path(args.protocol) if args.protocol else paths["protocol_path"]

    outcome = evaluate_gate(
        root=REPOSITORY_ROOT,
        authorization_path=authorization_path,
        protocol_path=protocol_path,
        leakage_report_path=paths["leakage_report_path"],
        expected_policy_id=paths["expected_policy_id"],
    )
    historical = historical_artifact_state(paths["historical_leakage_path"])
    checks = outcome.checks + (historical,)
    allowed = outcome.allowed and historical.passed

    if args.json:
        print(
            json.dumps(
                {
                    "gate_id": "argus-final-evaluation-gate-v1",
                    "allowed": allowed,
                    "execute_requested": bool(args.execute),
                    "checks": [
                        {"name": check.name, "passed": check.passed, "detail": check.detail}
                        for check in checks
                    ],
                },
                indent=2,
            )
        )
    else:
        print("Final-evaluation gate audit")
        print("===========================")
        for check in checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"  [{status}] {check.name}: {check.detail}")
        print()

    if not allowed:
        if args.execute:
            print("REFUSED: execution requested but preconditions are unmet.", file=sys.stderr)
            return 3
        print("Gate is closed. No protected data was opened.")
        return 0 if not args.json else 2

    if not args.execute:
        print("Gate is open, but no evaluation was requested.")
        print("Re-run with --execute once the reviewed input adapter is in place.")
        return 0

    print(
        "REFUSED: gate passed, but no reviewed feature-input adapter is bound yet. "
        "Implementing data access is a separate, explicitly scoped step.",
        file=sys.stderr,
    )
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
