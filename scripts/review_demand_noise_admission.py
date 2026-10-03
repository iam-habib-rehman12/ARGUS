"""Review whether DEMAND audio admission prerequisites are satisfied."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from argus.data.noise_admission import review_demand_noise_admission  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data/demand_noise_admission_review_v1.toml")
    args = parser.parse_args()
    report = review_demand_noise_admission(ROOT / args.config, ROOT)
    with (ROOT / args.config).open("rb") as stream:
        config = tomllib.load(stream)
    output = ROOT / config["output_report"]
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"decision: {report['decision']}")
    print(f"files held unassigned: {report['candidate_counts']['files']}")
    print(f"archive-level groups: {report['candidate_counts']['archives']}")
    print(f"blockers: {', '.join(report['blockers'])}")
    print("audio admission/augmentation/model/metrics/protected access: no")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
