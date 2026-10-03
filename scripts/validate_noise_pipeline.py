"""Run the Day 30 synthetic-only SNR augmentation pipeline gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from argus.audio.augmentation_pipeline import run_noise_pipeline_smoke  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/augmentation/day30_noise_pipeline_smoke_v1.toml")
    args = parser.parse_args()
    report, provenance = run_noise_pipeline_smoke(ROOT / args.config, ROOT)
    # Paths are fixed by the reviewed configuration; config loading validates
    # that both outputs remain inside the repository.
    import tomllib

    with (ROOT / args.config).open("rb") as stream:
        config = tomllib.load(stream)
    provenance_path = ROOT / config["output"]["provenance_csv_path"]
    report_path = ROOT / config["output"]["report_json_path"]
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    provenance_temp = provenance_path.with_name(f".{provenance_path.name}.{uuid4().hex}.tmp")
    report_temp = report_path.with_name(f".{report_path.name}.{uuid4().hex}.tmp")
    try:
        provenance_temp.write_bytes(provenance)
        report_temp.write_bytes(report_bytes)
        os.replace(provenance_temp, provenance_path)
        os.replace(report_temp, report_path)
    finally:
        provenance_temp.unlink(missing_ok=True)
        report_temp.unlink(missing_ok=True)
    print(f"evidence: {report['evidence_type']}")
    print(f"synthetic provenance rows: {report['provenance_rows']}")
    print(f"SNR augmentation probability: {report['augmentation_contract']['probability']}")
    print(f"derived synthetic test conditions: {report['evaluation_conditions']['separate_derived_conditions']}")
    print(f"provenance SHA-256: {hashlib.sha256(provenance).hexdigest()}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print("MIMII audio/model training/metrics/final-test access: not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
