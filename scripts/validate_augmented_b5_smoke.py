"""Run the Day 31 synthetic-only SNR-to-B5 integration smoke test."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from argus.audio.augmented_b5_smoke import run_augmented_b5_smoke  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/experiments/day31_synthetic_augmented_b5_smoke_v1.toml",
        help="Repository-relative Day 31 TOML config.",
    )
    args = parser.parse_args()
    report, provenance, report_bytes = run_augmented_b5_smoke(ROOT / args.config, ROOT)
    paired = report["paired_training"]
    print(f"evidence type: {report['evidence_type']}")
    print(f"training parents per condition: {paired['parent_count']}")
    print(f"paired B5 models: {len(paired['conditions'])}")
    print(f"augmentation provenance rows: {report['augmentation_provenance']['row_count']}")
    print(f"max observed SNR error (dB): {report['augmentation_provenance']['maximum_observed_snr_error_db']:.12g}")
    print(f"report SHA-256: {hashlib.sha256(report_bytes).hexdigest()}")
    print(f"provenance SHA-256: {hashlib.sha256(provenance).hexdigest()}")
    print("MIMII/DEMAND audio, dataset metrics, target and primary final test: not accessed")
    print("Synthetic scores are not performance evidence; no superiority claim made")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
