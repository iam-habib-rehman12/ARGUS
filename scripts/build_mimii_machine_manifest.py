"""Index DCASE 2020 MIMII pump WAVs by official partition and machine ID."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.data.mimii_dcase2020 import (  # noqa: E402
    DEFAULT_PUMP_MACHINE_IDS,
    scan_dcase2020_pump,
    write_mimii_machine_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pump-root",
        type=Path,
        default=Path("data/raw/mimii_dcase2020/dev_data/pump"),
        help="Directory containing the official train/ and test/ folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/mimii_dcase2020_pump_machine_manifest_v1.csv"),
    )
    parser.add_argument(
        "--machine-ids",
        nargs="+",
        default=list(DEFAULT_PUMP_MACHINE_IDS),
        help="IDs to include, e.g. 00 02 04 06. Each is indexed independently.",
    )
    args = parser.parse_args()
    pump_root = args.pump_root if args.pump_root.is_absolute() else PROJECT_ROOT / args.pump_root
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    try:
        records = scan_dcase2020_pump(pump_root, machine_ids=args.machine_ids)
        digest = write_mimii_machine_manifest(
            records, pump_root=pump_root, output_csv=output
        )
    except (FileNotFoundError, ValueError, FileExistsError) as error:
        parser.error(str(error))
    counts = Counter((row.machine_id, row.partition, row.condition) for row in records)
    print(f"indexed {len(records)} pump recordings")
    for machine_id in args.machine_ids:
        for partition in ("train", "test"):
            normal = counts[(machine_id.removeprefix("id_"), partition, "normal")]
            anomaly = counts[(machine_id.removeprefix("id_"), partition, "anomaly")]
            print(f"id_{machine_id.removeprefix('id_')} {partition}: normal={normal}, anomaly={anomaly}")
    print(f"manifest: {output.relative_to(PROJECT_ROOT)}")
    print(f"manifest SHA-256: {digest}")
    print("No audio was mixed and no model was trained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
