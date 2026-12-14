"""Generate the Phase 1 split manifest from untouched raw CSVs."""

import argparse
from pathlib import Path

from src.wifi_csi_har.data.splits import write_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("configs/wallhack_raw_splits_v1.json"))
    args = parser.parse_args()
    print(write_manifest(args.output))
