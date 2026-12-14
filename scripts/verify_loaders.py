"""Exercise both existing loaders on all raw recordings and labeled PNGs."""

import json
from pathlib import Path

import numpy as np

from src.wifi_csi_har.data.loading import (
    ANTENNAS, SCENARIOS, SPLITS, WallhackDataset, WallhackSpectrogramDataset,
    list_recordings,
)


def main():
    result = {"raw_recordings": 0, "raw_windows_checked": 0,
              "labeled_images_checked": 0, "errors": []}
    for scenario in SCENARIOS:
        for antenna in ANTENNAS:
            for path in list_recordings(scenario, antenna):
                try:
                    dataset = WallhackDataset(path, window_size=400, stride=400)
                    result["raw_recordings"] += 1
                    for index in range(len(dataset)):
                        image, label = dataset[index]
                        if image.shape != (1, 52, 400) or not np.isfinite(image).all() or label not in (0, 1, 2):
                            raise ValueError(f"Invalid window {index}")
                        result["raw_windows_checked"] += 1
                except Exception as exc:
                    result["errors"].append(f"{scenario}/{antenna}/{path.name}: {exc}")
            for split in SPLITS:
                try:
                    dataset = WallhackSpectrogramDataset(scenario, antenna, split)
                    for index in range(len(dataset)):
                        image, label = dataset[index]
                        if image.shape != (1, 52, 400) or not np.isfinite(image).all() or label not in (0, 1, 2):
                            raise ValueError(f"Invalid image {index}")
                        result["labeled_images_checked"] += 1
                except Exception as exc:
                    result["errors"].append(f"{scenario}/{antenna}/{split}: {exc}")
    output = Path("outputs/phase2_loader_check.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
