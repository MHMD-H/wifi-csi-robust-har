"""Read-only exhaustive audit of Wallhack1.8k recordings and PNGs."""

import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .loading import ANTENNAS, DATASET_DIR, RECORDINGS, SCENARIOS, SPLITS
from .splits import class_for_recording

CSI_PATTERN = re.compile(r"\[\s*[+-]?\d+(?:\s*,\s*[+-]?\d+){255}\s*\]\Z")
CLASSES = (0, 1, 2)
MAX_EXAMPLES = 20


def _example(bucket, item):
    if len(bucket) < MAX_EXAMPLES:
        bucket.append(item)


def audit_recording(path: Path, domain: str) -> dict:
    """Check every CSV row and 256-sample CSI vector, without writing caches."""
    issues, examples, reversals = Counter(), [], []
    packet_count, previous_timestamp = 0, None
    expected_class = class_for_recording(path.stem)
    first_timestamp = last_timestamp = None
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"data", "class", "local_timestamp"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path}")
        for row in reader:
            index = packet_count
            packet_count += 1
            if None in row or any(value is None or not value.strip() for value in row.values()):
                issues["missing_or_empty_field_rows"] += 1
                _example(examples, {"packet": index, "issue": "missing_or_empty_field"})
            try:
                if int(row["class"]) != expected_class:
                    issues["class_mismatches"] += 1
                    _example(examples, {"packet": index, "issue": "class_mismatch"})
            except (ValueError, TypeError):
                issues["invalid_class"] += 1
                _example(examples, {"packet": index, "issue": "invalid_class"})
            try:
                timestamp = int(row["local_timestamp"])
                if first_timestamp is None:
                    first_timestamp = timestamp
                last_timestamp = timestamp
                if previous_timestamp is not None and timestamp < previous_timestamp:
                    issues["timestamp_reversals"] += 1
                    reversals.append({"packet_before": index - 1, "packet_after": index,
                                      "before": previous_timestamp, "after": timestamp,
                                      "difference": timestamp - previous_timestamp})
                previous_timestamp = timestamp
            except (ValueError, TypeError):
                issues["invalid_timestamps"] += 1
                _example(examples, {"packet": index, "issue": "invalid_timestamp"})
                previous_timestamp = None
            payload = row["data"]
            if not isinstance(payload, str) or CSI_PATTERN.fullmatch(payload) is None:
                issues["malformed_csi_rows"] += 1
                _example(examples, {"packet": index, "issue": "CSI_format_or_length"})
                continue
            samples = np.fromstring(payload[1:-1], sep=",", dtype=np.int32)
            if samples.size != 256 or np.any(samples < -32768) or np.any(samples > 32767):
                issues["malformed_csi_rows"] += 1
                _example(examples, {"packet": index, "issue": "CSI_range_or_length"})
    return {"domain": domain, "recording": path.name, "class": expected_class,
            "packets": packet_count, "first_timestamp": first_timestamp,
            "last_timestamp": last_timestamp, "issues": dict(issues),
            "examples": examples, "reversals": reversals}


def audit_images(folder: Path, domain: str) -> dict:
    """Validate all labels and physical PNGs, including unlabeled files."""
    issues, examples, balances, seen, hashes, labels = Counter(), [], {}, {}, defaultdict(list), []
    for split in SPLITS:
        path = folder / f"{split}Labels.csv"
        balance = Counter()
        with path.open(newline="", encoding="utf-8") as stream:
            for line, row in enumerate(csv.reader(stream), 1):
                try:
                    if len(row) != 3:
                        raise ValueError("three columns required")
                    image_id, cls, room = map(int, row)
                except ValueError:
                    issues["invalid_label_rows"] += 1
                    _example(examples, {"split": split, "line": line, "issue": "invalid_label"})
                    continue
                if image_id < 0 or cls not in CLASSES or room not in range(6) or (cls == 0) != (room == 0):
                    issues["invalid_label_rows"] += 1
                    _example(examples, {"split": split, "line": line, "issue": "invalid_class_or_room"})
                if image_id in seen:
                    issues["duplicate_label_ids"] += 1
                    _example(examples, {"split": split, "image_id": image_id,
                                        "issue": "duplicate_id", "first": seen[image_id]})
                else:
                    seen[image_id] = {"class": cls, "room": room, "split": split}
                balance[cls] += 1
                labels.append((image_id, cls, room, split))
        balances[split] = {str(cls): balance[cls] for cls in CLASSES}
    pngs = {p.stem: p for p in folder.glob("*.png")}
    unlabeled = sorted((name for name in pngs if not name.isdecimal() or int(name) not in seen),
                       key=lambda name: (not name.isdecimal(), int(name) if name.isdecimal() else name))
    issues["missing_labeled_pngs"] = sum(str(image_id) not in pngs for image_id in seen)
    if issues["missing_labeled_pngs"]:
        _example(examples, {"issue": "missing_labeled_pngs",
                            "ids": [image_id for image_id in seen if str(image_id) not in pngs][:MAX_EXAMPLES]})
    for name, path in pngs.items():
        try:
            with Image.open(path) as image:
                image.load()
                if image.format != "PNG" or image.mode != "L" or image.size != (400, 52):
                    issues["unexpected_png_format_mode_or_shape"] += 1
                    _example(examples, {"image": path.name, "issue": "format_mode_or_shape",
                                        "format": image.format, "mode": image.mode, "size": image.size})
                gray = np.asarray(image.convert("L"), dtype=np.uint8)
                if gray.min() == gray.max():
                    issues["constant_pngs"] += 1
                    _example(examples, {"image": path.name, "issue": "constant"})
                digest = hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()
                hashes[digest].append(name)
        except (OSError, ValueError, UnidentifiedImageError):
            issues["unreadable_pngs"] += 1
            _example(examples, {"image": path.name, "issue": "unreadable"})
    issues["duplicate_pixel_pngs"] = sum(len(names) - 1 for names in hashes.values())
    issues["cross_split_duplicate_pixels"] = sum(
        len({seen[int(name)]["split"] for name in names if name.isdecimal() and int(name) in seen}) > 1
        for names in hashes.values())
    return {"domain": domain, "png_files": len(pngs), "label_rows": len(labels),
            "unlabeled_pngs": unlabeled, "balances": balances,
            "issues": {key: value for key, value in issues.items() if value}, "examples": examples}


def audit_dataset(root: Path = DATASET_DIR) -> dict:
    """Inventory 44 recordings, 12 label files and all physical PNGs."""
    recordings, images = [], []
    for scenario in SCENARIOS:
        for antenna in ANTENNAS:
            domain = f"{scenario}/{antenna}"
            folder = root / domain
            for name in RECORDINGS:
                recordings.append(audit_recording(folder / f"{name}.csv", domain))
            images.append(audit_images(folder / "spectrograms", domain))
    totals = Counter()
    for row in recordings:
        totals["recordings"] += 1
        totals["packets"] += row["packets"]
        totals.update(row["issues"])
    for row in images:
        totals["png_files"] += row["png_files"]
        totals["label_rows"] += row["label_rows"]
        totals["unlabeled_pngs"] += len(row["unlabeled_pngs"])
        totals.update({"image_" + key: value for key, value in row["issues"].items()})
    return {"audit_version": 1, "raw_root": "data/raw/wallhack1.8k",
            "coverage": "all CSV rows and all physical PNGs", "totals": dict(totals),
            "recordings": recordings, "images": images}
