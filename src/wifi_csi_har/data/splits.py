"""Metadata-only raw packet windows and source-only cross-domain split plans."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .loading import DATASET_DIR, RECORDINGS, SCENARIOS, ANTENNAS, WallhackDataset

WINDOW_SIZE = 400
SEED = 20261211
DOMAINS = tuple(f"{s}/{a}" for s in SCENARIOS for a in ANTENNAS)
TRANSFERS = {
    "LOS_to_NLOS": ({"LOS/BQ", "LOS/PIFA"}, {"NLOS/BQ", "NLOS/PIFA"}),
    "NLOS_to_LOS": ({"NLOS/BQ", "NLOS/PIFA"}, {"LOS/BQ", "LOS/PIFA"}),
    "BQ_to_PIFA": ({"LOS/BQ", "NLOS/BQ"}, {"LOS/PIFA", "NLOS/PIFA"}),
    "PIFA_to_BQ": ({"LOS/PIFA", "NLOS/PIFA"}, {"LOS/BQ", "NLOS/BQ"}),
}


def class_for_recording(name):
    if name == "b1":
        return 0
    if name in {f"w{i}" for i in range(1, 6)}:
        return 1
    if name in {f"ww{i}" for i in range(1, 6)}:
        return 2
    raise ValueError(f"Unknown recording: {name}")


def window_key(row):
    return f"{row['recording_id']}:{row['start_packet']}:{row['end_packet']}"


def recording_windows(path, domain, size=WINDOW_SIZE):
    """Validate packet labels and hash complete raw CSI payload windows."""
    expected = class_for_recording(path.stem)
    result, buffer, count = [], [], 0
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"data", "class"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns: {path}")
        for row in reader:
            if int(row["class"]) != expected or not row["data"]:
                raise ValueError(f"Unexpected class or empty CSI in {path}, packet {count}")
            buffer.append(row["data"])
            count += 1
            if len(buffer) == size:
                digest = hashlib.sha256()
                for payload in buffer:
                    digest.update(payload.encode("utf-8"))
                    digest.update(b"\n")
                result.append({"domain": domain, "recording_id": f"{domain}/{path.stem}",
                               "source_csv": f"{domain}/{path.name}", "class": expected,
                               "start_packet": count - size, "end_packet": count,
                               "content_sha256": digest.hexdigest()})
                buffer.clear()
    if not result:
        raise ValueError(f"No complete windows: {path}")
    return result


def make_catalog(root=DATASET_DIR, size=WINDOW_SIZE):
    if size <= 0:
        raise ValueError("Window size must be positive")
    return [window for domain in DOMAINS for name in RECORDINGS
            for window in recording_windows(root / domain / f"{name}.csv", domain, size)]


def assign_splits(catalog, size=WINDOW_SIZE):
    """Hold out w5/ww5; split b1 temporally with one full-window embargo."""
    grouped = defaultdict(list)
    for row in catalog:
        grouped[row["recording_id"]].append(row)
    membership = {}
    for recording_id, windows in grouped.items():
        windows.sort(key=lambda row: row["start_packet"])
        name = recording_id.rsplit("/", 1)[-1]
        if name == "b1":
            cutoff = int(len(windows) * 0.7)
            if cutoff < 1 or cutoff + 2 > len(windows):
                raise ValueError(f"Too few b1 windows for embargo: {recording_id}")
            for index, window in enumerate(windows):
                membership[window_key(window)] = ("train" if index < cutoff else
                                                   "gap" if index == cutoff else "validation")
        else:
            role = "validation" if name in ("w5", "ww5") else "train"
            for window in windows:
                membership[window_key(window)] = role
    return membership


def verify(catalog, membership, size=WINDOW_SIZE):
    """Reject interval overlap, duplicate payloads, shared recordings and target misuse."""
    keys = [window_key(row) for row in catalog]
    if len(set(keys)) != len(keys) or set(keys) != set(membership):
        raise ValueError("Duplicated or missing window keys")
    by_recording, fingerprints = defaultdict(list), defaultdict(list)
    for row in catalog:
        key = window_key(row)
        if row["domain"] not in DOMAINS or not row["recording_id"].startswith(row["domain"] + "/"):
            raise ValueError(f"Invalid domain or recording: {key}")
        if row["class"] != class_for_recording(row["recording_id"].split("/")[-1]):
            raise ValueError(f"Invalid class: {key}")
        if row["end_packet"] - row["start_packet"] != size or row["start_packet"] < 0:
            raise ValueError(f"Invalid window boundaries: {key}")
        if membership[key] not in {"train", "validation", "gap"}:
            raise ValueError(f"Invalid split: {key}")
        by_recording[row["recording_id"]].append(row)
        fingerprints[row["content_sha256"]].append(key)
    duplicates = [values for values in fingerprints.values() if len(values) > 1]
    if duplicates:
        raise ValueError(f"Duplicated raw packet payload windows: {duplicates[:3]}")
    for recording_id, rows in by_recording.items():
        rows.sort(key=lambda row: row["start_packet"])
        for previous, current in zip(rows, rows[1:]):
            if previous["end_packet"] > current["start_packet"]:
                raise ValueError(f"Overlapping windows: {recording_id}")
        train = [row for row in rows if membership[window_key(row)] == "train"]
        val = [row for row in rows if membership[window_key(row)] == "validation"]
        if train and val:
            if not recording_id.endswith("/b1"):
                raise ValueError(f"Recording shared across train/validation: {recording_id}")
            if min(row["start_packet"] for row in val) - max(row["end_packet"] for row in train) < size:
                raise ValueError(f"Insufficient temporal embargo: {recording_id}")
    transfer_counts = {}
    for name, (sources, targets) in TRANSFERS.items():
        if sources & targets or sources | targets != set(DOMAINS):
            raise ValueError(f"Invalid transfer domains: {name}")
        counts = Counter()
        for row in catalog:
            role = ("target_final_evaluation_only" if row["domain"] in targets else
                    membership[window_key(row)])
            counts[(role, row["class"])] += 1
        for role in ("train", "validation", "target_final_evaluation_only"):
            if any(counts[(role, cls)] == 0 for cls in range(3)):
                raise ValueError(f"Missing class: {name}/{role}")
        transfer_counts[name] = {role: [counts[(role, cls)] for cls in range(3)]
                                 for role in ("train", "validation", "gap", "target_final_evaluation_only")}
    return {"windows": len(catalog), "recordings": len(by_recording),
            "duplicate_payload_windows": len(duplicates), "transfer_class_counts": transfer_counts}


def role_for_window(manifest, transfer, row):
    """The only supported experiment role lookup; target labels stay final-only."""
    if row["domain"] in manifest["transfers"][transfer]["target_domains"]:
        return "target_final_evaluation_only"
    if row["domain"] not in manifest["transfers"][transfer]["source_domains"]:
        raise ValueError("Unrecognized domain")
    return manifest["source_validation_membership"][window_key(row)]


def load_window(row):
    """Materialize one 52 x 400 raw amplitude array using the existing loader.

    No PNG transformations are assumed. Cache writes, if needed, go to ignored
    data/processed/ and never to data/raw/.
    """
    if row["end_packet"] - row["start_packet"] != WINDOW_SIZE or row["start_packet"] % WINDOW_SIZE:
        raise ValueError("Window is not aligned to the raw split manifest")
    dataset = WallhackDataset(row["source_csv"], window_size=WINDOW_SIZE, stride=WINDOW_SIZE)
    array, label = dataset[row["start_packet"] // WINDOW_SIZE]
    if label != row["class"]:
        raise ValueError("Materialized label differs from manifest")
    return array, label


def validate_manifest(manifest):
    """Validate persisted roles against the fixed source/target protocol."""
    if manifest["window_size"] != WINDOW_SIZE or manifest["stride"] != WINDOW_SIZE:
        raise ValueError("Unsupported window configuration")
    expected = {name: {"source_domains": sorted(source), "target_domains": sorted(target),
                       "target_role": "final_evaluation_only"}
                for name, (source, target) in TRANSFERS.items()}
    if manifest["transfers"] != expected:
        raise ValueError("Target domains or roles changed")
    catalog = manifest["windows"]
    membership = manifest["source_validation_membership"]
    if membership != assign_splits(catalog):
        raise ValueError("Source split membership changed")
    result = verify(catalog, membership)
    for name in TRANSFERS:
        for row in catalog:
            role = role_for_window(manifest, name, row)
            if row["domain"] in expected[name]["target_domains"] and role != "target_final_evaluation_only":
                raise ValueError("Target row used before final evaluation")
    return result


def generate(root=DATASET_DIR, size=WINDOW_SIZE):
    catalog = make_catalog(root, size)
    membership = assign_splits(catalog, size)
    result = verify(catalog, membership, size)
    return {"schema_version": 1, "dataset": "Wallhack1.8k local raw CSV release",
            "window_size": size, "stride": size, "seed": SEED,
            "packet_interval": "zero-based half-open", "source_validation_membership": membership,
            "transfers": {name: {"source_domains": sorted(source), "target_domains": sorted(target),
                                 "target_role": "final_evaluation_only"}
                          for name, (source, target) in TRANSFERS.items()},
            "windows": catalog, "verification": result}


def write_manifest(path, root=DATASET_DIR):
    manifest = generate(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest["verification"]
