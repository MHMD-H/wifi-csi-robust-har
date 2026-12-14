"""Local inputs for the Phase 7 presentation."""
import base64
import csv
import hashlib
import io
import json
import re
import struct
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.wifi_csi_har.data.loading import resolve_data_path
from src.wifi_csi_har.data.splits import recording_windows, role_for_window, window_key
from src.wifi_csi_har.models.baseline import OriginalViewCNN
from src.wifi_csi_har.preprocessing.csi_images import RawWindowReader
from src.wifi_csi_har.preprocessing.normalization import SourceNormalizer

ROOT = Path(__file__).resolve().parents[1]
WIMANS = ROOT / "data/wimans"
CONFIG = "configs/phase4_baseline_los_to_nlos.json"
CLASSES = ("No presence", "Walking", "Walking + arm waving")
EXAMPLES = {
    "los": ("LOS/BQ/w5", "LOS · source validation"),
    "nlos": ("NLOS/BQ/b1", "NLOS · held-out error case"),
}


class Wallhack:
    @cached_property
    def run(self):
        config_bytes = (ROOT / CONFIG).read_bytes()
        config = json.loads(config_bytes)
        manifest_bytes = (ROOT / config["split_manifest"]).read_bytes()
        run_dir = ROOT / config["output_dir"]
        checkpoint = torch.load(run_dir / "source_selected.pt", map_location="cpu",
                                weights_only=True)
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for key, payload in (("config_sha256", config_bytes),
                             ("manifest_sha256", manifest_bytes)):
            if checkpoint[key] != hashlib.sha256(payload).hexdigest():
                raise ValueError(f"Checkpoint provenance mismatch: {key}")
        if (checkpoint["view"] != config["view"] or config["view"] != "original"
                or checkpoint["transfer"] != config["transfer"]
                or config["model"] != "OriginalViewCNN"
                or config["num_classes"] != len(CLASSES)
                or metrics["config_sha256"] != checkpoint["config_sha256"]
                or metrics["split_manifest_sha256"] != checkpoint["manifest_sha256"]
                or metrics["normalizer"] != checkpoint["normalizer"]
                or metrics["checkpoint_selection"]["best_epoch"] != checkpoint["selected_epoch"]):
            raise ValueError("Baseline checkpoint, configuration and metrics do not match")
        torch.set_num_threads(config["torch_threads"])
        model = OriginalViewCNN()
        model.load_state_dict(checkpoint["state_dict"])
        return config, json.loads(manifest_bytes), model.eval(), checkpoint, metrics

    @lru_cache(maxsize=2)
    def replay(self, example):
        config, manifest, model, checkpoint, _ = self.run
        recording, title = EXAMPLES[example]
        csv_path = resolve_data_path(recording + ".csv")
        actual = {window_key(row): row for row in recording_windows(csv_path, recording.rsplit("/", 1)[0])}
        rows = [row for row in manifest["windows"] if row["recording_id"] == recording]
        rows.sort(key=lambda row: row["start_packet"])
        if not rows or any(actual.get(window_key(row)) != row for row in rows):
            raise ValueError("Raw packet payloads or labels differ from the saved manifest")
        normalizer = SourceNormalizer(**checkpoint["normalizer"])
        reader = RawWindowReader()
        images = np.stack([normalizer.transform(reader(row)) for row in rows])
        with torch.inference_mode():
            scores = model(torch.from_numpy(images[:, None])).softmax(dim=1).tolist()
        timeline = []
        for row, values, image in zip(rows, scores, images):
            predicted = max(range(len(CLASSES)), key=values.__getitem__)
            timeline.append({
                "start": row["start_packet"], "end": row["end_packet"],
                "truth": row["class"], "predicted": predicted, "scores": values,
                "role": role_for_window(manifest, config["transfer"], row),
                "image": to_png(image),
            })
        return {"title": title, "recording": recording, "source_csv": csv_path.name,
                "classes": CLASSES, "timeline": timeline}

    def results(self):
        config, _, _, checkpoint, metrics = self.run
        phase5_path = ROOT / "outputs/phase5_comparison_v1/summary.csv"
        comparison = []
        if phase5_path.is_file():
            with phase5_path.open(newline="", encoding="utf-8") as stream:
                comparison = [row for row in csv.DictReader(stream)
                              if row["transfer"] == "LOS_to_NLOS"]
        return {"run": config["output_dir"], "config": CONFIG,
                "manifest": config["split_manifest"], "epoch": checkpoint["selected_epoch"],
                "seed": config["seed"], "counts": metrics["counts"],
                "source": metrics["source_validation"], "target": metrics["target_final"],
                "comparison": comparison}


def to_png(image):
    # Use the same scale across all windows. The input tensor itself is untouched.
    scaled = np.rint(np.clip((image + 3) / 6, 0, 1) * 255).astype(np.uint8)
    with io.BytesIO() as buffer:
        Image.fromarray(scaled[::-1]).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def mp4_duration(path):
    """Read the ISO BMFF movie duration and check that media boxes fit the file."""
    payload = path.read_bytes()

    def boxes(start, end):
        while start < end:
            size, tag = struct.unpack_from(">I4s", payload, start)
            header = 8
            if size == 1:
                size = struct.unpack_from(">Q", payload, start + header)[0]
                header = 16
            if size == 0:
                size = end - start
            if size < header or start + size > end:
                raise ValueError("Malformed MP4 box")
            yield tag, (start + header, start + size)
            start += size

    top = dict(boxes(0, len(payload)))
    if not {b"ftyp", b"moov", b"mdat"} <= top.keys():
        raise ValueError("Missing MP4 media or metadata")
    header_start, header_end = dict(boxes(*top[b"moov"]))[b"mvhd"]
    version = payload[header_start]
    if version not in (0, 1):
        raise ValueError("Unsupported MP4 version")
    size = 32 if version else 20
    if header_end - header_start < size:
        raise ValueError("Truncated MP4 movie header")
    offset = header_start + (20 if version else 12)
    timescale, duration = struct.unpack_from(">IQ" if version else ">II", payload, offset)
    if timescale == 0 or duration == 0:
        raise ValueError("Invalid MP4 timescale or duration")
    return duration / timescale


def wimans_samples(root=WIMANS):
    if not (root / "annotation.csv").is_file():
        return {"samples": [], "issues": ["Missing data/wimans/annotation.csv."]}
    samples, issues = [], []
    with (root / "annotation.csv").open(newline="", encoding="utf-8-sig") as stream:
        annotations = list(csv.DictReader(stream))
    ids = {path.stem for directory, suffix in (("video", ".mp4"), ("wifi_csi/amp", ".npy"))
           for path in (root / directory).glob(f"*{suffix}")
           if re.fullmatch(r"act_\d+_\d+", path.stem)}
    if len(ids) > 8:
        return {"samples": [], "issues": ["Place only a small presentation subset in data/wimans."]}
    for sample_id in sorted(ids, key=lambda item: tuple(map(int, item.split("_")[1:]))):
        try:
            labels = [row for row in annotations if row.get("label") == sample_id]
            if len(labels) != 1:
                raise ValueError("Expected exactly one matching annotation")
            label = labels[0]
            activities = [label.get(f"user_{i}_activity", "") for i in range(1, 7)]
            activities = [value for value in activities if value]
            if len(activities) != int(label["number_of_users"]):
                raise ValueError("Annotation activity count differs from user count")
            video = root / "video" / f"{sample_id}.mp4"
            duration = mp4_duration(video)
            amplitude = np.load(root / "wifi_csi/amp" / f"{sample_id}.npy", allow_pickle=False)
            if (amplitude.ndim != 4 or amplitude.shape[1:] != (3, 3, 30)
                    or not 1 <= len(amplitude) <= 3000
                    or amplitude.dtype.kind not in "fiu" or not np.isfinite(amplitude).all()
                    or np.any(amplitude < 0) or not 2.7 <= duration <= 3.3):
                raise ValueError("Unexpected CSI amplitude or clip timing")
            means = amplitude.mean(axis=(1, 2, 3), dtype=np.float64)
            bins = np.array_split(means, min(len(means), 180))
            # Project ordered packet groups onto the clip duration for illustration.
            elapsed = 0
            points = []
            for values in bins:
                points.append({"time": (elapsed + len(values) / 2) * duration / len(means),
                               "amplitude": float(values.mean())})
                elapsed += len(values)
            samples.append({"id": sample_id, "environment": label["environment"],
                            "activities": activities, "band": label["wifi_band"],
                            "duration": duration, "shape": amplitude.shape, "points": points,
                            "video": f"/demo-api/video/{sample_id}.mp4"})
        except (OSError, ValueError, KeyError, struct.error, EOFError) as exc:
            issues.append(f"{sample_id}: {exc}")
    if not ids:
        issues.append("No local MP4/NPY pairs under data/wimans.")
    return {"samples": samples, "issues": issues}
