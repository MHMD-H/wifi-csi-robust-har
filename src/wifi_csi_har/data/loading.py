"""Load Wallhack1.8k raw recordings or the supplied amplitude images.

Raw recordings are stored under data/raw/wallhack1.8k/<scenario>/<antenna>/.
The .npy caches contain complex CSI for the 52 selected L-LTF subcarriers.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "wallhack1.8k"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "wallhack1.8k"
SCENARIOS = ("LOS", "NLOS")
ANTENNAS = ("BQ", "PIFA")
SPLITS = ("train", "validation", "test")
RECORDINGS = ("b1", *(f"w{i}" for i in range(1, 6)), *(f"ww{i}" for i in range(1, 6)))
SUBCARRIER_INDICES = np.array([*range(6, 32), *range(33, 59)], dtype=np.intp)
CSI_SUBCARRIERS = len(SUBCARRIER_INDICES)


def domain_dir(scenario: str, antenna: str) -> Path:
    """Return one of the four dataset domains."""
    if scenario not in SCENARIOS or antenna not in ANTENNAS:
        raise ValueError(f"Use scenario in {SCENARIOS} and antenna in {ANTENNAS}")
    return DATASET_DIR / scenario / antenna


def list_recordings(scenario: str, antenna: str) -> list[Path]:
    """List the 11 labeled raw CSV recordings in a domain."""
    folder = domain_dir(scenario, antenna)
    paths = [folder / f"{name}.csv" for name in RECORDINGS]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing recordings in {folder}: {', '.join(missing)}")
    return paths


def resolve_data_path(data_path: str | Path) -> Path:
    """Resolve a recording path without relying on the working directory."""
    path = Path(data_path)
    if not path.is_absolute():
        parts = path.parts
        for prefix in (
            ("data", "raw", "wallhack1.8k"),
            ("raw", "wallhack1.8k"),
            ("wallhack1.8k",),
        ):
            if parts[:len(prefix)] == prefix:
                parts = parts[len(prefix):]
                break
        if len(parts) != 3:
            raise ValueError("Pass scenario/antenna/recording, e.g. 'LOS/BQ/w1.csv'")
        path = DATASET_DIR.joinpath(*parts)

    resolved = path.resolve()
    if not resolved.is_relative_to(DATASET_DIR.resolve()):
        raise ValueError("Recordings must be inside data/raw/wallhack1.8k")
    relative = resolved.relative_to(DATASET_DIR.resolve())
    if len(relative.parts) != 3 or relative.parts[0] not in SCENARIOS or relative.parts[1] not in ANTENNAS or relative.suffix.lower() != ".csv":
        raise ValueError("Pass a raw CSV under LOS|NLOS / BQ|PIFA")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


class WallhackDataset(Dataset):
    """Windows of 52-subcarrier CSI amplitudes from one raw CSV recording.

    ``opt.ws`` is accepted for compatibility with the original dataloader.
    Each item is ``(image[1, 52, window_size], class_label)``.
    """

    def __init__(self, dataPath: str | Path, opt=None, *, window_size: int = 400, stride: int = 1):
        self.dataPath = resolve_data_path(dataPath)
        self.dataFolder = self.dataPath.parent
        self.fileName = self.dataPath.stem
        self.imagePath = self.dataFolder / "spectrograms"
        self.windowSize = opt.ws if opt is not None else window_size
        if self.windowSize < 1 or stride < 1:
            raise ValueError("window_size and stride must be positive")
        self.stride = stride

        frame = pd.read_csv(self.dataPath, usecols=["data", "class"])
        self.c = frame["class"].to_numpy(dtype=np.int64)
        if len(frame) < self.windowSize:
            raise ValueError(f"{self.dataPath} has fewer than {self.windowSize} packets")

        relative = self.dataPath.relative_to(DATASET_DIR)
        cache_path = (CACHE_DIR / relative).with_suffix(".npy")
        if cache_path.is_file() and cache_path.stat().st_mtime >= self.dataPath.stat().st_mtime:
            cached = np.load(cache_path, mmap_mode="r")
            csi_complex = cached if cached.shape == (len(frame), CSI_SUBCARRIERS) and np.issubdtype(cached.dtype, np.complexfloating) else None
        else:
            csi_complex = None

        if csi_complex is None:
            csi_complex = np.empty((len(frame), CSI_SUBCARRIERS), dtype=np.complex64)
            real_indices = 2 * SUBCARRIER_INDICES + 1
            imag_indices = 2 * SUBCARRIER_INDICES
            for row_index, raw in enumerate(tqdm(frame["data"], desc=self.fileName)):
                if not isinstance(raw, str):
                    raise ValueError(f"Missing CSI data in {self.dataPath}, row {row_index}")
                samples = np.fromstring(raw.strip("[]"), sep=",", dtype=np.int16)
                if samples.size <= real_indices[-1]:
                    raise ValueError(f"Incomplete CSI data in {self.dataPath}, row {row_index}")
                csi_complex[row_index] = samples[real_indices] + 1j * samples[imag_indices]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, csi_complex)

        self.features = np.abs(csi_complex).astype(np.float32)
        self.dataSize = (len(self.features) - self.windowSize) // self.stride + 1

    def __len__(self):
        return self.dataSize

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        window = self.features[start:start + self.windowSize].T[np.newaxis, :, :]
        label = int(self.c[start + self.windowSize // 2])
        return window, label


class WallhackSpectrogramDataset(Dataset):
    """Supplied PNG images with their domain-specific split labels."""

    def __init__(self, scenario: str, antenna: str, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.scenario = scenario
        self.antenna = antenna
        self.split = split
        self.imagePath = domain_dir(scenario, antenna) / "spectrograms"
        labels_path = self.imagePath / f"{split}Labels.csv"
        if not labels_path.is_file():
            raise FileNotFoundError(labels_path)
        labels = pd.read_csv(labels_path, header=None, names=["image_id", "class", "room"])
        self.labels = [tuple(map(int, row)) for row in labels.itertuples(index=False, name=None)]
        missing = [image_id for image_id, _, _ in self.labels if not (self.imagePath / f"{image_id}.png").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing PNG images in {self.imagePath}: {missing[:10]}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image_id, label, _room = self.labels[index]
        with Image.open(self.imagePath / f"{image_id}.png") as image:
            pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        if pixels.shape != (52, 400):
            raise ValueError(f"Unexpected spectrogram shape for {image_id}.png: {pixels.shape}")
        return pixels[np.newaxis, :, :], label
