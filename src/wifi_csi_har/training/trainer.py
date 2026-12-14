"""Seeded source training and source-validation checkpoint selection."""

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..evaluation.metrics import classification_metrics
from ..models.baseline import OriginalViewCNN


def seed_everything(seed: int, threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def predict(model: nn.Module, x: np.ndarray, *, batch_size: int, device: str) -> tuple[np.ndarray, float]:
    """Model-only batched inference time, excluding raw CSV I/O and preprocessing."""
    model.eval()
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in torch.from_numpy(x).split(batch_size):
            predictions.append(model(batch.to(device)).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions), time.perf_counter() - started


def train_source(train_x: np.ndarray, train_y: np.ndarray,
                 val_x: np.ndarray, val_y: np.ndarray, config: dict,
                 *, model_factory=None, augmentation=None):
    channels = config.get("input_channels", 1)
    if train_x.shape[1:] != (channels, 52, 400) or val_x.shape[1:] != (channels, 52, 400):
        raise ValueError(f"Training requires [{channels},52,400] windows")
    if not np.isfinite(train_x).all() or not np.isfinite(val_x).all():
        raise ValueError("Nonfinite training or validation feature")
    if set(train_y.tolist()) != {0, 1, 2} or set(val_y.tolist()) != {0, 1, 2}:
        raise ValueError("Source train/validation must contain all three classes")
    seed_everything(config["seed"], config["torch_threads"])
    device = config["device"]
    model = (model_factory() if model_factory is not None else OriginalViewCNN()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(config["seed"])
    batches = DataLoader(TensorDataset(torch.from_numpy(train_x),
                                       torch.from_numpy(train_y)),
                         batch_size=config["batch_size"], shuffle=True,
                         generator=generator, num_workers=0)
    history = []
    best_state, best_epoch, best_score = None, None, (-1.0, float("-inf"))
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        for features, labels in batches:
            features, labels = features.to(device), labels.to(device)
            if augmentation is not None:
                features = augmentation(features)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
        model.eval()
        predictions = []
        val_loss = 0.0
        with torch.inference_mode():
            for features, labels in DataLoader(TensorDataset(torch.from_numpy(val_x),
                                                              torch.from_numpy(val_y)),
                                               batch_size=config["batch_size"]):
                logits = model(features.to(device))
                val_loss += criterion(logits, labels.to(device)).item() * len(labels)
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        val_loss /= len(val_y)
        metrics = classification_metrics(val_y, np.asarray(predictions))
        score = (metrics["macro_f1"], -val_loss)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        history.append({"epoch": epoch, "train_loss": running_loss / len(train_y),
                        "source_validation_loss": val_loss,
                        "source_validation_macro_f1": metrics["macro_f1"],
                        "source_validation_accuracy": metrics["accuracy"],
                        "epoch_seconds": time.perf_counter() - epoch_start})
        if config.get("verbose", True):
            print(f"epoch={epoch} loss={history[-1]['train_loss']:.4f} "
                  f"source_val_macro_f1={metrics['macro_f1']:.4f} "
                  f"source_val_loss={val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "selection": "max source val macro-F1, "
                    "tie-break min source val loss", "history": history,
                    "training_seconds": time.perf_counter() - started,
                    "parameters": sum(p.numel() for p in model.parameters())}
