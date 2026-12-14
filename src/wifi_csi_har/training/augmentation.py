"""Fixed source-training-only temporal shift and normalized Gaussian noise."""

import torch
from torch.nn import functional as F


def shift_and_noise(batch: torch.Tensor, *, max_shift: int = 10, noise_std: float = 0.02):
    if batch.ndim != 4 or batch.shape[2:] != (52, 400) or max_shift < 0 or noise_std < 0:
        raise ValueError("Invalid augmentation input or parameters")
    offsets = torch.randint(-max_shift, max_shift + 1, (len(batch),), device=batch.device)
    shifted = []
    for sample, amount in zip(batch, offsets.tolist()):
        if amount > 0:
            shifted.append(F.pad(sample, (amount, 0), mode="replicate")[..., :400])
        elif amount < 0:
            shifted.append(F.pad(sample, (0, -amount), mode="replicate")[..., -amount:])
        else:
            shifted.append(sample)
    return torch.stack(shifted) + torch.randn_like(batch) * noise_std
