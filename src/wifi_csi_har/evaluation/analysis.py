"""Static final-evaluation confusion-matrix figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    counts = np.asarray(matrix, dtype=np.int64)
    if counts.shape != (3, 3):
        raise ValueError("Expected a fixed three-class confusion matrix")
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    image = ax.imshow(counts, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(xticks=range(3), yticks=range(3), xlabel="Predicted class", ylabel="True class",
           title="Held-out target domain; final evaluation")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center",
                    color="white" if counts[i, j] > counts.max() * 0.5 else "black")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
