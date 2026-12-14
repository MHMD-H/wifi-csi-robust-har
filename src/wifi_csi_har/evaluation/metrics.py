"""Three-class metrics with fixed label order, including absent predictions."""

import numpy as np


def classification_metrics(y_true, y_pred, *, num_classes=3) -> dict:
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != prediction.shape or truth.ndim != 1 or truth.size == 0:
        raise ValueError("Expected nonempty matched 1D labels")
    if np.any((truth < 0) | (truth >= num_classes) | (prediction < 0) | (prediction >= num_classes)):
        raise ValueError("Class outside fixed label order")
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (truth, prediction), 1)
    support = confusion.sum(axis=1)
    if np.any(support == 0):
        raise ValueError("Every class needs support for balanced accuracy and macro-F1")
    predicted = confusion.sum(axis=0)
    recall = np.diag(confusion) / support
    precision = np.divide(np.diag(confusion), predicted, out=np.zeros(num_classes),
                          where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(num_classes), where=(precision + recall) > 0)
    return {"accuracy": float(np.trace(confusion) / truth.size),
            "macro_f1": float(np.mean(f1)), "balanced_accuracy": float(np.mean(recall)),
            "per_class_recall": {str(i): float(recall[i]) for i in range(num_classes)},
            "per_class_f1": {str(i): float(f1[i]) for i in range(num_classes)},
            "support": {str(i): int(support[i]) for i in range(num_classes)},
            "confusion_matrix": confusion.tolist(),
            "confusion_labels": list(range(num_classes))}
