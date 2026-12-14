"""Fixed-class evaluation, including a class the model never predicts."""

import unittest

import numpy as np
import torch

from src.wifi_csi_har.evaluation.metrics import classification_metrics
from src.wifi_csi_har.models.baseline import OriginalViewCNN


class BaselineTests(unittest.TestCase):
    def test_absent_predicted_class_is_counted_as_zero_recall(self):
        result = classification_metrics([0, 1, 2, 2], [0, 0, 1, 1])
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [1, 0, 0], [0, 2, 0]])
        self.assertAlmostEqual(result["accuracy"], 0.25)
        self.assertAlmostEqual(result["balanced_accuracy"], 1 / 3)
        self.assertEqual(result["per_class_recall"]["2"], 0.0)
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)

    def test_model_output_shape_and_finite_logits(self):
        model = OriginalViewCNN().eval()
        with torch.inference_mode():
            output = model(torch.zeros((2, 1, 52, 400)))
        self.assertEqual(tuple(output.shape), (2, 3))
        self.assertTrue(np.isfinite(output.numpy()).all())


if __name__ == "__main__":
    unittest.main()
