"""Matched model capacity and dual-view shape checks for the comparison plan."""

import unittest

import numpy as np
import torch

from scripts.run_phase5_comparison import select_view
from src.wifi_csi_har.models.baseline import OriginalViewCNN
from src.wifi_csi_har.models.dual_view import CSIConvNet
from src.wifi_csi_har.training.augmentation import shift_and_noise


class Phase5Tests(unittest.TestCase):
    def test_original_model_matches_phase4_architecture(self):
        baseline = OriginalViewCNN().eval()
        matched = CSIConvNet(1, 1).eval()
        matched.load_state_dict(baseline.state_dict())
        self.assertEqual(sum(p.numel() for p in baseline.parameters()),
                         sum(p.numel() for p in matched.parameters()))
        with torch.inference_mode():
            a = torch.randn(2, 1, 52, 400)
            torch.testing.assert_close(baseline(a), matched(a), rtol=0, atol=0)

    def test_fusion_uses_two_unmodified_channels(self):
        original = np.ones((2, 1, 52, 400), dtype=np.float32)
        median = np.full_like(original, 2)
        rolling = np.full_like(original, 3)
        arrays = {"original": original, "median": median, "rolling": rolling}
        fused = select_view(arrays, "fusion_median")
        self.assertEqual(fused.shape, (2, 2, 52, 400))
        np.testing.assert_array_equal(fused[:, 0], original[:, 0])
        np.testing.assert_array_equal(fused[:, 1], median[:, 0])
        np.testing.assert_array_equal(select_view(arrays, "fusion_rolling")[:, 1], rolling[:, 0])

    def test_augmentation_zero_parameters_is_identity(self):
        batch = torch.arange(400, dtype=torch.float32)[None, None, None, :].expand(2, 1, 52, 400)
        torch.testing.assert_close(shift_and_noise(batch, max_shift=0, noise_std=0), batch)


if __name__ == "__main__":
    unittest.main()
