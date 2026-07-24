from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multispectral_lab.fusion_metrics import evaluate_fusion
from multispectral_lab.paper_model import DIDFuseDecoder, DIDFuseEncoder, local_l1_fusion
from multispectral_lab.real_data import degrade_pair
from multispectral_lab.real_experiment import _detail_compensation


class RealFusionPipelineTests(unittest.TestCase):
    def test_model_preserves_spatial_shape(self):
        encoder, decoder = DIDFuseEncoder().eval(), DIDFuseDecoder().eval()
        x = torch.rand(1, 1, 32, 48)
        with torch.no_grad():
            output = decoder(*encoder(x))
        self.assertEqual(output.shape, x.shape)
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_l1_fusion_is_finite(self):
        a, b = torch.zeros(1, 4, 8, 8), torch.ones(1, 4, 8, 8)
        fused = local_l1_fusion(a, b)
        self.assertTrue(bool(torch.isfinite(fused).all()))
        self.assertGreater(float(fused.mean()), 0.99)

    def test_degradation_and_metrics_contract(self):
        infrared = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
        visible = np.flipud(infrared).copy()
        _, dark = degrade_pair(infrared, visible, "low_light_visible")
        self.assertLess(float(dark.mean()), float(visible.mean()))
        metrics = evaluate_fusion(infrared, visible, (infrared + visible) / 2)
        self.assertEqual(
            set(metrics),
            {
                "entropy",
                "spatial_frequency",
                "average_gradient",
                "mutual_information_sum",
                "edge_correlation_mean",
            },
        )
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))

    def test_detail_compensation_stays_in_range(self):
        infrared = np.zeros((8, 8), dtype=np.float32)
        visible = np.eye(8, dtype=np.float32)
        fused = _detail_compensation((infrared + visible) / 2, infrared, visible)
        self.assertEqual(fused.shape, infrared.shape)
        self.assertGreaterEqual(float(fused.min()), 0.0)
        self.assertLessEqual(float(fused.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
