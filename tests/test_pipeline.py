from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multispectral_lab.data import SyntheticMultispectralDataset
from multispectral_lab.models import GatedFusionNet, SingleModalityNet


class DatasetTests(unittest.TestCase):
    def test_shapes_ranges_and_determinism(self) -> None:
        dataset = SyntheticMultispectralDataset(samples=12, size=24, seed=3)
        rgb, thermal, label = dataset[4]
        rgb_again, thermal_again, label_again = dataset[4]
        self.assertEqual(rgb.shape, (3, 24, 24))
        self.assertEqual(thermal.shape, (1, 24, 24))
        self.assertTrue(torch.equal(rgb, rgb_again))
        self.assertTrue(torch.equal(thermal, thermal_again))
        self.assertEqual(label, label_again)
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(thermal.max()), 1.0)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rgb = torch.rand(5, 3, 32, 32)
        self.thermal = torch.rand(5, 1, 32, 32)

    def test_all_baselines_have_expected_output(self) -> None:
        for model in (SingleModalityNet("rgb"), SingleModalityNet("thermal"), GatedFusionNet()):
            self.assertEqual(model(self.rgb, self.thermal).shape, (5, 3))

    def test_gate_is_a_probability_distribution(self) -> None:
        model = GatedFusionNet().eval()
        weights = model.modality_weights(self.rgb, self.thermal)
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(5), atol=1e-6))
        self.assertTrue(bool(torch.all(weights >= 0)))


if __name__ == "__main__":
    unittest.main()
