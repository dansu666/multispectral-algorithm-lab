from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticMultispectralDataset(Dataset):
    """Deterministic paired RGB/thermal toy data for pipeline verification.

    Labels: 0=normal, 1=visible surface defect, 2=thermal anomaly.
    The two abnormal classes intentionally emphasize different modalities.
    """

    def __init__(self, samples: int = 480, size: int = 32, seed: int = 7):
        if samples < 3:
            raise ValueError("samples must be at least 3")
        if size < 16:
            raise ValueError("size must be at least 16")
        self.samples = samples
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        label = index % 3
        rng = np.random.default_rng(self.seed + index * 7919)
        h = w = self.size

        rgb = rng.normal(0.25, 0.035, (3, h, w)).astype(np.float32)
        thermal = rng.normal(0.25, 0.035, (1, h, w)).astype(np.float32)

        # Low-frequency acquisition variation shared across modalities.
        vertical = np.linspace(-0.025, 0.025, h, dtype=np.float32)[:, None]
        rgb += vertical
        thermal += vertical

        cy = int(rng.integers(h // 4, 3 * h // 4))
        cx = int(rng.integers(w // 4, 3 * w // 4))
        yy, xx = np.mgrid[:h, :w]

        if label == 1:
            # Thin high-contrast scratch: strong in RGB, weak in thermal.
            slope = rng.uniform(-0.7, 0.7)
            distance = np.abs(yy - cy - slope * (xx - cx)) / math.sqrt(1 + slope**2)
            scratch = np.exp(-(distance**2) / 1.3).astype(np.float32)
            rgb[0] += 0.58 * scratch
            rgb[1] += 0.28 * scratch
            thermal[0] += 0.035 * scratch
        elif label == 2:
            # Local hot spot: strong in thermal, deliberately subtle in RGB.
            sigma = rng.uniform(2.8, 4.4)
            spot = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)).astype(np.float32)
            thermal[0] += 0.72 * spot
            rgb += 0.018 * spot[None, :, :]

        rgb = np.clip(rgb, 0.0, 1.0)
        thermal = np.clip(thermal, 0.0, 1.0)
        return torch.from_numpy(rgb), torch.from_numpy(thermal), label
