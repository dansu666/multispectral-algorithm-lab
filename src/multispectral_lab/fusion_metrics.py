"""Reference-free metrics for infrared-visible fusion experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np


def entropy(image: np.ndarray) -> float:
    hist = np.histogram(image, bins=256, range=(0.0, 1.0))[0].astype(np.float64)
    prob = hist / max(hist.sum(), 1.0)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    joint = np.histogram2d(a.ravel(), b.ravel(), bins=64, range=((0, 1), (0, 1)))[0]
    joint /= max(joint.sum(), 1.0)
    pa, pb = joint.sum(axis=1), joint.sum(axis=0)
    expected = pa[:, None] * pb[None, :]
    mask = joint > 0
    return float((joint[mask] * np.log2(joint[mask] / (expected[mask] + 1e-12))).sum())


def spatial_frequency(image: np.ndarray) -> float:
    row = np.diff(image, axis=0)
    col = np.diff(image, axis=1)
    return float(np.sqrt(np.mean(row * row) + np.mean(col * col)))


def average_gradient(image: np.ndarray) -> float:
    gy, gx = np.gradient(image)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def _edge_correlation(source: np.ndarray, fused: np.ndarray) -> float:
    def magnitude(x: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(x)
        return np.sqrt(gx * gx + gy * gy).ravel()

    x, y = magnitude(source), magnitude(fused)
    if x.std() < 1e-8 or y.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_fusion(infrared: np.ndarray, visible: np.ndarray, fused: np.ndarray) -> Dict[str, float]:
    mi_ir = mutual_information(infrared, fused)
    mi_vi = mutual_information(visible, fused)
    return {
        "entropy": entropy(fused),
        "spatial_frequency": spatial_frequency(fused),
        "average_gradient": average_gradient(fused),
        "mutual_information_sum": mi_ir + mi_vi,
        "edge_correlation_mean": 0.5
        * (_edge_correlation(infrared, fused) + _edge_correlation(visible, fused)),
    }
