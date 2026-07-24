"""Pair discovery and preprocessing for real infrared-visible datasets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def _natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def discover_flat_pairs(root: Path) -> Iterator[Tuple[str, Path, Path]]:
    """Discover DIDFuse-style flat pairs named IR1/VIS1, IR2/VIS2, ..."""
    files = [p for p in root.iterdir() if p.is_file()]
    ir_files = sorted([p for p in files if p.stem.upper().startswith("IR")], key=_natural_key)
    for infrared in ir_files:
        suffix = infrared.stem[2:]
        candidates = [p for p in files if p.stem.upper() == f"VIS{suffix}".upper()]
        if len(candidates) != 1:
            raise ValueError(f"Expected one visible pair for {infrared.name}, found {len(candidates)}")
        yield suffix, infrared, candidates[0]


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def aligned_pair(infrared_path: Path, visible_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    infrared, visible = read_gray(infrared_path), read_gray(visible_path)
    if infrared.shape != visible.shape:
        visible_u8 = np.round(np.clip(visible, 0, 1) * 255).astype(np.uint8)
        visible = np.asarray(
            Image.fromarray(visible_u8).resize(
                (infrared.shape[1], infrared.shape[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
    return infrared, visible


def as_tensor(image: np.ndarray, device: torch.device) -> Tensor:
    return torch.from_numpy(image[None, None]).to(device=device, dtype=torch.float32)


def degrade_pair(
    infrared: np.ndarray, visible: np.ndarray, condition: str, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    if condition == "clean":
        return infrared, visible
    if condition == "low_light_visible":
        return infrared, np.clip(visible * 0.25, 0.0, 1.0)
    if condition == "noisy_infrared":
        rng = np.random.RandomState(seed)
        noisy = np.clip(infrared + rng.normal(0.0, 0.08, infrared.shape), 0.0, 1.0)
        return noisy.astype(np.float32), visible
    raise ValueError(f"Unknown condition: {condition}")
