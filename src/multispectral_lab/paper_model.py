"""Clean-room PyTorch reimplementation of the DIDFuse inference architecture.

The module layout intentionally matches the public IJCAI 2020 checkpoint keys.
Architecture reference: Zhao et al., "DIDFuse: Deep Image Decomposition for
Infrared and Visible Image Fusion", IJCAI 2020.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


CHANNELS = 64


class _Cov1(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(1, CHANNELS, 3),
            nn.BatchNorm2d(CHANNELS),
            nn.PReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov1(x)


class _Cov2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov2 = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.PReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov2(x)


class _Cov3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov3 = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov3(x)


class _Cov4(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov4 = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov4(x)


class _Cov5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov5 = nn.Sequential(
            nn.Conv2d(CHANNELS * 2, CHANNELS, 3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.PReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov5(x)


class _Cov6(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov6 = nn.Sequential(
            nn.Conv2d(CHANNELS * 2, CHANNELS, 3, padding=1),
            nn.BatchNorm2d(CHANNELS),
            nn.PReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov6(x)


class _Cov7(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov7 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(CHANNELS * 2, 1, 3),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.cov7(x)


class DIDFuseEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov1, self.cov2 = _Cov1(), _Cov2()
        self.cov3, self.cov4 = _Cov3(), _Cov4()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        shallow = self.cov1(x)
        shared = self.cov2(shallow)
        background = self.cov3(shared)
        detail = self.cov4(shared)
        return shallow, shared, background, detail


class DIDFuseDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cov5, self.cov6, self.cov7 = _Cov5(), _Cov6(), _Cov7()

    def forward(
        self, shallow: Tensor, shared: Tensor, background: Tensor, detail: Tensor
    ) -> Tensor:
        x = self.cov5(torch.cat([background, detail], dim=1))
        x = self.cov6(torch.cat([x, shared], dim=1))
        return self.cov7(torch.cat([x, shallow], dim=1))


def _checkpoint_state(path: Path) -> Dict[str, Tensor]:
    payload = torch.load(str(path), map_location="cpu")
    if isinstance(payload, dict) and "weight" in payload:
        payload = payload["weight"]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return payload


def load_paper_checkpoint(
    encoder_path: Path, decoder_path: Path, device: torch.device
) -> Tuple[DIDFuseEncoder, DIDFuseDecoder]:
    encoder, decoder = DIDFuseEncoder(), DIDFuseDecoder()
    encoder.load_state_dict(_checkpoint_state(encoder_path), strict=True)
    decoder.load_state_dict(_checkpoint_state(decoder_path), strict=True)
    encoder.to(device).eval()
    decoder.to(device).eval()
    return encoder, decoder


def local_l1_fusion(a: Tensor, b: Tensor, radius: int = 1) -> Tensor:
    """Fuse features using local L1 activity as an adaptive confidence map."""
    kernel_size = 2 * radius + 1
    activity_a = F.avg_pool2d(a.abs(), kernel_size, stride=1, padding=radius)
    activity_b = F.avg_pool2d(b.abs(), kernel_size, stride=1, padding=radius)
    weight_a = activity_a / (activity_a + activity_b + 1e-8)
    return weight_a * a + (1.0 - weight_a) * b


@torch.no_grad()
def fuse_features(
    encoder: DIDFuseEncoder,
    decoder: DIDFuseDecoder,
    infrared: Tensor,
    visible: Tensor,
    strategy: str,
) -> Tensor:
    ir_features = encoder(infrared)
    vi_features = encoder(visible)
    if strategy == "sum":
        merged = [a + b for a, b in zip(ir_features, vi_features)]
    elif strategy == "average":
        merged = [(a + b) * 0.5 for a, b in zip(ir_features, vi_features)]
    elif strategy == "l1":
        merged = [local_l1_fusion(a, b) for a, b in zip(ir_features, vi_features)]
    else:
        raise ValueError(f"Unknown fusion strategy: {strategy}")
    return decoder(*merged).clamp(0.0, 1.0)
