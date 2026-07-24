from __future__ import annotations

import torch
from torch import nn


class FeatureEncoder(nn.Module):
    def __init__(self, in_channels: int, feature_dim: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(24, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(x).flatten(1))


class SingleModalityNet(nn.Module):
    def __init__(self, modality: str, num_classes: int = 3, feature_dim: int = 32):
        super().__init__()
        if modality not in {"rgb", "thermal"}:
            raise ValueError("modality must be 'rgb' or 'thermal'")
        self.modality = modality
        self.encoder = FeatureEncoder(3 if modality == "rgb" else 1, feature_dim)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor) -> torch.Tensor:
        x = rgb if self.modality == "rgb" else thermal
        return self.classifier(self.encoder(x))


class GatedFusionNet(nn.Module):
    def __init__(self, num_classes: int = 3, feature_dim: int = 32):
        super().__init__()
        self.rgb_encoder = FeatureEncoder(3, feature_dim)
        self.thermal_encoder = FeatureEncoder(1, feature_dim)
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, 24),
            nn.ReLU(inplace=True),
            nn.Linear(24, 2),
        )
        self.classifier = nn.Linear(feature_dim * 2, num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor) -> torch.Tensor:
        rgb_feature = self.rgb_encoder(rgb)
        thermal_feature = self.thermal_encoder(thermal)
        weights = torch.softmax(self.gate(torch.cat([rgb_feature, thermal_feature], dim=1)), dim=1)
        # Encoders are learned independently, so their coordinates are not
        # guaranteed to be aligned. Gate each representation, then concatenate
        # instead of adding unrelated feature dimensions.
        fused = torch.cat(
            [weights[:, :1] * rgb_feature, weights[:, 1:] * thermal_feature], dim=1
        )
        return self.classifier(fused)

    @torch.no_grad()
    def modality_weights(self, rgb: torch.Tensor, thermal: torch.Tensor) -> torch.Tensor:
        rgb_feature = self.rgb_encoder(rgb)
        thermal_feature = self.thermal_encoder(thermal)
        return torch.softmax(self.gate(torch.cat([rgb_feature, thermal_feature], dim=1)), dim=1)
