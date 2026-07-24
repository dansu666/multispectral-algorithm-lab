"""Reproducible multispectral learning baselines."""

from .data import SyntheticMultispectralDataset
from .models import GatedFusionNet, SingleModalityNet

__all__ = ["SyntheticMultispectralDataset", "GatedFusionNet", "SingleModalityNet"]
