"""Reproducible infrared-visible fusion experiments."""

from .data import SyntheticMultispectralDataset
from .models import GatedFusionNet, SingleModalityNet
from .paper_model import DIDFuseDecoder, DIDFuseEncoder

__all__ = [
    "DIDFuseEncoder",
    "DIDFuseDecoder",
    "SyntheticMultispectralDataset",
    "GatedFusionNet",
    "SingleModalityNet",
]
