"""Greenfield PyTorch intrinsic minimap decomposition package (Spec 326)."""

from minimap_lab.dataset import FactorTileDataset, TileRecord, discover_tiles, split_tiles
from minimap_lab.losses import IntrinsicLossWeights, compute_intrinsic_losses
from minimap_lab.metrics import MetricTracker
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet
from minimap_lab.trainer import ModelEMA, TrainConfig, evaluate_checkpoint, train
from minimap_lab.visuals import save_validation_contact_sheet

__all__ = [
    "FactorTileDataset",
    "IntrinsicDecompConfig",
    "IntrinsicDecompUNet",
    "IntrinsicLossWeights",
    "MetricTracker",
    "ModelEMA",
    "TileRecord",
    "TrainConfig",
    "compute_intrinsic_losses",
    "discover_tiles",
    "evaluate_checkpoint",
    "save_validation_contact_sheet",
    "split_tiles",
    "train",
]
