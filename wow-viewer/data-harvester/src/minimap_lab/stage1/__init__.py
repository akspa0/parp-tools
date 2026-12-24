"""Stage 1 Canonicalizer package (I_real -> I_clean, M_obj, M_water) for Spec 326."""

from minimap_lab.stage1.dataset import Stage1TileDataset, discover_stage1_tiles
from minimap_lab.stage1.losses import Stage1LossWeights, compute_stage1_losses
from minimap_lab.stage1.model import CanonicalizerConfig, CanonicalizerUNet
from minimap_lab.stage1.trainer import (
    Stage1MetricTracker,
    Stage1TrainConfig,
    compute_stage1_tile_metrics,
    evaluate_stage1_checkpoint,
    train_stage1,
)
from minimap_lab.stage1.visuals import save_stage1_contact_sheet

__all__ = [
    "CanonicalizerConfig",
    "CanonicalizerUNet",
    "Stage1LossWeights",
    "Stage1MetricTracker",
    "Stage1TileDataset",
    "Stage1TrainConfig",
    "compute_stage1_losses",
    "compute_stage1_tile_metrics",
    "discover_stage1_tiles",
    "evaluate_stage1_checkpoint",
    "save_stage1_contact_sheet",
    "train_stage1",
]
