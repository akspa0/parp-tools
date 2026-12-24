"""Stage 3C Multi-Signal Terrain Synthesis & Realism Refiner package."""

from __future__ import annotations

from minimap_lab.stage3c.dataset import (
    CHANNEL_NAMES,
    IN_CHANNELS,
    Stage3CDataset,
    Stage3CTileRecord,
    apply_d4_to_sample,
    compute_central_diff_normals_257,
    discover_stage3c_tiles,
    expand_wdl_float,
    smooth_wdl_grid,
    split_stage3c_tiles,
)
from minimap_lab.stage3c.losses import (
    Stage3CLossConfig,
    Stage3CMetricTracker,
    compute_stage3c_generator_losses,
    compute_stage3c_metrics,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)
from minimap_lab.stage3c.model import (
    OUTER_CELL_SPACING_YARDS,
    SEBlock,
    TerrainGeometryDiscriminator,
    TerrainRefinerConfig,
    TerrainRefinerUNet,
    assemble_height_257,
    compute_adt_4facet_normals,
    extract_geometry_features,
    render_4facet_hillshades,
    render_4facet_per_facet_hillshades,
)
from minimap_lab.stage3c.trainer import Stage3CTrainConfig, train_stage3c

__all__ = [
    "CHANNEL_NAMES",
    "IN_CHANNELS",
    "OUTER_CELL_SPACING_YARDS",
    "SEBlock",
    "Stage3CDataset",
    "Stage3CLossConfig",
    "Stage3CMetricTracker",
    "Stage3CTileRecord",
    "Stage3CTrainConfig",
    "TerrainGeometryDiscriminator",
    "TerrainRefinerConfig",
    "TerrainRefinerUNet",
    "apply_d4_to_sample",
    "assemble_height_257",
    "compute_adt_4facet_normals",
    "compute_central_diff_normals_257",
    "compute_stage3c_generator_losses",
    "compute_stage3c_metrics",
    "discover_stage3c_tiles",
    "expand_wdl_float",
    "extract_geometry_features",
    "feature_matching_loss",
    "hinge_d_loss",
    "hinge_g_loss",
    "render_4facet_hillshades",
    "render_4facet_per_facet_hillshades",
    "smooth_wdl_grid",
    "split_stage3c_tiles",
    "train_stage3c",
]
