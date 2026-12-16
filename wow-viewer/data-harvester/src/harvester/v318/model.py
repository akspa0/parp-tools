"""v7-lineage WDL→ADT refiner model (T006, T012).

The model predicts a residual on the WDL fan at native 257x257 resolution.
The fan and the 545 WDL anchors are restored exactly, so the output is a
refinement of the WDL lattice, not a replacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from harvester.v60.wdl_refiner import refine_heightmap

MODEL_IDENTITY = "wdl-refiner-v7@318#clean-corpus"
# wdl_outer, wdl_inner, minimap RGB(3), depth, object, liquid.
# The authored normal_xyz is NOT an input: the 0.5.3 training tiles carry real
# normals but the 3.3.5 development base has none, so feeding normals would be a
# train/inference distribution mismatch. The minimap already encodes the shading.
IN_CHANNELS = 8
GRID = 257
NET_SIZE = 256
CELL = 16
HALF_CELL = 8
Outer = 17
Inner = 16


@dataclass(frozen=True)
class RefinerConfig:
    in_channels: int = IN_CHANNELS
    base: int = 76  # ~30.5M parameters; v7 was deliberately oversized
    levels: int = 4


def model_identity() -> str:
    return MODEL_IDENTITY


class RefinerUNet(nn.Module):
    """Compact 4-level U-Net for the WDL→ADT residual."""

    def __init__(self, config: RefinerConfig | None = None) -> None:
        super().__init__()
        cfg = config or RefinerConfig()
        ch = [cfg.base * (2 ** i) for i in range(cfg.levels + 1)]
        self.enc = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(cfg.in_channels if i == 0 else ch[i - 1], ch[i], 3, padding=1),
                nn.BatchNorm2d(ch[i]), nn.ReLU(inplace=True),
                nn.Conv2d(ch[i], ch[i], 3, padding=1), nn.BatchNorm2d(ch[i]), nn.ReLU(inplace=True),
            ) for i in range(cfg.levels)
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch[cfg.levels - 1], ch[cfg.levels], 3, padding=1),
            nn.BatchNorm2d(ch[cfg.levels]), nn.ReLU(inplace=True),
        )
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(ch[cfg.levels - i], ch[cfg.levels - 1 - i], 2, stride=2)
            for i in range(cfg.levels)
        ])
        self.dec = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch[cfg.levels - 1 - i] * 2, ch[cfg.levels - 1 - i], 3, padding=1),
                nn.BatchNorm2d(ch[cfg.levels - 1 - i]), nn.ReLU(inplace=True),
                nn.Conv2d(ch[cfg.levels - 1 - i], ch[cfg.levels - 1 - i], 3, padding=1),
                nn.BatchNorm2d(ch[cfg.levels - 1 - i]), nn.ReLU(inplace=True),
            ) for i in range(cfg.levels)
        ])
        self.out = nn.Conv2d(ch[0], 2, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for enc in self.enc:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bottleneck(h)
        for i, (up, dec) in enumerate(zip(self.up, self.dec, strict=True)):
            h = up(h)
            h = torch.cat([h, skips[-1 - i]], dim=1)
            h = dec(h)
        return self.out(h)


def _to_net_size(arr: np.ndarray) -> np.ndarray:
    """Crop/resize a 257-grid array to the 256 network size."""
    a = np.asarray(arr, dtype=np.float32)
    if a.shape[:2] == (GRID, GRID):
        return a[:NET_SIZE, :NET_SIZE]
    return np.asarray(Image.fromarray(a).resize((NET_SIZE, NET_SIZE), Image.BILINEAR), dtype=np.float32)


def build_input(sample: dict[str, Any]) -> np.ndarray:
    """Assemble the 8-channel network input from a corpus sample payload."""
    outer = np.asarray(sample["signal_wdl_outer_17"], dtype=np.float32)
    inner = np.asarray(sample["signal_wdl_inner_16"], dtype=np.float32)
    minimap = np.asarray(sample["signal_minimap_rgb"], dtype=np.float32) / 255.0
    depth = np.asarray(sample.get("depth_prior", np.zeros((GRID, GRID), np.float32)), dtype=np.float32)
    liquid = np.asarray(sample["signal_liquid_present"], dtype=np.float32).mean(axis=-1)
    object_mask = np.zeros((GRID, GRID), dtype=np.float32)

    def up(a: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(a).resize((NET_SIZE, NET_SIZE), Image.BILINEAR), dtype=np.float32)

    channels = [
        up(outer), up(inner),
        *[minimap[..., i] for i in range(3)],
        _to_net_size(depth), _to_net_size(object_mask), up(liquid),
    ]
    return np.stack(channels, axis=0).astype(np.float32)


def restore_anchors(height: np.ndarray, outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    out = np.array(height, copy=True)
    for gy in range(17):
        for gx in range(17):
            out[gy * CELL, gx * CELL] = outer[gy, gx]
    for gy in range(16):
        for gx in range(16):
            out[(gy * CELL) + HALF_CELL, (gx * CELL) + HALF_CELL] = inner[gy, gx]
    return out


def predict_residual(
    model: nn.Module,
    sample: dict[str, Any],
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (height_257, confidence_257, residual_257) for one sample."""
    outer = np.asarray(sample["signal_wdl_outer_17"], dtype=np.float64)
    inner = np.asarray(sample["signal_wdl_inner_16"], dtype=np.float64)
    fan = np.asarray(refine_heightmap(outer, inner), dtype=np.float32)
    x = torch.from_numpy(build_input(sample)).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        out = model(x).cpu().numpy()[0]
    residual256 = out[0]
    confidence256 = 1.0 / (1.0 + np.exp(-out[1]))
    residual = np.pad(residual256, ((0, 1), (0, 1)), mode="edge").astype(np.float32)
    confidence = np.pad(confidence256, ((0, 1), (0, 1)), mode="edge").astype(np.float32)
    height = restore_anchors(fan + residual, outer, inner)
    return height, confidence, residual


def validate_height_field(
    height: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    *,
    max_laplacian: float = 8.0,
) -> str | None:
    """Return a named validation failure, or None."""
    if height.shape != (GRID, GRID) or not np.isfinite(height).all():
        return "invalid_height"
    if float(np.abs(height).max()) > 20000.0:
        return "out_of_world_bounds"
    restored = restore_anchors(height, outer, inner)
    if not np.allclose(restored, height, atol=1e-5):
        return "anchors_not_exact"
    lap = np.abs(
        4 * height[1:-1, 1:-1] - height[:-2, 1:-1] - height[2:, 1:-1]
        - height[1:-1, :-2] - height[1:-1, 2:]
    )
    if float(lap.max()) > max_laplacian:
        return "spike_laplacian"
    return None
