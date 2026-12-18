"""Minimap → height correlation model (one shot: image in, height out).

The minimap is albedo × hillshade: its luminance encodes the terrain normal —
the height gradient along the sun direction. A single light leaves the
perpendicular gradient unobservable, so the model learns the prior from the
0.5.3 paired supervision (``minimap_rgb`` + ``height_257``, 1,758 tiles).

Input:  minimap RGB 256×256×3 in [0, 1].
Output: height 257×257 in world yards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

MODEL_IDENTITY = "minimap-to-height-v1@318"
GRID = 257
NET_SIZE = 256
#: The network predicts ``height / HEIGHT_SCALE`` so the output is O(1..10).
HEIGHT_SCALE = 100.0


@dataclass(frozen=True)
class MinimapHeightConfig:
    in_channels: int = 3
    base: int = 48
    levels: int = 4
    #: ``"batch"`` (legacy checkpoints) or ``"group"`` (batch-independent,
    #: train/eval consistent — the default for new runs).
    norm: str = "batch"


def _norm_layer(kind: str, channels: int) -> nn.Module:
    if kind == "group":
        groups = 32 if channels % 32 == 0 else 8
        return nn.GroupNorm(groups, channels)
    return nn.BatchNorm2d(channels)


class MinimapHeightUNet(nn.Module):
    """3-channel minimap → 1-channel height U-Net at 256×256."""

    def __init__(self, config: MinimapHeightConfig | None = None) -> None:
        super().__init__()
        cfg = config or MinimapHeightConfig()
        ch = [cfg.base * (2 ** i) for i in range(cfg.levels + 1)]
        self.enc = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(cfg.in_channels if i == 0 else ch[i - 1], ch[i], 3, padding=1),
                _norm_layer(cfg.norm, ch[i]), nn.ReLU(inplace=True),
                nn.Conv2d(ch[i], ch[i], 3, padding=1), _norm_layer(cfg.norm, ch[i]), nn.ReLU(inplace=True),
            ) for i in range(cfg.levels)
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch[cfg.levels - 1], ch[cfg.levels], 3, padding=1),
            _norm_layer(cfg.norm, ch[cfg.levels]), nn.ReLU(inplace=True),
        )
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(ch[cfg.levels - i], ch[cfg.levels - 1 - i], 2, stride=2)
            for i in range(cfg.levels)
        ])
        self.dec = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch[cfg.levels - 1 - i] * 2, ch[cfg.levels - 1 - i], 3, padding=1),
                _norm_layer(cfg.norm, ch[cfg.levels - 1 - i]), nn.ReLU(inplace=True),
                nn.Conv2d(ch[cfg.levels - 1 - i], ch[cfg.levels - 1 - i], 3, padding=1),
                _norm_layer(cfg.norm, ch[cfg.levels - 1 - i]), nn.ReLU(inplace=True),
            ) for i in range(cfg.levels)
        ])
        self.out = nn.Conv2d(ch[0], 1, 1)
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


def build_minimap_input(rgb: np.ndarray) -> np.ndarray:
    """(256, 256, 3) uint8/float → (3, 256, 256) float32 in [0, 1]."""
    a = np.asarray(rgb, dtype=np.float32)
    if a.ndim != 3 or a.shape[-1] < 3:
        raise ValueError(f"minimap must be HxWx3, got {a.shape}")
    if a.max() > 1.0:
        a = a / 255.0
    a = a[..., :3]
    if a.shape[:2] != (NET_SIZE, NET_SIZE):
        a = np.asarray(
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((NET_SIZE, NET_SIZE)),
            dtype=np.float32,
        ) / 255.0
    return np.ascontiguousarray(a.transpose(2, 0, 1), dtype=np.float32)


#: Floor for the relative gradient / Laplacian denominators (normalised height
#: units per vertex). Measured 0.5.3 targets: gradient magnitude ~0.003-0.006,
#: Laplacian magnitude ~0.005, so the floor only guards against a zero batch.
GRAD_FLOOR = 1e-4
LAP_FLOOR = 1e-4


def _laplacian(x: torch.Tensor) -> torch.Tensor:
    return (
        x[..., 1:-1, 1:-1] * 4
        - x[..., :-2, 1:-1] - x[..., 2:, 1:-1]
        - x[..., 1:-1, :-2] - x[..., 1:-1, 2:]
    )


def height_loss_terms(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    abs_weight: float = 0.25,
    shape_weight: float = 1.0,
    grad_weight: float = 1.0,
    lap_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Decomposed height loss on normalised height (``height / HEIGHT_SCALE``).

    The minimap is albedo × hillshade: it carries the *shape* of the terrain
    (the gradient along the sun direction) but not the absolute elevation.
    A plain L1 on absolute height is therefore dominated by an unobservable
    offset and the model plateaus. The loss is split into:

    ``l1_abs``    absolute height error (anchors the elevation prior),
    ``l1_shape``  per-tile mean-removed height error (the learnable shape),
    ``grad_rel``  gradient error relative to the target gradient magnitude,
    ``lap_rel``   Laplacian error relative to the target Laplacian magnitude.

    The relative terms keep the gradient/curvature signal O(1) regardless of
    how steep the tile is, so it is not drowned out by the absolute term.
    """
    l1_abs = (pred - target).abs().mean()
    pred_c = pred - pred.mean(dim=(-2, -1), keepdim=True)
    target_c = target - target.mean(dim=(-2, -1), keepdim=True)
    l1_shape = (pred_c - target_c).abs().mean()

    gx_p = pred[..., :, 1:] - pred[..., :, :-1]
    gx_t = target[..., :, 1:] - target[..., :, :-1]
    gy_p = pred[..., 1:, :] - pred[..., :-1, :]
    gy_t = target[..., 1:, :] - target[..., :-1, :]
    grad_err = (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()
    grad_mag = (gx_t.abs().mean() + gy_t.abs().mean()).clamp_min(GRAD_FLOOR)
    grad_rel = grad_err / grad_mag

    lap_p = _laplacian(pred)
    lap_t = _laplacian(target)
    lap_err = (lap_p - lap_t).abs().mean()
    lap_mag = lap_t.abs().mean().clamp_min(LAP_FLOOR)
    lap_rel = lap_err / lap_mag

    total = (
        abs_weight * l1_abs
        + shape_weight * l1_shape
        + grad_weight * grad_rel
        + lap_weight * lap_rel
    )
    return {
        "total": total,
        "l1_abs": l1_abs,
        "l1_shape": l1_shape,
        "grad_rel": grad_rel,
        "lap_rel": lap_rel,
    }


def height_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    abs_weight: float = 0.25,
    shape_weight: float = 1.0,
    grad_weight: float = 1.0,
    lap_weight: float = 0.5,
) -> torch.Tensor:
    """Scalar height loss; see :func:`height_loss_terms` for the decomposition."""
    return height_loss_terms(
        pred,
        target,
        abs_weight=abs_weight,
        shape_weight=shape_weight,
        grad_weight=grad_weight,
        lap_weight=lap_weight,
    )["total"]


def lr_at(
    epoch: int,
    base_lr: float,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup then cosine decay; ``epoch`` is 1-based.

    A pure function of the epoch, so a resumed run needs no scheduler state.
    """
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * (epoch / warmup_epochs)
    if total_epochs <= warmup_epochs:
        return base_lr
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def d4_augment(
    x: torch.Tensor, y: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply D4 symmetry ``k`` (0..7) identically to input and target batches."""
    k = int(k) % 8
    if k & 1:
        x = torch.flip(x, dims=(-1,))
        y = torch.flip(y, dims=(-1,))
    if k & 2:
        x = torch.flip(x, dims=(-2,))
        y = torch.flip(y, dims=(-2,))
    if k & 4:
        x = torch.rot90(x, 1, dims=(-2, -1))
        y = torch.rot90(y, 1, dims=(-2, -1))
    return x.contiguous(), y.contiguous()


@torch.no_grad()
def predict_height(model: nn.Module, rgb: np.ndarray, device: str = "cpu") -> np.ndarray:
    """One shot: minimap RGB → 257×257 height in world yards."""
    model.eval()
    x = torch.from_numpy(build_minimap_input(rgb))[None, ...].to(device)
    y = model(x)[0, 0].cpu().numpy().astype(np.float32)
    y = np.pad(y, ((0, 1), (0, 1)), mode="edge")
    return (y * HEIGHT_SCALE).astype(np.float32)
