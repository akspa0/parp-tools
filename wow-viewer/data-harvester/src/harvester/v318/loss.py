"""Loss with height/gradient/edge/anchor/Laplacian gates (T013)."""

from __future__ import annotations

import numpy as np
import torch

from .model import restore_anchors


def refiner_loss(
    pred_residual: torch.Tensor,
    target_height: torch.Tensor,
    fan: torch.Tensor,
    outer: torch.Tensor,
    inner: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute the multi-term loss on the 257-grid (tensors are B×1×257×257)."""
    if pred_residual.shape[-2:] != (257, 257):
        pred_residual = torch.nn.functional.pad(pred_residual, (0, 1, 0, 1), mode="replicate")
    pred_height = fan + pred_residual
    # Anchor restore in torch: set the 545 anchor positions to the fan values.
    for gy in range(17):
        for gx in range(17):
            pred_height[:, :, gy * 16, gx * 16] = fan[:, :, gy * 16, gx * 16]
    for gy in range(16):
        for gx in range(16):
            pred_height[:, :, (gy * 16) + 8, (gx * 16) + 8] = fan[:, :, (gy * 16) + 8, (gx * 16) + 8]
    height_l1 = torch.nn.functional.l1_loss(pred_height, target_height)
    dx = pred_height[..., 1:] - pred_height[..., :-1]
    dy = pred_height[..., 1:, :] - pred_height[..., :-1, :]
    tdx = target_height[..., 1:] - target_height[..., :-1]
    tdy = target_height[..., 1:, :] - target_height[..., :-1, :]
    grad_l1 = torch.nn.functional.l1_loss(dx, tdx) + torch.nn.functional.l1_loss(dy, tdy)
    lap = torch.abs(
        4 * pred_height[..., 1:-1, 1:-1] - pred_height[..., :-2, 1:-1]
        - pred_height[..., 2:, 1:-1] - pred_height[..., 1:-1, :-2]
        - pred_height[..., 1:-1, 2:]
    )
    spike = torch.clamp(lap.max() - 8.0, min=0.0)
    return {
        "height_l1": height_l1,
        "grad_l1": grad_l1,
        "spike": spike,
        "total": height_l1 + 0.3 * grad_l1 + 2.0 * spike,
    }


def numpy_anchor_error(height: np.ndarray, outer: np.ndarray, inner: np.ndarray) -> float:
    restored = restore_anchors(height, outer, inner)
    return float(np.abs(restored - height).max())
