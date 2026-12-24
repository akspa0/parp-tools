"""Loss functions for Stage 1 Canonicalizer (I_real -> I_clean, M_obj, M_water)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf


@dataclass(frozen=True)
class Stage1LossWeights:
    """Loss weights for Stage 1 de-objecting, lighting canonicalization, and mask prediction."""

    clean_l1: float = 1.0
    clean_grad: float = 0.25
    clean_obj_boost: float = 2.0
    obj_bce: float = 0.5
    obj_dice: float = 0.5
    water_bce: float = 0.5
    water_dice: float = 0.5


def _spatial_gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_pred = pred[..., :, 1:] - pred[..., :, :-1]
    dx_target = target[..., :, 1:] - target[..., :, :-1]
    dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
    dy_target = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (nnf.l1_loss(dx_pred, dx_target) + nnf.l1_loss(dy_pred, dy_target))


def _soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target).sum(dim=dims)
    denom = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return (1.0 - dice).mean()


def compute_stage1_losses(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    weights: Stage1LossWeights | None = None,
) -> dict[str, torch.Tensor]:
    """Compute Stage 1 total and per-component losses in float32."""
    w = weights or Stage1LossWeights()

    pred_clean = preds["clean"].float()
    pred_obj_logits = preds["obj_logits"].float()
    pred_water_logits = preds["water_logits"].float()

    gt_clean = batch["i_clean"].float()
    gt_obj = batch["m_obj"].float().clamp(0.0, 1.0)
    gt_water = batch["m_water"].float().clamp(0.0, 1.0)

    # Strongly weight terrain pixels occluded by WMOs/M2s: weight = 1.0 + 2.0 * gt_obj_mask.
    obj_weight = 1.0 + w.clean_obj_boost * gt_obj
    weighted_abs = (pred_clean - gt_clean).abs() * obj_weight
    clean_l1 = weighted_abs.sum() / (obj_weight.sum() * pred_clean.shape[1]).clamp_min(1.0)
    clean_grad = _spatial_gradient_l1(pred_clean, gt_clean)

    obj_bce = nnf.binary_cross_entropy_with_logits(pred_obj_logits, gt_obj)
    obj_dice = _soft_dice_loss(pred_obj_logits, gt_obj)

    water_bce = nnf.binary_cross_entropy_with_logits(pred_water_logits, gt_water)
    water_dice = _soft_dice_loss(pred_water_logits, gt_water)

    total = (
        w.clean_l1 * clean_l1
        + w.clean_grad * clean_grad
        + w.obj_bce * obj_bce
        + w.obj_dice * obj_dice
        + w.water_bce * water_bce
        + w.water_dice * water_dice
    )

    return {
        "total": total,
        "clean_l1": clean_l1,
        "clean_grad": clean_grad,
        "obj_bce": obj_bce,
        "obj_dice": obj_dice,
        "water_bce": water_bce,
        "water_dice": water_dice,
    }
