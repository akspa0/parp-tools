"""Supervised and physics-coupled loss functions for intrinsic minimap decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf


@dataclass(frozen=True)
class IntrinsicLossWeights:
    """Weights for supervised and physics-consistency loss components."""

    albedo: float = 1.0
    albedo_grad: float = 0.25
    shade: float = 1.5
    shade_grad: float = 0.5
    normal_cos: float = 1.0
    normal_l1: float = 0.5
    phys_recon: float = 0.5
    phys_lambert: float = 0.25


def _spatial_gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_pred = pred[..., :, 1:] - pred[..., :, :-1]
    dx_target = target[..., :, 1:] - target[..., :, :-1]
    dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
    dy_target = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (nnf.l1_loss(dx_pred, dx_target) + nnf.l1_loss(dy_pred, dy_target))


def _normalized_shade_lambert_loss(
    pred_shade: torch.Tensor,
    lambert_pred: torch.Tensor,
) -> torch.Tensor:
    """Gain-invariant per-tile correlation penalty between predicted shade and pred_n . L."""
    bsz = pred_shade.shape[0]
    s_flat = pred_shade.reshape(bsz, -1)
    l_flat = lambert_pred.reshape(bsz, -1)

    s_zero = s_flat - s_flat.mean(dim=1, keepdim=True)
    l_zero = l_flat - l_flat.mean(dim=1, keepdim=True)

    s_std = torch.sqrt((s_zero * s_zero).mean(dim=1) + 1e-12)
    l_std = torch.sqrt((l_zero * l_zero).mean(dim=1) + 1e-12)
    valid = (s_std > 1e-4) & (l_std > 1e-4)
    if not torch.any(valid):
        return pred_shade.new_zeros(())

    s_norm = s_zero[valid] / s_std[valid].unsqueeze(1)
    l_norm = l_zero[valid] / l_std[valid].unsqueeze(1)
    corr = (s_norm * l_norm).mean(dim=1).clamp(-1.0, 1.0)
    return (1.0 - corr).mean()


def compute_intrinsic_losses(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    weights: IntrinsicLossWeights | None = None,
) -> dict[str, torch.Tensor]:
    """Compute total and per-component losses for intrinsic minimap decomposition."""
    w = weights or IntrinsicLossWeights()

    pred_albedo = preds["albedo"].float()
    pred_shade = preds["shade"].float()
    pred_normal = preds["normal"].float()

    inp = batch["input"].float()
    gt_albedo = batch["albedo"].float()
    gt_shade = batch["shade"].float()
    gt_normal = batch["normal"].float()
    water_mask = batch["water_mask"].float()
    light_dir = batch["light_dir"].float()

    l1_albedo = nnf.l1_loss(pred_albedo, gt_albedo)
    grad_albedo = _spatial_gradient_l1(pred_albedo, gt_albedo)

    l1_shade = nnf.l1_loss(pred_shade, gt_shade)
    grad_shade = _spatial_gradient_l1(pred_shade, gt_shade)

    dot = (pred_normal * gt_normal).sum(dim=1).clamp(-1.0, 1.0)
    normal_cos = (1.0 - dot).mean()
    normal_l1 = nnf.l1_loss(pred_normal, gt_normal)

    dry = (1.0 - water_mask).clamp(0.0, 1.0)
    if float(dry.sum().detach().item()) < 1.0:
        dry = torch.ones_like(dry)
    recon = torch.clamp(pred_albedo * pred_shade, 0.0, 1.0)
    recon_abs = (recon - inp).abs() * dry
    phys_recon = recon_abs.sum() / (dry.sum() * recon.shape[1]).clamp_min(1.0)

    light = light_dir[:, :, None, None]
    lambert_pred = (pred_normal * light).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    lambert_gt = (gt_normal * light).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    lambert_l1 = nnf.l1_loss(lambert_pred, lambert_gt)
    lambert_corr = _normalized_shade_lambert_loss(pred_shade, lambert_pred)
    phys_lambert = lambert_l1 + 0.5 * lambert_corr

    total = (
        w.albedo * l1_albedo
        + w.albedo_grad * grad_albedo
        + w.shade * l1_shade
        + w.shade_grad * grad_shade
        + w.normal_cos * normal_cos
        + w.normal_l1 * normal_l1
        + w.phys_recon * phys_recon
        + w.phys_lambert * phys_lambert
    )

    return {
        "total": total,
        "l1_albedo": l1_albedo,
        "grad_albedo": grad_albedo,
        "l1_shade": l1_shade,
        "grad_shade": grad_shade,
        "normal_cos": normal_cos,
        "normal_l1": normal_l1,
        "phys_recon": phys_recon,
        "phys_lambert": phys_lambert,
    }
