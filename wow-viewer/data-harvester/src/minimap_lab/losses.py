"""Supervised and physics-coupled loss functions for intrinsic minimap decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf

# Mirror TerrainLightingMath.cs constants verbatim so forward physics match C# FactorExportWriter.
_LINEAR_GAIN_REF_ALBEDO = 0.5
_FLAT_GROUND_NOON_LAMBERT = 0.601815
_LEGACY_CALIBRATED_AMBIENT = 0.25
_TONE_MAP_EXPOSURE = 20.0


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


def adt_normal_to_renderer(normal_b3hw: torch.Tensor) -> torch.Tensor:
    """Convert ADT grid-space MCNR normal (nx, ny, nz) -> renderer world axes (-ny, -nx, nz).

    Matches TerrainNormalGeometry.TransformAdtNormalToRenderer in WowViewer.Core verbatim:
    terrain grid X advances along -world Y and grid Y advances along -world X.
    """
    return torch.stack(
        (-normal_b3hw[:, 1], -normal_b3hw[:, 0], normal_b3hw[:, 2]),
        dim=1,
    )


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Differentiable piecewise sRGB -> linear light conversion matching TerrainLightingMath.SrgbToLinear."""
    x = srgb.clamp(0.0, 1.0)
    low = x / 12.92
    high = torch.pow(((x + 0.055) / 1.055).clamp_min(1e-6), 2.4)
    return torch.where(x <= 0.04045, low, high)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Differentiable piecewise linear light -> sRGB conversion matching TerrainLightingMath.LinearToSrgb."""
    x = linear.clamp(0.0, 1.0)
    low = x * 12.92
    high = 1.055 * torch.pow(x.clamp_min(1e-6), 1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high).clamp(0.0, 1.0)


def resolve_linear_light_gain(ambient: torch.Tensor) -> torch.Tensor:
    """Compute TerrainLightingMath.ResolveLinearLightGain for each tile's ambient value."""
    safe_amb = ambient.float().clamp(0.0, 4.0)
    raw = (safe_amb + _FLAT_GROUND_NOON_LAMBERT).clamp_min(1e-4)
    legacy_raw = _LEGACY_CALIBRATED_AMBIENT + _FLAT_GROUND_NOON_LAMBERT
    exposed = legacy_raw * _TONE_MAP_EXPOSURE
    legacy_out = _LINEAR_GAIN_REF_ALBEDO * (exposed / (1.0 + exposed))
    ref_lin = ((_LINEAR_GAIN_REF_ALBEDO + 0.055) / 1.055) ** 2.4
    out_lin = ((legacy_out + 0.055) / 1.055) ** 2.4
    return (out_lin / (ref_lin * raw)).clamp(0.1, 4.0)


def compose_shaded_srgb(
    albedo_srgb: torch.Tensor,
    shade_linear: torch.Tensor,
    ambient: torch.Tensor | float = _LEGACY_CALIBRATED_AMBIENT,
) -> torch.Tensor:
    """Apply linear-space shading matching TerrainMinimapCompositor.ApplyAlbedo."""
    if not isinstance(ambient, torch.Tensor):
        amb_t = albedo_srgb.new_tensor(float(ambient))
    else:
        amb_t = ambient.to(device=albedo_srgb.device, dtype=torch.float32)

    gain = resolve_linear_light_gain(amb_t)
    if albedo_srgb.ndim == 4:
        gain = gain.reshape(-1, 1, 1, 1)
    elif albedo_srgb.ndim == 3:
        gain = gain.reshape(1, 1, 1)

    linear_lit = srgb_to_linear(albedo_srgb.float()) * shade_linear.float().clamp_min(0.0) * gain
    return linear_to_srgb(linear_lit)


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

    s_var = (s_zero * s_zero).mean(dim=1)
    l_var = (l_zero * l_zero).mean(dim=1)
    valid = (s_var.detach() > 2.5e-5) & (l_var.detach() > 2.5e-5)
    if not torch.any(valid):
        return pred_shade.new_zeros(())

    s_std = torch.sqrt(s_var[valid] + 1e-10)
    l_std = torch.sqrt(l_var[valid] + 1e-10)
    s_norm = s_zero[valid] / s_std.unsqueeze(1)
    l_norm = l_zero[valid] / l_std.unsqueeze(1)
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
    obj_mask = batch.get("obj_mask")
    is_real_raw = batch.get("is_real")
    light_dir = batch["light_dir"].float()
    ambient = batch.get("ambient", _LEGACY_CALIBRATED_AMBIENT)

    l1_albedo = nnf.l1_loss(pred_albedo, gt_albedo)
    grad_albedo = _spatial_gradient_l1(pred_albedo, gt_albedo)

    l1_shade = nnf.l1_loss(pred_shade, gt_shade)
    grad_shade = _spatial_gradient_l1(pred_shade, gt_shade)

    dot = (pred_normal * gt_normal).sum(dim=1).clamp(-1.0, 1.0)
    normal_cos = (1.0 - dot).mean()
    normal_l1 = nnf.l1_loss(pred_normal, gt_normal)

    dry = (1.0 - water_mask).clamp(0.0, 1.0)
    # On real Blizzard minimaps (i_real), mask out M2/WMO object pixels and downweight
    # raw RGB reconstruction so zone Light.dbc color grading doesn't fight true gt_albedo.
    if isinstance(is_real_raw, torch.Tensor):
        is_real_4d = is_real_raw.to(device=pred_albedo.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    else:
        is_real_4d = pred_albedo.new_zeros((pred_albedo.shape[0], 1, 1, 1))
    if isinstance(obj_mask, torch.Tensor):
        unoccluded = (1.0 - obj_mask.float()).clamp(0.0, 1.0)
        recon_mask = dry * ((1.0 - is_real_4d) + is_real_4d * unoccluded * 0.25)
    else:
        recon_mask = dry * ((1.0 - is_real_4d) + is_real_4d * 0.25)
    if float(recon_mask.sum().detach().item()) < 1.0:
        recon_mask = torch.ones_like(dry)
    recon = compose_shaded_srgb(pred_albedo, pred_shade, ambient)
    recon_abs = (recon - inp).abs() * recon_mask
    phys_recon = recon_abs.sum() / (recon_mask.sum() * recon.shape[1]).clamp_min(1.0)

    light = light_dir[:, :, None, None]
    if isinstance(ambient, torch.Tensor):
        amb_4d = ambient.to(device=pred_shade.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    else:
        amb_4d = pred_shade.new_tensor(float(ambient)).reshape(1, 1, 1, 1)

    pred_world_n = adt_normal_to_renderer(pred_normal)
    gt_world_n = adt_normal_to_renderer(gt_normal)
    lambert_pred = (pred_world_n * light).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    lambert_gt = (gt_world_n * light).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    shade_from_n_pred = (amb_4d + lambert_pred).clamp(0.0, 1.0)
    shade_from_n_gt = (amb_4d + lambert_gt).clamp(0.0, 1.0)
    lambert_l1 = nnf.l1_loss(shade_from_n_pred, shade_from_n_gt)
    lambert_corr = _normalized_shade_lambert_loss(pred_shade, shade_from_n_pred)
    shade_consistency_l1 = nnf.l1_loss(pred_shade, shade_from_n_pred)
    phys_lambert = lambert_l1 + 0.5 * lambert_corr + 0.5 * shade_consistency_l1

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
