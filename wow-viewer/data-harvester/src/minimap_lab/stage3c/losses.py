"""Anti-play-doh geometric losses, Hinge PatchGAN losses, and Stage 3C validation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf

from minimap_lab.stage3c.model import OUTER_CELL_SPACING_YARDS

_STEEP_NZ_THRESHOLD = 0.6018
_EPS = 1e-8


@dataclass(frozen=True)
class Stage3CLossConfig:
    """Loss weights and physical thresholds for Stage 3C terrain refinement."""

    w_height: float = 1.0
    w_grad: float = 2.0
    w_multiscale_grad: float = 1.0
    w_laplacian: float = 1.5
    w_inner: float = 2.5
    w_normal: float = 0.5
    w_steep_hinge: float = 1.0
    w_wdl_anchor: float = 0.5
    w_adv: float = 0.015
    adv_start_epoch: int = 5
    steep_nz_max: float = 0.58
    walkable_nz_min: float = 0.62
    w_inner_var: float = 0.35


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Spectral-Norm PatchGAN hinge discriminator loss."""
    real_term = nnf.relu(1.0 - real_logits.float()).mean()
    fake_term = nnf.relu(1.0 + fake_logits.float()).mean()
    return 0.5 * (real_term + fake_term)


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Spectral-Norm PatchGAN hinge generator loss."""
    return -fake_logits.float().mean()


def _outer_gradients(outer: torch.Tensor, ds: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_ds = 1.0 / float(ds)
    dx = (outer[:, :, :, 1:] - outer[:, :, :, :-1]) * inv_ds
    dy = (outer[:, :, 1:, :] - outer[:, :, :-1, :]) * inv_ds
    return dx, dy


def _gradient_l1(pred: torch.Tensor, target: torch.Tensor, ds: float) -> torch.Tensor:
    dx_p, dy_p = _outer_gradients(pred, ds)
    dx_t, dy_t = _outer_gradients(target, ds)
    return 0.5 * (nnf.l1_loss(dx_p, dx_t) + nnf.l1_loss(dy_p, dy_t))


def _discrete_laplacian(outer: torch.Tensor, ds: float) -> torch.Tensor:
    return (
        outer[:, :, :-2, 1:-1]
        + outer[:, :, 2:, 1:-1]
        + outer[:, :, 1:-1, :-2]
        + outer[:, :, 1:-1, 2:]
        - 4.0 * outer[:, :, 1:-1, 1:-1]
    ) / float(ds)


def _cell_nz_from_outer(outer: torch.Tensor, ds: float) -> torch.Tensor:
    inv_ds = 1.0 / float(ds)
    gx = (
        0.5
        * (
            (outer[:, :, :-1, 1:] - outer[:, :, :-1, :-1])
            + (outer[:, :, 1:, 1:] - outer[:, :, 1:, :-1])
        )
        * inv_ds
    )
    gy = (
        0.5
        * (
            (outer[:, :, 1:, :-1] - outer[:, :, :-1, :-1])
            + (outer[:, :, 1:, 1:] - outer[:, :, :-1, 1:])
        )
        * inv_ds
    )
    return torch.rsqrt(1.0 + gx * gx + gy * gy + _EPS)


def compute_stage3c_generator_losses(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    cfg: Stage3CLossConfig | None = None,
    fake_logits: torch.Tensor | None = None,
    use_adv: bool = False,
    ds: float = OUTER_CELL_SPACING_YARDS,
) -> dict[str, torch.Tensor]:
    """Compute float32 NaN-safe anti-play-doh geometric + optional adversarial losses."""
    c = cfg or Stage3CLossConfig()

    pred_outer = preds["outer_129"].float()
    pred_inner = preds["inner_dev_128"].float()
    pred_normal = preds["normal_256"].float()

    gt_outer = batch["gt_outer_129"].float()
    gt_inner = batch["gt_inner_dev_128"].float()
    gt_normal = batch["gt_normal_256"].float()
    gt_wdl_17 = batch["gt_wdl_outer_17"].float()
    gt_steep = batch["gt_steep_128"].float()
    gt_walkable = batch["gt_walkable_128"].float()
    has_wdl = batch["has_wdl"].float().reshape(-1, 1, 1, 1)

    inv_ds = 1.0 / float(ds)

    # 1. Height L1: exact relative to z_ref when WDL is present, mean-centered otherwise.
    pred_outer_zm = pred_outer - pred_outer.mean(dim=(2, 3), keepdim=True)
    gt_outer_zm = gt_outer - gt_outer.mean(dim=(2, 3), keepdim=True)
    err_exact = (pred_outer - gt_outer).abs().mean(dim=(1, 2, 3)) * inv_ds
    err_zm = (pred_outer_zm - gt_outer_zm).abs().mean(dim=(1, 2, 3)) * inv_ds
    w_flag = has_wdl.reshape(-1).clamp(0.0, 1.0)
    l_height = (w_flag * err_exact + (1.0 - w_flag) * err_zm).mean()

    # 2. Outer gradient L1 at 1x and multi-scale (2x, 4x)
    l_grad = _gradient_l1(pred_outer, gt_outer, ds)
    pred_2x = nnf.avg_pool2d(pred_outer, kernel_size=2, stride=2)
    gt_2x = nnf.avg_pool2d(gt_outer, kernel_size=2, stride=2)
    pred_4x = nnf.avg_pool2d(pred_outer, kernel_size=4, stride=4)
    gt_4x = nnf.avg_pool2d(gt_outer, kernel_size=4, stride=4)
    l_ms_grad = 0.5 * (
        _gradient_l1(pred_2x, gt_2x, ds * 2.0) + _gradient_l1(pred_4x, gt_4x, ds * 4.0)
    )

    # 3. Discrete Laplacian curvature L1
    l_laplacian = nnf.l1_loss(
        _discrete_laplacian(pred_outer, ds),
        _discrete_laplacian(gt_outer, ds),
    )

    # 4. Explicit inner_128 detail L1 + per-tile amplitude/std matching
    l_inner_l1 = nnf.l1_loss(pred_inner * inv_ds, gt_inner * inv_ds)
    pred_inner_std = torch.sqrt(
        (pred_inner - pred_inner.mean(dim=(2, 3), keepdim=True)).pow(2).mean(dim=(2, 3)) + 1e-6
    )
    gt_inner_std = torch.sqrt(
        (gt_inner - gt_inner.mean(dim=(2, 3), keepdim=True)).pow(2).mean(dim=(2, 3)) + 1e-6
    )
    l_inner_var = ((pred_inner_std - gt_inner_std).abs() * inv_ds).mean()
    l_inner = l_inner_l1 + c.w_inner_var * l_inner_var

    # 5. Auxiliary normal loss (cosine + L1)
    dot = (pred_normal * gt_normal).sum(dim=1).clamp(-1.0, 1.0)
    l_normal = (1.0 - dot).mean() + 0.5 * nnf.l1_loss(pred_normal, gt_normal)

    # 6. Physical MPRR steepness hinge loss computed directly from predicted outer slopes
    nz_h = _cell_nz_from_outer(pred_outer, ds)
    steep_mask = (gt_steep > 0.5).float()
    walk_mask = (gt_walkable > 0.5).float()
    steep_count = steep_mask.sum()
    walk_count = walk_mask.sum()

    if float(steep_count.detach().item()) > 0.0:
        steep_pen = (nnf.relu(nz_h - c.steep_nz_max) * steep_mask).sum() / steep_count.clamp_min(1.0)
    else:
        steep_pen = pred_outer.new_zeros(())

    if float(walk_count.detach().item()) > 0.0:
        walk_pen = (nnf.relu(c.walkable_nz_min - nz_h) * walk_mask).sum() / walk_count.clamp_min(1.0)
    else:
        walk_pen = pred_outer.new_zeros(())
    l_steep_hinge = steep_pen + walk_pen

    # 7. WDL 17x17 outer vertex anchor L1 (masked by has_wdl)
    pred_wdl_17 = pred_outer[:, :, ::8, ::8]
    wdl_err_per_tile = (pred_wdl_17 - gt_wdl_17).abs().mean(dim=(1, 2, 3)) * inv_ds
    wdl_active_sum = w_flag.sum()
    if float(wdl_active_sum.detach().item()) > 0.0:
        l_wdl_anchor = (wdl_err_per_tile * w_flag).sum() / wdl_active_sum.clamp_min(1.0)
    else:
        l_wdl_anchor = pred_outer.new_zeros(())

    # 8. Optional Hinge GAN generator loss
    if use_adv and fake_logits is not None and c.w_adv > 0.0:
        l_adv = hinge_g_loss(fake_logits)
        adv_term = c.w_adv * l_adv
    else:
        l_adv = pred_outer.new_zeros(())
        adv_term = pred_outer.new_zeros(())

    total = (
        c.w_height * l_height
        + c.w_grad * l_grad
        + c.w_multiscale_grad * l_ms_grad
        + c.w_laplacian * l_laplacian
        + c.w_inner * l_inner
        + c.w_normal * l_normal
        + c.w_steep_hinge * l_steep_hinge
        + c.w_wdl_anchor * l_wdl_anchor
        + adv_term
    )

    return {
        "total": total,
        "height": l_height,
        "grad": l_grad,
        "ms_grad": l_ms_grad,
        "laplacian": l_laplacian,
        "inner": l_inner,
        "normal": l_normal,
        "steep_hinge": l_steep_hinge,
        "wdl_anchor": l_wdl_anchor,
        "adv": l_adv,
    }


def _batch_pearson_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute per-sample Pearson correlation for flattened tensors `(B, N)`."""
    a_zm = a - a.mean(dim=1, keepdim=True)
    b_zm = b - b.mean(dim=1, keepdim=True)
    a_std = torch.sqrt((a_zm * a_zm).mean(dim=1) + 1e-10)
    b_std = torch.sqrt((b_zm * b_zm).mean(dim=1) + 1e-10)
    valid = (a_std > 1e-5) & (b_std > 1e-5)
    corr = (a_zm * b_zm).mean(dim=1) / (a_std * b_std).clamp_min(1e-10)
    return torch.where(valid, corr.clamp(-1.0, 1.0), torch.zeros_like(corr))


@torch.no_grad()
def compute_stage3c_metrics(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    ds: float = OUTER_CELL_SPACING_YARDS,
) -> dict[str, float]:
    """Compute Stage 3C terrain quality metrics on a single batch."""
    pred_h = preds["height_257"].detach().float()
    gt_h = batch["gt_height_257"].detach().float()
    pred_outer = preds["outer_129"].detach().float()
    gt_outer = batch["gt_outer_129"].detach().float()
    pred_inner = preds["inner_dev_128"].detach().float()
    gt_inner = batch["gt_inner_dev_128"].detach().float()
    gt_steep = batch["gt_steep_128"].detach().float()

    bsz = pred_h.shape[0]
    ph_flat = pred_h.reshape(bsz, -1)
    gh_flat = gt_h.reshape(bsz, -1)
    ph_zm = ph_flat - ph_flat.mean(dim=1, keepdim=True)
    gh_zm = gh_flat - gh_flat.mean(dim=1, keepdim=True)

    height_mae_yd = float((ph_zm - gh_zm).abs().mean().item())
    height_corr = float(_batch_pearson_corr(ph_flat, gh_flat).mean().item())

    dx_p, dy_p = _outer_gradients(pred_outer, ds)
    dx_g, dy_g = _outer_gradients(gt_outer, ds)
    p_slope = torch.cat([dx_p.reshape(bsz, -1), dy_p.reshape(bsz, -1)], dim=1)
    g_slope = torch.cat([dx_g.reshape(bsz, -1), dy_g.reshape(bsz, -1)], dim=1)
    slope_corr = float(_batch_pearson_corr(p_slope, g_slope).mean().item())

    pred_inner_abs = float(pred_inner.abs().mean().item())
    gt_inner_abs = float(gt_inner.abs().mean().item())
    inner_dev_ratio = pred_inner_abs / max(gt_inner_abs, 1e-4)

    nz_h = _cell_nz_from_outer(pred_outer, ds)
    steep_mask = gt_steep > 0.5
    steep_total = float(steep_mask.sum().item())
    if steep_total > 0.0:
        steep_hits = float(((nz_h < _STEEP_NZ_THRESHOLD) & steep_mask).sum().item())
        steep_recall = steep_hits / steep_total
    else:
        steep_recall = 1.0

    return {
        "height_mae_yd": height_mae_yd,
        "height_corr": height_corr,
        "slope_corr": slope_corr,
        "inner_dev_ratio": inner_dev_ratio,
        "steep_recall": steep_recall,
    }


class Stage3CMetricTracker:
    """Accumulates exact corpus-wide Stage 3C validation metrics across batches."""

    def __init__(self, ds: float = OUTER_CELL_SPACING_YARDS) -> None:
        self.ds = float(ds)
        self.count = 0
        self.loss_sums: dict[str, float] = {}
        self.mae_sum = 0.0
        self.h_corr_sum = 0.0
        self.slope_corr_sum = 0.0
        self.pred_inner_abs_sum = 0.0
        self.gt_inner_abs_sum = 0.0
        self.steep_hits = 0.0
        self.steep_total = 0.0

    @torch.no_grad()
    def update(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, Any],
        losses: dict[str, torch.Tensor] | None = None,
    ) -> None:
        pred_h = preds["height_257"].detach().float()
        gt_h = batch["gt_height_257"].detach().float()
        pred_outer = preds["outer_129"].detach().float()
        gt_outer = batch["gt_outer_129"].detach().float()
        pred_inner = preds["inner_dev_128"].detach().float()
        gt_inner = batch["gt_inner_dev_128"].detach().float()
        gt_steep = batch["gt_steep_128"].detach().float()

        bsz = int(pred_h.shape[0])
        self.count += bsz

        if losses is not None:
            for k, v in losses.items():
                val = float(v.detach().item())
                self.loss_sums[k] = self.loss_sums.get(k, 0.0) + val * bsz

        ph_flat = pred_h.reshape(bsz, -1)
        gh_flat = gt_h.reshape(bsz, -1)
        ph_zm = ph_flat - ph_flat.mean(dim=1, keepdim=True)
        gh_zm = gh_flat - gh_flat.mean(dim=1, keepdim=True)

        self.mae_sum += float((ph_zm - gh_zm).abs().mean(dim=1).sum().item())
        self.h_corr_sum += float(_batch_pearson_corr(ph_flat, gh_flat).sum().item())

        dx_p, dy_p = _outer_gradients(pred_outer, self.ds)
        dx_g, dy_g = _outer_gradients(gt_outer, self.ds)
        p_slope = torch.cat([dx_p.reshape(bsz, -1), dy_p.reshape(bsz, -1)], dim=1)
        g_slope = torch.cat([dx_g.reshape(bsz, -1), dy_g.reshape(bsz, -1)], dim=1)
        self.slope_corr_sum += float(_batch_pearson_corr(p_slope, g_slope).sum().item())

        self.pred_inner_abs_sum += float(pred_inner.abs().mean(dim=(1, 2, 3)).sum().item())
        self.gt_inner_abs_sum += float(gt_inner.abs().mean(dim=(1, 2, 3)).sum().item())

        nz_h = _cell_nz_from_outer(pred_outer, self.ds)
        steep_mask = gt_steep > 0.5
        self.steep_total += float(steep_mask.sum().item())
        self.steep_hits += float(((nz_h < _STEEP_NZ_THRESHOLD) & steep_mask).sum().item())

    def compute(self) -> dict[str, float]:
        denom = max(self.count, 1)
        out: dict[str, float] = {
            "height_mae_yd": self.mae_sum / denom,
            "height_corr": self.h_corr_sum / denom,
            "slope_corr": self.slope_corr_sum / denom,
            "inner_dev_ratio": (self.pred_inner_abs_sum / denom)
            / max(self.gt_inner_abs_sum / denom, 1e-4),
            "steep_recall": (
                self.steep_hits / self.steep_total if self.steep_total > 0.0 else 1.0
            ),
        }
        for k, v in self.loss_sums.items():
            out[f"loss_{k}"] = v / denom
        return out
