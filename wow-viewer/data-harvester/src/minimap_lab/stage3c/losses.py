"""Anti-play-doh geometric losses, Hinge PatchGAN losses, and Stage 3C validation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf

from minimap_lab.stage3c.model import (
    OUTER_CELL_SPACING_YARDS,
    compute_adt_4facet_normals,
    render_4facet_hillshades,
    render_4facet_per_facet_hillshades,
)

_STEEP_NZ_THRESHOLD = 0.6018
_EPS = 1e-8
_SOBEL_X_KERNEL = ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
_SOBEL_Y_KERNEL = ((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0))


@dataclass(frozen=True)
class Stage3CLossConfig:
    """Loss weights and physical thresholds for Stage 3C terrain refinement."""

    w_height: float = 1.0
    w_grad: float = 1.5
    w_multiscale_grad: float = 1.0
    w_laplacian: float = 0.15
    w_inner: float = 0.60
    w_inner_var: float = 1.0
    w_mesh_normal: float = 2.0
    w_hillshade: float = 2.5
    w_normal: float = 0.25
    w_steep_hinge: float = 1.0
    w_wdl_anchor: float = 0.5
    w_donor_seam: float = 1.5
    w_adv: float = 0.15
    w_fm: float = 2.0
    adv_start_epoch: int = 4
    steep_nz_max: float = 0.58
    walkable_nz_min: float = 0.62
    inner_clamp_yards: float = 12.0


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Spectral-Norm PatchGAN hinge discriminator loss."""
    real_term = nnf.relu(1.0 - real_logits.float()).mean()
    fake_term = nnf.relu(1.0 + fake_logits.float()).mean()
    return 0.5 * (real_term + fake_term)


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Spectral-Norm PatchGAN hinge generator loss."""
    return -fake_logits.float().mean()


def feature_matching_loss(
    real_feats: list[torch.Tensor],
    fake_feats: list[torch.Tensor],
) -> torch.Tensor:
    """Pix2PixHD discriminator intermediate feature matching L1 loss."""
    if not real_feats or len(real_feats) != len(fake_feats):
        raise ValueError(
            f"Expected non-empty feature lists of equal length, got "
            f"{len(real_feats)} and {len(fake_feats)}"
        )
    total = fake_feats[0].new_zeros((), dtype=torch.float32)
    for real_f, fake_f in zip(real_feats, fake_feats, strict=True):
        total = total + nnf.l1_loss(fake_f.float(), real_f.detach().float())
    return total / float(len(fake_feats))


def _local_patch_rms(x: torch.Tensor, patch_size: int = 8) -> torch.Tensor:
    """Compute local patch standard deviation (RMS contrast) over non-overlapping windows."""
    if x.shape[-2] >= patch_size and x.shape[-1] >= patch_size:
        mean = nnf.avg_pool2d(x, kernel_size=patch_size, stride=patch_size)
        mean_sq = nnf.avg_pool2d(x * x, kernel_size=patch_size, stride=patch_size)
        return torch.sqrt((mean_sq - mean * mean).clamp_min(0.0) + 1e-6)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    return torch.sqrt((x - mean).pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)


def _sobel_xy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute depthwise 3x3 Sobel X and Y responses with replicate padding."""
    ch = x.shape[1]
    kx = x.new_tensor(_SOBEL_X_KERNEL, dtype=torch.float32).reshape(1, 1, 3, 3) / 4.0
    ky = x.new_tensor(_SOBEL_Y_KERNEL, dtype=torch.float32).reshape(1, 1, 3, 3) / 4.0
    kx = kx.expand(ch, 1, 3, 3).contiguous()
    ky = ky.expand(ch, 1, 3, 3).contiguous()
    padded = nnf.pad(x.float(), (1, 1, 1, 1), mode="replicate")
    return nnf.conv2d(padded, kx, groups=ch), nnf.conv2d(padded, ky, groups=ch)


def _crop_interior(x: torch.Tensor, margin: int = 2) -> torch.Tensor:
    if x.shape[-2] > 2 * margin and x.shape[-1] > 2 * margin:
        return x[..., margin:-margin, margin:-margin]
    return x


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
    real_feats: list[torch.Tensor] | None = None,
    fake_feats: list[torch.Tensor] | None = None,
    use_adv: bool = False,
    ds: float = OUTER_CELL_SPACING_YARDS,
) -> dict[str, torch.Tensor]:
    """Compute float32 NaN-safe anti-play-doh geometric + 4-facet shading + adversarial losses."""
    c = cfg or Stage3CLossConfig()

    pred_outer = preds["outer_129"].float()
    pred_inner = preds["inner_dev_128"].float()
    pred_normal = preds["normal_256"].float()

    gt_outer = batch["gt_outer_129"].float()
    gt_inner_raw = batch["gt_inner_dev_128"].float()
    gt_inner = gt_inner_raw.clamp(-c.inner_clamp_yards, c.inner_clamp_yards)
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

    # 3. Discrete Laplacian curvature L1 (reduced weight to avoid blurring ridges)
    l_laplacian = nnf.l1_loss(
        _discrete_laplacian(pred_outer, ds),
        _discrete_laplacian(gt_outer, ds),
    )

    # 4. Explicit inner_128 detail L1 + 8x8 local patch RMS contrast matching
    pred_inner_int = _crop_interior(pred_inner, margin=2)
    gt_inner_int = _crop_interior(gt_inner, margin=2)
    l_inner_l1 = nnf.l1_loss(pred_inner_int * inv_ds, gt_inner_int * inv_ds)
    l_inner_var = nnf.l1_loss(
        _local_patch_rms(pred_inner, patch_size=8) * inv_ds,
        _local_patch_rms(gt_inner, patch_size=8) * inv_ds,
    )
    l_inner = l_inner_l1 + c.w_inner_var * l_inner_var

    # 5. Exact 4-facet ADT mesh normal cosine + L1 loss directly into outer_129 & inner_dev_128
    pred_facet_n = compute_adt_4facet_normals(pred_outer, pred_inner, ds=ds)
    gt_facet_n = compute_adt_4facet_normals(gt_outer, gt_inner, ds=ds)
    facet_dot = (pred_facet_n * gt_facet_n).sum(dim=2).clamp(-1.0, 1.0)
    l_mesh_normal = (1.0 - facet_dot).mean() + 0.5 * nnf.l1_loss(pred_facet_n, gt_facet_n)

    # 6. 4-direction 4-facet Lambertian hillshade L1 + Sobel-edge L1 + 8x8 local RMS contrast
    pred_hs_pf = render_4facet_per_facet_hillshades(pred_facet_n)
    gt_hs_pf = render_4facet_per_facet_hillshades(gt_facet_n)
    pred_hs = pred_hs_pf.mean(dim=1)
    gt_hs = gt_hs_pf.mean(dim=1)
    l_hs_pf = nnf.l1_loss(pred_hs_pf, gt_hs_pf)
    pred_sx, pred_sy = _sobel_xy(pred_hs)
    gt_sx, gt_sy = _sobel_xy(gt_hs)
    l_hs_edge = 0.5 * (nnf.l1_loss(pred_sx, gt_sx) + nnf.l1_loss(pred_sy, gt_sy))
    l_hs_contrast = nnf.l1_loss(
        _local_patch_rms(pred_hs, patch_size=8),
        _local_patch_rms(gt_hs, patch_size=8),
    )
    l_hillshade = l_hs_pf + l_hs_edge + l_hs_contrast

    # 7. Auxiliary normal_256 head loss (cosine + L1)
    dot = (pred_normal * gt_normal).sum(dim=1).clamp(-1.0, 1.0)
    l_normal = (1.0 - dot).mean() + 0.5 * nnf.l1_loss(pred_normal, gt_normal)

    # 8. Physical MPRR steepness hinge loss computed directly from predicted outer slopes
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

    # 9. WDL 17x17 outer vertex anchor L1 (masked by has_wdl)
    pred_wdl_17 = pred_outer[:, :, ::8, ::8]
    wdl_err_per_tile = (pred_wdl_17 - gt_wdl_17).abs().mean(dim=(1, 2, 3)) * inv_ds
    wdl_active_sum = w_flag.sum()
    if float(wdl_active_sum.detach().item()) > 0.0:
        l_wdl_anchor = (wdl_err_per_tile * w_flag).sum() / wdl_active_sum.clamp_min(1.0)
    else:
        l_wdl_anchor = pred_outer.new_zeros(())

    # 9b. Donor seam transition continuity loss (height L1 + outer gradient L1 on seam band)
    inp = batch.get("input")
    if isinstance(inp, torch.Tensor) and inp.ndim == 4 and inp.shape[1] >= 13:
        donor_mask_129 = nnf.interpolate(
            inp[:, 12:13].float(),
            size=pred_outer.shape[-2:],
            mode="bilinear",
            align_corners=True,
        ).clamp(0.0, 1.0)
        local_max = nnf.max_pool2d(donor_mask_129, kernel_size=3, stride=1, padding=1)
        local_min = -nnf.max_pool2d(-donor_mask_129, kernel_size=3, stride=1, padding=1)
        has_transition = (local_max - local_min) > 0.02
        partial_band = (donor_mask_129 > 0.05) & (donor_mask_129 < 0.95)
        raw_seam = ((partial_band & has_transition) | (has_transition & (local_max > 0.05))).float()
        seam_band = nnf.max_pool2d(raw_seam, kernel_size=5, stride=1, padding=2)
    else:
        seam_band = pred_outer.new_zeros(pred_outer.shape)

    seam_sum = seam_band.sum()
    if float(seam_sum.detach().item()) > 0.0:
        seam_h_err = (
            ((pred_outer - gt_outer).abs() * inv_ds * seam_band).sum() / seam_sum.clamp_min(1.0)
        )
        dx_p, dy_p = _outer_gradients(pred_outer, ds)
        dx_t, dy_t = _outer_gradients(gt_outer, ds)
        seam_x = 0.5 * (seam_band[:, :, :, :-1] + seam_band[:, :, :, 1:])
        seam_y = 0.5 * (seam_band[:, :, :-1, :] + seam_band[:, :, 1:, :])
        seam_gx = ((dx_p - dx_t).abs() * seam_x).sum() / seam_x.sum().clamp_min(1.0)
        seam_gy = ((dy_p - dy_t).abs() * seam_y).sum() / seam_y.sum().clamp_min(1.0)
        l_donor_seam = seam_h_err + 0.5 * (seam_gx + seam_gy)
    else:
        l_donor_seam = pred_outer.new_zeros(())

    # 10. Optional Hinge GAN generator loss + Pix2PixHD feature matching loss
    if use_adv and fake_logits is not None and c.w_adv > 0.0:
        l_adv = hinge_g_loss(fake_logits)
        adv_term = c.w_adv * l_adv
    else:
        l_adv = pred_outer.new_zeros(())
        adv_term = pred_outer.new_zeros(())

    if use_adv and real_feats is not None and fake_feats is not None and c.w_fm > 0.0:
        l_fm = feature_matching_loss(real_feats, fake_feats)
        fm_term = c.w_fm * l_fm
    else:
        l_fm = pred_outer.new_zeros(())
        fm_term = pred_outer.new_zeros(())

    total = (
        c.w_height * l_height
        + c.w_grad * l_grad
        + c.w_multiscale_grad * l_ms_grad
        + c.w_laplacian * l_laplacian
        + c.w_inner * l_inner
        + c.w_mesh_normal * l_mesh_normal
        + c.w_hillshade * l_hillshade
        + c.w_normal * l_normal
        + c.w_steep_hinge * l_steep_hinge
        + c.w_wdl_anchor * l_wdl_anchor
        + c.w_donor_seam * l_donor_seam
        + adv_term
        + fm_term
    )

    return {
        "total": total,
        "height": l_height,
        "grad": l_grad,
        "ms_grad": l_ms_grad,
        "laplacian": l_laplacian,
        "inner": l_inner,
        "mesh_normal": l_mesh_normal,
        "hillshade": l_hillshade,
        "normal": l_normal,
        "steep_hinge": l_steep_hinge,
        "wdl_anchor": l_wdl_anchor,
        "donor_seam": l_donor_seam,
        "adv": l_adv,
        "fm": l_fm,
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
    inner_clamp_yards: float = 12.0,
) -> dict[str, float]:
    """Compute Stage 3C terrain quality metrics on a single batch."""
    pred_h = preds["height_257"].detach().float()
    gt_h = batch["gt_height_257"].detach().float()
    pred_outer = preds["outer_129"].detach().float()
    gt_outer = batch["gt_outer_129"].detach().float()
    pred_inner = preds["inner_dev_128"].detach().float()
    gt_inner = batch["gt_inner_dev_128"].detach().float().clamp(-inner_clamp_yards, inner_clamp_yards)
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

    pred_inner_int = _crop_interior(pred_inner, margin=2)
    gt_inner_int = _crop_interior(gt_inner, margin=2)
    pred_inner_abs = float(pred_inner_int.abs().mean().item())
    gt_inner_abs = float(gt_inner_int.abs().mean().item())
    inner_dev_ratio = pred_inner_abs / max(gt_inner_abs, 1e-4)

    pred_hs_nw = render_4facet_hillshades(
        compute_adt_4facet_normals(pred_outer, pred_inner, ds=ds)
    )[:, 0]
    gt_hs_nw = render_4facet_hillshades(
        compute_adt_4facet_normals(gt_outer, gt_inner, ds=ds)
    )[:, 0]
    hillshade_corr = float(
        _batch_pearson_corr(pred_hs_nw.reshape(bsz, -1), gt_hs_nw.reshape(bsz, -1)).mean().item()
    )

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
        "hillshade_corr": hillshade_corr,
        "steep_recall": steep_recall,
    }


class Stage3CMetricTracker:
    """Accumulates exact corpus-wide Stage 3C validation metrics across batches."""

    def __init__(
        self,
        ds: float = OUTER_CELL_SPACING_YARDS,
        inner_clamp_yards: float = 12.0,
    ) -> None:
        self.ds = float(ds)
        self.inner_clamp_yards = float(inner_clamp_yards)
        self.count = 0
        self.loss_sums: dict[str, float] = {}
        self.mae_sum = 0.0
        self.h_corr_sum = 0.0
        self.slope_corr_sum = 0.0
        self.hillshade_corr_sum = 0.0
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
        gt_inner = (
            batch["gt_inner_dev_128"]
            .detach()
            .float()
            .clamp(-self.inner_clamp_yards, self.inner_clamp_yards)
        )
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

        pred_inner_int = _crop_interior(pred_inner, margin=2)
        gt_inner_int = _crop_interior(gt_inner, margin=2)
        self.pred_inner_abs_sum += float(pred_inner_int.abs().mean(dim=(1, 2, 3)).sum().item())
        self.gt_inner_abs_sum += float(gt_inner_int.abs().mean(dim=(1, 2, 3)).sum().item())

        pred_hs_nw = render_4facet_hillshades(
            compute_adt_4facet_normals(pred_outer, pred_inner, ds=self.ds)
        )[:, 0]
        gt_hs_nw = render_4facet_hillshades(
            compute_adt_4facet_normals(gt_outer, gt_inner, ds=self.ds)
        )[:, 0]
        self.hillshade_corr_sum += float(
            _batch_pearson_corr(pred_hs_nw.reshape(bsz, -1), gt_hs_nw.reshape(bsz, -1)).sum().item()
        )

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
            "hillshade_corr": self.hillshade_corr_sum / denom,
            "steep_recall": (
                self.steep_hits / self.steep_total if self.steep_total > 0.0 else 1.0
            ),
        }
        for k, v in self.loss_sums.items():
            out[f"loss_{k}"] = v / denom
        return out
