"""Evaluation metrics accumulator for intrinsic minimap decomposition."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as nnf

from minimap_lab.losses import compose_shaded_srgb

_FLAT_STD_THRESHOLD = 1e-5


def _pearson_r_np(a: np.ndarray, b: np.ndarray) -> float | None:
    a_flat = a.reshape(-1).astype(np.float64, copy=False)
    b_flat = b.reshape(-1).astype(np.float64, copy=False)
    a_zero = a_flat - a_flat.mean()
    b_zero = b_flat - b_flat.mean()
    a_std = float(np.sqrt(np.mean(a_zero * a_zero)))
    b_std = float(np.sqrt(np.mean(b_zero * b_zero)))
    if a_std <= _FLAT_STD_THRESHOLD or b_std <= _FLAT_STD_THRESHOLD:
        return None
    r = float(np.mean(a_zero * b_zero) / (a_std * b_std))
    return float(np.clip(r, -1.0, 1.0))


def _high_pass_box9(tensor_1hw: torch.Tensor) -> torch.Tensor:
    """Apply replicate-padded 9x9 box high-pass filter to a (1, H, W) tensor."""
    x = tensor_1hw.float().unsqueeze(0)
    padded = nnf.pad(x, (4, 4, 4, 4), mode="replicate")
    low = nnf.avg_pool2d(padded, kernel_size=9, stride=1)
    return (x - low).squeeze(0)


def compute_tile_metrics(
    pred_albedo: torch.Tensor,
    pred_shade: torch.Tensor,
    pred_normal: torch.Tensor,
    gt_albedo: torch.Tensor,
    gt_shade: torch.Tensor,
    gt_normal: torch.Tensor,
    inp: torch.Tensor,
    water_mask: torch.Tensor,
    ambient: float = 0.25,
) -> dict[str, float]:
    """Compute per-tile evaluation metrics on single (C, H, W) tensors."""
    pa = pred_albedo.detach().float().cpu()
    ps = pred_shade.detach().float().cpu()
    pn = pred_normal.detach().float().cpu()
    ga = gt_albedo.detach().float().cpu()
    gs = gt_shade.detach().float().cpu()
    gn = gt_normal.detach().float().cpu()
    x_in = inp.detach().float().cpu()
    wm = water_mask.detach().float().cpu()

    albedo_l1 = float((pa - ga).abs().mean().item())
    albedo_mse = float(((pa - ga) ** 2).mean().item())
    albedo_psnr = float(10.0 * math.log10(1.0 / max(albedo_mse, 1e-10)))

    shade_l1 = float((ps - gs).abs().mean().item())
    shade_r = _pearson_r_np(ps.numpy(), gs.numpy())

    ps_hp = _high_pass_box9(ps)
    gs_hp = _high_pass_box9(gs)
    shade_hp_r = _pearson_r_np(ps_hp.numpy(), gs_hp.numpy())

    dot = (pn * gn).sum(dim=0).clamp(-1.0, 1.0)
    ang_deg = float((torch.acos(dot) * (180.0 / math.pi)).mean().item())

    dry = (1.0 - wm).clamp(0.0, 1.0)
    if float(dry.sum().item()) < 1.0:
        dry = torch.ones_like(dry)
    recon = compose_shaded_srgb(pa, ps, ambient)
    phys_recon_l1 = float(((recon - x_in).abs() * dry).sum().item() / max(float(dry.sum().item()) * 3.0, 1.0))

    return {
        "albedo_l1": albedo_l1,
        "albedo_psnr": albedo_psnr,
        "shade_l1": shade_l1,
        "shade_pearson_r": float("nan") if shade_r is None else shade_r,
        "shade_hp_r": float("nan") if shade_hp_r is None else shade_hp_r,
        "normal_ang_deg": ang_deg,
        "phys_recon_l1": phys_recon_l1,
    }


class MetricTracker:
    """Streaming accumulator for intrinsic decomposition validation and training metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tile_count = 0
        self._sum_albedo_l1 = 0.0
        self._sum_albedo_psnr = 0.0
        self._sum_shade_l1 = 0.0
        self._sum_normal_ang_deg = 0.0
        self._sum_phys_recon_l1 = 0.0

        self._sum_shade_r = 0.0
        self._count_shade_r = 0
        self._sum_shade_hp_r = 0.0
        self._count_shade_hp_r = 0

        self._loss_sums: dict[str, float] = {}
        self._loss_weight_sum = 0.0

    def update(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, Any],
        loss_dict: dict[str, torch.Tensor] | None = None,
    ) -> list[dict[str, float]]:
        """Update running accumulators for a batch and return per-tile metric dicts."""
        bsz = int(preds["albedo"].shape[0])
        per_tile: list[dict[str, float]] = []

        amb_batch = batch.get("ambient")
        for idx in range(bsz):
            amb_val = float(amb_batch[idx].detach().item()) if isinstance(amb_batch, torch.Tensor) else 0.25
            tm = compute_tile_metrics(
                pred_albedo=preds["albedo"][idx],
                pred_shade=preds["shade"][idx],
                pred_normal=preds["normal"][idx],
                gt_albedo=batch["albedo"][idx],
                gt_shade=batch["shade"][idx],
                gt_normal=batch["normal"][idx],
                inp=batch["input"][idx],
                water_mask=batch["water_mask"][idx],
                ambient=amb_val,
            )
            per_tile.append(tm)
            self._tile_count += 1
            self._sum_albedo_l1 += tm["albedo_l1"]
            self._sum_albedo_psnr += tm["albedo_psnr"]
            self._sum_shade_l1 += tm["shade_l1"]
            self._sum_normal_ang_deg += tm["normal_ang_deg"]
            self._sum_phys_recon_l1 += tm["phys_recon_l1"]

            if math.isfinite(tm["shade_pearson_r"]):
                self._sum_shade_r += tm["shade_pearson_r"]
                self._count_shade_r += 1
            if math.isfinite(tm["shade_hp_r"]):
                self._sum_shade_hp_r += tm["shade_hp_r"]
                self._count_shade_hp_r += 1

        if loss_dict is not None:
            self._loss_weight_sum += float(bsz)
            for key, val in loss_dict.items():
                scalar = float(val.detach().item())
                self._loss_sums[key] = self._loss_sums.get(key, 0.0) + scalar * float(bsz)

        return per_tile

    def compute(self) -> dict[str, float]:
        """Return averaged metrics dictionary."""
        denom = max(self._tile_count, 1)
        result: dict[str, float] = {
            "albedo_l1": self._sum_albedo_l1 / denom,
            "albedo_psnr": self._sum_albedo_psnr / denom,
            "shade_l1": self._sum_shade_l1 / denom,
            "shade_pearson_r": (
                self._sum_shade_r / self._count_shade_r if self._count_shade_r > 0 else 0.0
            ),
            "shade_hp_r": (
                self._sum_shade_hp_r / self._count_shade_hp_r if self._count_shade_hp_r > 0 else 0.0
            ),
            "normal_ang_deg": self._sum_normal_ang_deg / denom,
            "phys_recon_l1": self._sum_phys_recon_l1 / denom,
        }
        if self._loss_weight_sum > 0.0:
            for key, total in self._loss_sums.items():
                result[f"loss_{key}"] = total / self._loss_weight_sum
        return result
