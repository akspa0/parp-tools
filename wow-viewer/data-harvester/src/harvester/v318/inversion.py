"""Deterministic photometric inversion for Spec 318 (amendment 2026-12-15).

The authored minimap is albedo × baked hillshade (LIT / Light DBC at a capture
hour). This module inverts the KNOWN differentiable hillshade forward model to
recover height, instead of asking a network to rediscover the lighting model.

Pieces reused (all already in the repo):
- ``harvester.v50.terrain_lighting_torch.render_hillshade_torch`` — height → normals → Lambert
- ``harvester.v50.terrain_lighting_torch.fit_affine_shading_torch`` — per-tile gain/ambient
- ``harvester.v60.minimap_lighting_solver.solve_minimap_lighting`` — lighting parameter fit
- ``harvester.v316.object_masks`` — MDDF/MODF footprints to mask objects out of the minimap
- ``harvester.v60.wdl_refiner.refine_heightmap`` — WDL fan as the initial condition
- ``harvester.v318.model.restore_anchors`` — 545 WDL anchors as hard constraints

No neural network is trained here. The learned ONNX model remains a bounded
residual refiner for tiles where inversion does not converge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from harvester.v50.terrain_lighting_torch import (
    fit_affine_shading_torch,
    render_hillshade_torch,
    shape_loss,
    sun_vector_torch,
    total_variation_loss,
)
from harvester.v60.wdl_refiner import refine_heightmap

from .model import GRID, restore_anchors


@dataclass(frozen=True)
class InversionResult:
    height_257: np.ndarray
    photometric_mae: float
    final_loss: float
    converged: bool
    iterations: int
    lighting: dict[str, float]


@dataclass(frozen=True)
class LightingChoice:
    azimuth_deg: float
    elevation_deg: float
    photometric_mae: float
    converged: bool


def infer_lighting(
    target_luma: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    *,
    fan_weight: float = 0.02,
    iterations: int = 120,
    azimuths: tuple[float, ...] = (0, 45, 90, 135, 180, 225, 270, 315),
    elevations: tuple[float, ...] = (25, 45, 65),
    device: str = "auto",
) -> LightingChoice:
    """Pick the lighting that best explains the minimap shading.

    This is a deterministic grid search over the known forward model, not a
    learned estimate. It replaces the guessed 45/45 with a per-tile choice and
    is the cheap stand-in for the C# MinimapShadingMatch / Light DBC path until
    that provenance is wired into the corpus.
    """
    best: LightingChoice | None = None
    for az in azimuths:
        for el in elevations:
            res = invert_shading(
                target_luma, outer, inner,
                azimuth_deg=az, elevation_deg=el,
                iterations=iterations, fan_weight=fan_weight, device=device,
            )
            choice = LightingChoice(az, el, res.photometric_mae, res.converged)
            if best is None or choice.photometric_mae < best.photometric_mae:
                best = choice
    assert best is not None
    return best


def clean_minimap_luma(
    minimap_rgb: np.ndarray,
    object_mask: np.ndarray | None = None,
    shadow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a terrain-only luma target in [0, 1].

    Object footprints are replaced by the local median so roofs/doodads do not
    drive the inversion. MCSH shadow mask, when supplied, is applied as a
    visibility multiplier (1 - mask) before normalisation.
    """
    rgb = np.asarray(minimap_rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError(f"minimap_rgb must be HxWx3, got {rgb.shape}")
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    if luma.max() > 1.0:
        luma = luma / 255.0
    if object_mask is not None:
        mask = np.asarray(object_mask, dtype=bool)
        if mask.shape == luma.shape and mask.any():
            # Replace object footprints with the median of SURROUNDING terrain.
            # A local median filter is unreliable when the footprint is larger
            # than the filter radius (a roof fills the whole window).
            valid = luma[~mask]
            fill = float(np.median(valid)) if valid.size else 0.5
            luma = np.where(mask, fill, luma)
    if shadow_mask is not None:
        sm = np.asarray(shadow_mask, dtype=np.float32)
        if sm.shape == luma.shape:
            luma = luma * (1.0 - np.clip(sm, 0.0, 1.0))
    return np.clip(luma, 0.0, 1.0).astype(np.float32)


def invert_shading(
    target_luma: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    *,
    azimuth_deg: float = 45.0,
    elevation_deg: float = 45.0,
    iterations: int = 300,
    lr: float = 0.02,
    tv_weight: float = 0.002,
    fan_weight: float = 0.0,
    shape_weight: float = 0.0,
    device: str = "auto",
) -> InversionResult:
    """Optimise a 257x257 height field whose hillshade matches ``target_luma``.

    The WDL fan is the initial condition; the 545 WDL anchors are restored after
    every optimizer step (hard constraints). The affine gain/ambient is refit
    each iteration so albedo brightness does not bias the shape fit.
    """
    target = np.asarray(target_luma, dtype=np.float32)
    if target.shape == (GRID - 1, GRID - 1):
        # Authored minimaps are 256x256; the dense height lattice is 257x257.
        target = np.pad(target, ((0, 1), (0, 1)), mode="edge")
    if target.shape != (GRID, GRID):
        raise ValueError(f"target_luma must be ({GRID},{GRID}) or 256x256, got {target.shape}")
    outer = np.asarray(outer, dtype=np.float64)
    inner = np.asarray(inner, dtype=np.float64)
    fan = np.asarray(refine_heightmap(outer, inner), dtype=np.float32)
    dev = "cuda" if device == "auto" and torch.cuda.is_available() else (
        "cpu" if device == "auto" else device
    )
    t = torch.from_numpy(target).unsqueeze(0).unsqueeze(0).to(dev)
    h = torch.from_numpy(fan).unsqueeze(0).unsqueeze(0).to(dev).clone()
    h = torch.nn.Parameter(h)
    fan_t = torch.from_numpy(fan).unsqueeze(0).unsqueeze(0).to(dev)
    light = sun_vector_torch(azimuth_deg, elevation_deg, device=torch.device(dev))
    opt = torch.optim.Adam([h], lr=lr)
    final_loss = float("inf")
    for _ in range(iterations):
        opt.zero_grad(set_to_none=True)
        shade = render_hillshade_torch(h, light)
        gain, ambient = fit_affine_shading_torch(shade, t)
        fitted = gain * shade + ambient
        data = torch.nn.functional.l1_loss(fitted, t)
        # Shape term: scale-and-shift invariant correlation of the shading
        # pattern. It ignores absolute brightness (albedo) and drives relief.
        shape = shape_loss(shade, t) if shape_weight > 0.0 else torch.tensor(0.0, device=dev)
        # Fan attraction: the WDL fan is the smooth, anchored prior. Without it
        # the inverse problem is underdetermined and the height grows rough.
        fan_pull = torch.nn.functional.mse_loss(h, fan_t)
        loss = (
            (1.0 - shape_weight) * data
            + shape_weight * shape
            + tv_weight * total_variation_loss(h)
            + fan_weight * fan_pull
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            h.data.clamp_(float(fan.min()) - 50.0, float(fan.max()) + 50.0)
            restored = restore_anchors(h.data[0, 0].cpu().numpy(), outer, inner)
            h.data[0, 0] = torch.from_numpy(restored).to(dev)
        final_loss = float(loss.item())
    height = restore_anchors(h.detach()[0, 0].cpu().numpy(), outer, inner)
    with torch.no_grad():
        shade = render_hillshade_torch(
            torch.from_numpy(height).unsqueeze(0).unsqueeze(0).to(dev), light
        )
        gain, ambient = fit_affine_shading_torch(shade, t)
        mae = float(torch.nn.functional.l1_loss(gain * shade + ambient, t).item())
    return InversionResult(
        height_257=height.astype(np.float32),
        photometric_mae=mae,
        final_loss=final_loss,
        converged=mae < 0.12,
        iterations=iterations,
        lighting={"azimuth_deg": azimuth_deg, "elevation_deg": elevation_deg},
    )
