"""Mask inpainting for Spec 317 (T017).

Masked object pixels are removed from the minimap before the depth estimate. The
primary path is the Qwen-Image-Edit (or moss-image) edit model through ComfyUI:
the model edits the image and the result is composited back through the mask
(``ImageCompositeMasked``). When ComfyUI is unavailable the deterministic
``multiscale_laplacian_inpaint`` fallback runs instead
(contracts/height-estimate.md §4, ADR 317 D11).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from harvester.v60.minimap_shadow_stripper import multiscale_laplacian_inpaint

from .comfy import ComfyClient, ComfyUnavailableError

MASK_THRESHOLD = 0.5
DEFAULT_INPAINT_PROMPT = (
    "Remove the object inside the masked region and fill it with continuous terrain "
    "that matches the surrounding ground, lighting and texture."
)


class InpaintError(ValueError):
    """An inpaint input violates the Spec 317 contract."""


def _resize_mask(mask: Any, shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(mask, dtype=np.float32)
    if values.ndim != 2:
        raise InpaintError(f"mask must be 2-D, got {values.shape}")
    if values.shape == shape:
        return values
    factors = (shape[0] / values.shape[0], shape[1] / values.shape[1])
    resized = zoom(values, factors, order=0)
    return np.ascontiguousarray(resized[: shape[0], : shape[1]], dtype=np.float32)


def inpaint_image(
    image: Any,
    mask: Any,
    *,
    comfy: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """Inpaint masked cells; return ``(image, path)``.

    ``image`` may be ``HxWx3`` (minimap) or ``HxW`` (depth). ``path`` is ``"none"``
    (no masked cells), ``"comfyui"`` (the edit-model workflow ran) or
    ``"laplacian"`` (the deterministic fallback).
    """
    values = np.asarray(image, dtype=np.float32)
    if values.ndim not in (2, 3):
        raise InpaintError(f"image must be 2-D or 3-D, got {values.shape}")
    is_2d = values.ndim == 2
    rgb = np.stack([values, values, values], axis=-1) if is_2d else values
    mask_values = _resize_mask(mask, rgb.shape[:2])
    if not np.any(mask_values > MASK_THRESHOLD):
        return values, "none"

    if comfy is not None:
        try:
            edited = np.asarray(comfy(rgb, mask_values), dtype=np.float32)
            if edited.shape[:2] != rgb.shape[:2]:
                raise InpaintError(f"inpaint output shape {edited.shape} != {rgb.shape}")
            return (edited.mean(axis=2) if is_2d else edited), "comfyui"
        except ComfyUnavailableError:
            pass
    filled = multiscale_laplacian_inpaint(rgb, mask_values)
    return (filled.mean(axis=2) if is_2d else filled), "laplacian"


def inpaint_depth(depth: Any, mask: Any, *, comfy=None) -> tuple[np.ndarray, str]:
    """Backward-compatible depth-only wrapper over :func:`inpaint_image`."""
    return inpaint_image(depth, mask, comfy=comfy)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if float(values.max()) <= 1.0:
        values = values * 255.0
    return np.clip(values, 0.0, 255.0).astype(np.uint8)


def make_comfy_inpaint(
    client: ComfyClient,
    workflow: dict[str, Any],
    work_dir: str | Path,
    *,
    prompt: str = DEFAULT_INPAINT_PROMPT,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Build a ``(image, mask) -> image`` callable backed by the edit-model workflow."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    def _inpaint(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        values = np.asarray(image, dtype=np.float32)
        if values.ndim == 2:
            values = np.stack([values, values, values], axis=-1)
        image_path = work / "inpaint_image.png"
        mask_path = work / "inpaint_mask.png"
        Image.fromarray(_to_uint8(values), mode="RGB").save(image_path)
        mask_u8 = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0) * 255.0
        Image.fromarray(mask_u8.astype(np.uint8), mode="L").save(mask_path)
        return client.inpaint(image_path, mask_path, workflow, prompt=prompt)

    return _inpaint
