"""8-panel validation contact sheet renderer for intrinsic minimap decomposition."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from minimap_lab.losses import compose_shaded_srgb

PANEL_SIZE = 256
COL_HEADER_HEIGHT = 32
ROW_HEADER_HEIGHT = 24
SHADE_DISPLAY_MAX = 1.0

COLUMN_TITLES = (
    "Input",
    "Albedo GT",
    "Albedo Pred",
    "Shade GT",
    "Shade Pred",
    "Normal GT",
    "Normal Pred",
    "Recon A*S",
)


def _to_numpy(tensor_or_arr: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(tensor_or_arr, torch.Tensor):
        arr = tensor_or_arr.detach().float().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_arr, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)


def _rgb_panel(chw: torch.Tensor | np.ndarray) -> Image.Image:
    arr = _to_numpy(chw)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr, 0.0, 1.0)
    img = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if img.size != (PANEL_SIZE, PANEL_SIZE):
        img = img.resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _shade_panel(chw: torch.Tensor | np.ndarray) -> Image.Image:
    arr = _to_numpy(chw)
    if arr.ndim == 3:
        arr = arr[0]
    norm = np.clip(arr / SHADE_DISPLAY_MAX, 0.0, 1.0)
    gray = (norm * 255.0 + 0.5).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (PANEL_SIZE, PANEL_SIZE):
        img = img.resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _normal_panel(chw: torch.Tensor | np.ndarray) -> Image.Image:
    arr = _to_numpy(chw)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    vis = np.clip(arr * 0.5 + 0.5, 0.0, 1.0)
    img = Image.fromarray((vis * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if img.size != (PANEL_SIZE, PANEL_SIZE):
        img = img.resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _compute_fallback_ang(normal_pred: np.ndarray, normal_gt: np.ndarray) -> float:
    dot = np.clip(np.sum(normal_pred * normal_gt, axis=0), -1.0, 1.0)
    return float(np.mean(np.arccos(dot)) * (180.0 / math.pi))


def _compute_fallback_shade_r(shade_pred: np.ndarray, shade_gt: np.ndarray) -> float:
    a = shade_pred.reshape(-1).astype(np.float64)
    b = shade_gt.reshape(-1).astype(np.float64)
    a0 = a - a.mean()
    b0 = b - b.mean()
    sa = float(np.sqrt(np.mean(a0 * a0)))
    sb = float(np.sqrt(np.mean(b0 * b0)))
    if sa <= 1e-5 or sb <= 1e-5:
        return 0.0
    return float(np.clip(np.mean(a0 * b0) / (sa * sb), -1.0, 1.0))


def save_validation_contact_sheet(
    samples: Sequence[dict[str, Any]],
    out_path: str | Path,
    max_tiles: int = 8,
) -> Path:
    """Render up to max_tiles validation samples into an 8-column PNG contact sheet."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    selected = list(samples[: max(0, max_tiles)])
    num_cols = len(COLUMN_TITLES)
    width = num_cols * PANEL_SIZE
    row_stride = ROW_HEADER_HEIGHT + PANEL_SIZE
    height = COL_HEADER_HEIGHT + max(len(selected), 1) * row_stride

    canvas = Image.new("RGB", (width, height), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Column header bar
    draw.rectangle([0, 0, width, COL_HEADER_HEIGHT], fill=(28, 32, 40))
    for col_idx, title in enumerate(COLUMN_TITLES):
        x0 = col_idx * PANEL_SIZE
        draw.text((x0 + 8, 10), title, fill=(235, 240, 248), font=font)
        if col_idx > 0:
            draw.line([(x0, 0), (x0, height)], fill=(45, 50, 60), width=1)

    if not selected:
        draw.text((12, COL_HEADER_HEIGHT + 8), "No validation tiles available.", fill=(200, 200, 200), font=font)
    else:
        for row_idx, sample in enumerate(selected):
            y_bar = COL_HEADER_HEIGHT + row_idx * row_stride
            y_img = y_bar + ROW_HEADER_HEIGHT

            tile_id = str(sample.get("tile_id", f"tile_{row_idx}"))
            albedo_pred = _to_numpy(sample["albedo_pred"])
            shade_pred = _to_numpy(sample["shade_pred"])
            normal_pred = _to_numpy(sample["normal_pred"])
            normal_gt = _to_numpy(sample["normal_gt"])
            shade_gt = _to_numpy(sample["shade_gt"])

            ang = sample.get("normal_ang_deg")
            if ang is None or not math.isfinite(float(ang)):
                ang = _compute_fallback_ang(normal_pred, normal_gt)
            sh_r = sample.get("shade_pearson_r")
            if sh_r is None or not math.isfinite(float(sh_r)):
                sh_r = _compute_fallback_shade_r(shade_pred, shade_gt)

            draw.rectangle([0, y_bar, width, y_img], fill=(24, 27, 34))
            label = f"{tile_id}   |   ang={float(ang):.1f}\u00b0   |   sh_r={float(sh_r):.3f}"
            draw.text((8, y_bar + 6), label, fill=(220, 228, 240), font=font)

            amb_val = float(sample.get("ambient", 0.25))
            recon = compose_shaded_srgb(
                torch.from_numpy(albedo_pred),
                torch.from_numpy(shade_pred),
                amb_val,
            ).numpy()
            panels = (
                _rgb_panel(sample["input"]),
                _rgb_panel(sample["albedo_gt"]),
                _rgb_panel(albedo_pred),
                _shade_panel(shade_gt),
                _shade_panel(shade_pred),
                _normal_panel(normal_gt),
                _normal_panel(normal_pred),
                _rgb_panel(recon),
            )
            for col_idx, panel in enumerate(panels):
                canvas.paste(panel, (col_idx * PANEL_SIZE, y_img))

    tmp_path = dest.with_name(dest.name + ".tmp")
    canvas.save(tmp_path, format="PNG")
    os.replace(tmp_path, dest)
    return dest
