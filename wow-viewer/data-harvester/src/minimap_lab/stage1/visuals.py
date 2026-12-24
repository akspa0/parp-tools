"""6-panel validation contact sheet renderer for Stage 1 Canonicalizer."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PANEL_SIZE = 256
COL_HEADER_HEIGHT = 32
ROW_HEADER_HEIGHT = 24

COLUMN_TITLES = (
    "i_real",
    "i_clean GT",
    "i_clean Pred",
    "m_obj GT",
    "m_obj Pred",
    "m_water Pred",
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


def _mask_panel(chw: torch.Tensor | np.ndarray) -> Image.Image:
    arr = _to_numpy(chw)
    if arr.ndim == 3:
        arr = arr[0]
    norm = np.clip(arr, 0.0, 1.0)
    gray = (norm * 255.0 + 0.5).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (PANEL_SIZE, PANEL_SIZE):
        img = img.resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _compute_fallback_psnr(clean_pred: np.ndarray, clean_gt: np.ndarray) -> float:
    mse = float(np.mean((clean_pred - clean_gt) ** 2))
    return float(10.0 * math.log10(1.0 / max(mse, 1e-10)))


def _compute_fallback_iou(mask_pred: np.ndarray, mask_gt: np.ndarray, threshold: float = 0.5) -> float:
    pred_bin = mask_pred >= threshold
    gt_bin = mask_gt >= threshold
    union = int(np.sum(pred_bin | gt_bin))
    if union == 0:
        return 1.0
    inter = int(np.sum(pred_bin & gt_bin))
    return float(inter) / float(union)


def save_stage1_contact_sheet(
    samples: Sequence[dict[str, Any]],
    out_path: str | Path,
    max_tiles: int = 8,
) -> Path:
    """Render up to max_tiles Stage 1 validation samples into a 6-column PNG contact sheet."""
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

    draw.rectangle([0, 0, width, COL_HEADER_HEIGHT], fill=(28, 32, 40))
    for col_idx, title in enumerate(COLUMN_TITLES):
        x0 = col_idx * PANEL_SIZE
        draw.text((x0 + 8, 10), title, fill=(235, 240, 248), font=font)
        if col_idx > 0:
            draw.line([(x0, 0), (x0, height)], fill=(45, 50, 60), width=1)

    if not selected:
        draw.text(
            (12, COL_HEADER_HEIGHT + 8),
            "No Stage 1 validation tiles available.",
            fill=(200, 200, 200),
            font=font,
        )
    else:
        for row_idx, sample in enumerate(selected):
            y_bar = COL_HEADER_HEIGHT + row_idx * row_stride
            y_img = y_bar + ROW_HEADER_HEIGHT

            tile_id = str(sample.get("tile_id", f"tile_{row_idx}"))
            clean_gt = _to_numpy(sample["i_clean_gt"])
            clean_pred = _to_numpy(sample["i_clean_pred"])
            obj_gt = _to_numpy(sample["m_obj_gt"])
            obj_pred = _to_numpy(sample["m_obj_pred"])
            water_pred = _to_numpy(sample["m_water_pred"])

            psnr = sample.get("clean_psnr")
            if psnr is None or not math.isfinite(float(psnr)):
                psnr = _compute_fallback_psnr(clean_pred, clean_gt)

            obj_iou = sample.get("obj_iou")
            if obj_iou is None or not math.isfinite(float(obj_iou)):
                obj_iou = _compute_fallback_iou(obj_pred, obj_gt)

            water_iou = sample.get("water_iou")
            if water_iou is None or not math.isfinite(float(water_iou)):
                water_gt_raw = sample.get("m_water_gt")
                if water_gt_raw is not None:
                    water_iou = _compute_fallback_iou(water_pred, _to_numpy(water_gt_raw))
                else:
                    water_iou = float("nan")

            draw.rectangle([0, y_bar, width, y_img], fill=(24, 27, 34))
            water_str = f"{float(water_iou):.3f}" if math.isfinite(float(water_iou)) else "n/a"
            label = (
                f"{tile_id}   |   clean_psnr={float(psnr):.2f} dB   |   "
                f"obj_iou={float(obj_iou):.3f}   |   water_iou={water_str}"
            )
            draw.text((8, y_bar + 6), label, fill=(220, 228, 240), font=font)

            panels = (
                _rgb_panel(sample["i_real"]),
                _rgb_panel(clean_gt),
                _rgb_panel(clean_pred),
                _mask_panel(obj_gt),
                _mask_panel(obj_pred),
                _mask_panel(water_pred),
            )
            for col_idx, panel in enumerate(panels):
                canvas.paste(panel, (col_idx * PANEL_SIZE, y_img))

    tmp_path = dest.with_name(dest.name + ".tmp")
    canvas.save(tmp_path, format="PNG")
    os.replace(tmp_path, dest)
    return dest
