"""Dataset discovery, deterministic splits, and tensor loading for C# FactorExportWriter packs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image
from torch.utils.data import Dataset

TILE_SIZE = 256
_DEFAULT_LIGHT_RAW = (0.56, 0.56, 0.60)
_DEFAULT_LIGHT_NORM = math.sqrt(sum(v * v for v in _DEFAULT_LIGHT_RAW))
DEFAULT_LIGHT_DIR: tuple[float, float, float] = (
    _DEFAULT_LIGHT_RAW[0] / _DEFAULT_LIGHT_NORM,
    _DEFAULT_LIGHT_RAW[1] / _DEFAULT_LIGHT_NORM,
    _DEFAULT_LIGHT_RAW[2] / _DEFAULT_LIGHT_NORM,
)
DEFAULT_AMBIENT = 0.25


@dataclass(frozen=True)
class TileRecord:
    """Metadata and file paths for a single exported intrinsic factor tile."""

    tile_id: str
    tile_dir: Path
    input_path: Path
    albedo_path: Path
    shade_path: Path
    normal_path: Path
    water_mask_path: Path | None
    obj_mask_path: Path | None
    meta_path: Path
    light_dir: tuple[float, float, float]
    ambient: float


def _parse_light_dir(meta: dict[str, Any]) -> tuple[float, float, float]:
    raw = meta.get("light_direction")
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError):
            return DEFAULT_LIGHT_DIR
        if all(math.isfinite(v) for v in vals):
            norm = math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2)
            if norm > 1e-6:
                return (vals[0] / norm, vals[1] / norm, vals[2] / norm)
    return DEFAULT_LIGHT_DIR


def _parse_ambient(meta: dict[str, Any]) -> float:
    raw_color = meta.get("ambient_color")
    if isinstance(raw_color, (list, tuple)) and len(raw_color) >= 1:
        try:
            vals = [float(v) for v in raw_color]
        except (TypeError, ValueError):
            vals = []
        if vals and all(math.isfinite(v) for v in vals):
            return float(np.clip(sum(vals) / len(vals), 0.0, 2.0))

    raw_scalar = meta.get("ambient")
    if isinstance(raw_scalar, (int, float)) and math.isfinite(float(raw_scalar)):
        return float(np.clip(float(raw_scalar), 0.0, 2.0))
    return DEFAULT_AMBIENT


def _resolve_tile_id(meta: dict[str, Any], tile_dir: Path, root: Path) -> str:
    map_name = meta.get("map")
    tile_x = meta.get("tile_x")
    tile_y = meta.get("tile_y")
    if (
        isinstance(map_name, str)
        and map_name.strip()
        and isinstance(tile_x, int)
        and isinstance(tile_y, int)
    ):
        return f"{map_name.strip()}/{tile_x}_{tile_y}"

    try:
        rel = tile_dir.resolve().relative_to(root.resolve()).as_posix()
        if rel and rel != ".":
            return rel
    except ValueError:
        pass
    return tile_dir.name


def discover_tiles(
    data_roots: Sequence[str | Path],
    input_mode: str = "clean",
) -> list[TileRecord]:
    """Recursively discover valid factor-pack tile folders across one or more roots."""
    if input_mode not in ("clean", "real"):
        raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'clean' or 'real'.")

    input_filename = "i_clean.png" if input_mode == "clean" else "i_real.png"
    records: list[TileRecord] = []
    seen_dirs: set[Path] = set()

    for root_raw in data_roots:
        root = Path(root_raw)
        if not root.exists():
            raise FileNotFoundError(f"Data root does not exist: {root}")

        meta_files = sorted(root.rglob("meta.json"))
        for meta_path in meta_files:
            tile_dir = meta_path.parent
            resolved_dir = tile_dir.resolve()
            if resolved_dir in seen_dirs:
                continue

            input_path = tile_dir / input_filename
            albedo_path = tile_dir / "a_albedo.png"
            shade_path = tile_dir / "s_shade.npy"
            normal_path = tile_dir / "n_mcnr.npy"
            if not (
                input_path.is_file()
                and albedo_path.is_file()
                and shade_path.is_file()
                and normal_path.is_file()
            ):
                continue

            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict):
                continue

            water_candidate = tile_dir / "m_water.png"
            obj_candidate = tile_dir / "m_obj.png"
            seen_dirs.add(resolved_dir)
            records.append(
                TileRecord(
                    tile_id=_resolve_tile_id(meta, tile_dir, root),
                    tile_dir=tile_dir,
                    input_path=input_path,
                    albedo_path=albedo_path,
                    shade_path=shade_path,
                    normal_path=normal_path,
                    water_mask_path=water_candidate if water_candidate.is_file() else None,
                    obj_mask_path=obj_candidate if obj_candidate.is_file() else None,
                    meta_path=meta_path,
                    light_dir=_parse_light_dir(meta),
                    ambient=_parse_ambient(meta),
                )
            )

    records.sort(key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    return records


def _hash_unit_interval(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_tiles(
    tiles: Sequence[TileRecord],
    val_fraction: float = 0.1,
    overfit_n: int = 0,
) -> tuple[list[TileRecord], list[TileRecord]]:
    """Deterministically split tiles by SHA-256 of tile_id so splits never drift."""
    ordered = sorted(tiles, key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    if not ordered:
        return [], []

    if overfit_n > 0:
        subset = ordered[:overfit_n]
        return list(subset), list(subset)

    if len(ordered) == 1:
        return list(ordered), list(ordered)

    val_fraction = float(np.clip(val_fraction, 0.0, 1.0))
    scored = [(_hash_unit_interval(tile.tile_id), idx, tile) for idx, tile in enumerate(ordered)]
    train_items: list[tuple[float, int, TileRecord]] = []
    val_items: list[tuple[float, int, TileRecord]] = []

    for item in scored:
        if item[0] < val_fraction:
            val_items.append(item)
        else:
            train_items.append(item)

    if not val_items and val_fraction > 0.0:
        min_item = min(train_items, key=lambda x: (x[0], x[1]))
        train_items.remove(min_item)
        val_items.append(min_item)
    elif not train_items:
        max_item = max(val_items, key=lambda x: (x[0], x[1]))
        val_items.remove(max_item)
        train_items.append(max_item)

    train_tiles = [item[2] for item in sorted(train_items, key=lambda x: x[1])]
    val_tiles = [item[2] for item in sorted(val_items, key=lambda x: x[1])]
    return train_tiles, val_tiles


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _load_single_channel_mask(path: Path | None) -> torch.Tensor:
    if path is None:
        return torch.zeros((1, TILE_SIZE, TILE_SIZE), dtype=torch.float32)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        # Water coverage is stored in the R channel; object mask is grayscale R=G=B.
        arr = np.asarray(rgb, dtype=np.float32)[..., 0] / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr[None, :, :]))


def _load_shade_tensor(path: Path) -> torch.Tensor:
    arr = np.load(path).astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D shade array in {path}, got shape {arr.shape}")

    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, None).astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(arr[None, :, :]))
    if tensor.shape[-2:] != (TILE_SIZE, TILE_SIZE):
        tensor = nnf.interpolate(
            tensor.unsqueeze(0),
            size=(TILE_SIZE, TILE_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return tensor


def _load_normal_tensor(path: Path) -> torch.Tensor:
    arr = np.load(path).astype(np.float32, copy=False)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected (H, W, 3) normal array in {path}, got shape {arr.shape}")

    arr = np.where(np.isfinite(arr), arr, 0.0)
    if arr.shape[0] == TILE_SIZE + 1 and arr.shape[1] == TILE_SIZE + 1:
        # Exact pixel-center bilinear sampling: (y + 0.5) * (257 - 1) / 256 = y + 0.5
        arr = 0.25 * (arr[:-1, :-1] + arr[:-1, 1:] + arr[1:, :-1] + arr[1:, 1:])
    elif arr.shape[:2] != (TILE_SIZE, TILE_SIZE):
        t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
        t = nnf.interpolate(t, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)
        arr = t.squeeze(0).permute(1, 2, 0).numpy()

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    valid = norms > 1e-6
    safe_norms = np.where(valid, norms, 1.0)
    unit = arr / safe_norms
    fallback = np.zeros_like(unit)
    fallback[..., 2] = 1.0
    unit = np.where(valid, unit, fallback).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(unit.transpose(2, 0, 1)))


class FactorTileDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning aligned intrinsic factor tensors with NO D4 flips/rotations."""

    def __init__(
        self,
        tiles: Sequence[TileRecord],
        crop_size: int = TILE_SIZE,
        is_train: bool = False,
    ) -> None:
        if crop_size <= 0 or crop_size > TILE_SIZE:
            raise ValueError(f"crop_size must be in [1, {TILE_SIZE}], got {crop_size}")
        self.tiles = list(tiles)
        self.crop_size = int(crop_size)
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> dict[str, Any]:
        tile = self.tiles[index]
        inp = _load_rgb_tensor(tile.input_path)
        albedo = _load_rgb_tensor(tile.albedo_path)
        shade = _load_shade_tensor(tile.shade_path)
        normal = _load_normal_tensor(tile.normal_path)
        water_mask = _load_single_channel_mask(tile.water_mask_path)
        obj_mask = _load_single_channel_mask(tile.obj_mask_path)

        if self.crop_size < TILE_SIZE:
            max_offset = TILE_SIZE - self.crop_size
            if self.is_train:
                top = int(torch.randint(0, max_offset + 1, (1,)).item())
                left = int(torch.randint(0, max_offset + 1, (1,)).item())
            else:
                top = max_offset // 2
                left = max_offset // 2
            bottom = top + self.crop_size
            right = left + self.crop_size
            inp = inp[:, top:bottom, left:right]
            albedo = albedo[:, top:bottom, left:right]
            shade = shade[:, top:bottom, left:right]
            normal = normal[:, top:bottom, left:right]
            water_mask = water_mask[:, top:bottom, left:right]
            obj_mask = obj_mask[:, top:bottom, left:right]

        return {
            "input": inp,
            "albedo": albedo,
            "shade": shade,
            "normal": normal,
            "water_mask": water_mask,
            "obj_mask": obj_mask,
            "light_dir": torch.tensor(tile.light_dir, dtype=torch.float32),
            "ambient": torch.tensor([tile.ambient], dtype=torch.float32),
            "tile_id": tile.tile_id,
        }
