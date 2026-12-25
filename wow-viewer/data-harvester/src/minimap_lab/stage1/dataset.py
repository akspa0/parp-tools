"""Stage 1 dataset loading (i_real -> i_clean, m_obj, m_water) with NO geometric flips/rotations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from minimap_lab.dataset import (
    DEFAULT_AMBIENT,
    DEFAULT_LIGHT_DIR,
    TILE_SIZE,
    CurationFilter,
    TileRecord,
    _extract_meta_coords,
    _load_rgb_tensor,
    _load_single_channel_mask,
    _parse_ambient,
    _parse_light_dir,
    _resolve_tile_id,
    discover_tiles,
    load_coreset_manifest,
    split_tiles,
)
from minimap_lab.stage3c.dataset import _evaluate_real_minimap_curation

Stage1TileRecord = TileRecord


def _build_stage1_record_from_dir(tile_dir: Path) -> Stage1TileRecord:
    """Build a Stage1TileRecord (`TileRecord`) directly from one manifest tile directory."""
    if not tile_dir.is_dir():
        raise FileNotFoundError(f"Stage 1 manifest tile directory does not exist: {tile_dir}")

    i_real_path = tile_dir / "i_real.png"
    i_clean_path = tile_dir / "i_clean.png"
    if not i_real_path.is_file():
        raise FileNotFoundError(f"Stage 1 manifest tile missing required i_real.png: {i_real_path}")
    if not i_clean_path.is_file():
        raise FileNotFoundError(f"Stage 1 manifest tile missing required i_clean.png: {i_clean_path}")

    meta_path = tile_dir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            meta = parsed

    map_name = str(meta.get("map") or "").strip() or tile_dir.parent.name
    tile_x, tile_y = _extract_meta_coords(meta, tile_dir)
    tile_id = _resolve_tile_id(meta, tile_dir, tile_dir.parent)
    water_candidate = tile_dir / "m_water.png"
    obj_candidate = tile_dir / "m_obj.png"
    return TileRecord(
        tile_id=tile_id,
        tile_dir=tile_dir,
        input_path=i_real_path,
        albedo_path=tile_dir / "a_albedo.png",
        shade_path=tile_dir / "s_shade.npy",
        normal_path=tile_dir / "n_mcnr.npy",
        water_mask_path=water_candidate if water_candidate.is_file() else None,
        obj_mask_path=obj_candidate if obj_candidate.is_file() else None,
        meta_path=meta_path,
        light_dir=_parse_light_dir(meta) if meta else DEFAULT_LIGHT_DIR,
        ambient=_parse_ambient(meta) if meta else DEFAULT_AMBIENT,
        map_name=map_name,
        real_input_path=i_real_path,
        clean_input_path=i_clean_path,
        tile_x=tile_x,
        tile_y=tile_y,
    )


def load_stage1_manifest_splits(
    manifest_path: str | Path,
) -> tuple[list[Stage1TileRecord], list[Stage1TileRecord], dict[str, Any]]:
    """Load exact Stage 1 `(train, val, manifest_meta)` splits from a C# `coreset-manifest.json`."""
    train_dirs, val_dirs, manifest_meta = load_coreset_manifest(manifest_path)
    train_records = [_build_stage1_record_from_dir(td) for td in train_dirs]
    val_records = [_build_stage1_record_from_dir(td) for td in val_dirs]
    return train_records, val_records, manifest_meta


def split_stage1_tiles(
    tiles: Sequence[Stage1TileRecord],
    val_fraction: float = 0.1,
    seed: int = 42,
    block_size: int = 4,
    overfit_n: int = 0,
) -> tuple[list[Stage1TileRecord], list[Stage1TileRecord]]:
    """Split Stage 1 tiles via leak-free spatial-block grouping (`block_size x block_size` per map)."""
    return split_tiles(
        tiles,
        val_fraction=val_fraction,
        seed=seed,
        block_size=block_size,
        overfit_n=overfit_n,
    )


def discover_stage1_tiles(
    data_roots: Sequence[str | Path],
    curation: CurationFilter | None = None,
    curation_stats: dict[str, int] | None = None,
) -> list[TileRecord]:
    """Discover factor tiles with both i_real.png and i_clean.png present, applying visual curation."""
    records = discover_tiles(
        data_roots,
        input_mode="real",
        curation=curation,
        curation_stats=curation_stats,
    )
    if curation_stats is not None:
        curation_stats.setdefault("blackplate", 0)
        curation_stats.setdefault("blank_minimap", 0)

    check_visual = curation is not None and curation.enabled
    valid: list[TileRecord] = []
    for record in records:
        if not (record.tile_dir / "i_clean.png").is_file():
            if curation_stats is not None:
                curation_stats["kept"] = max(0, curation_stats.get("kept", 0) - 1)
                curation_stats["dropped"] = curation_stats.get("dropped", 0) + 1
            continue

        if check_visual:
            i_real_path = (
                record.input_path
                if record.input_path.name == "i_real.png"
                else record.tile_dir / "i_real.png"
            )
            visual_reasons = _evaluate_real_minimap_curation(i_real_path)
            if visual_reasons:
                if curation_stats is not None:
                    curation_stats["kept"] = max(0, curation_stats.get("kept", 0) - 1)
                    curation_stats["dropped"] = curation_stats.get("dropped", 0) + 1
                    for reason in visual_reasons:
                        curation_stats[reason] = curation_stats.get(reason, 0) + 1
                continue

        valid.append(record)
    return valid


def _apply_photometric_jitter(img: torch.Tensor, strength: float) -> torch.Tensor:
    """Apply mild brightness/contrast/per-channel color-cast scale (±strength) to i_real only."""
    if strength <= 0.0:
        return img
    brightness = torch.empty((1, 1, 1), dtype=img.dtype).uniform_(1.0 - strength, 1.0 + strength)
    contrast = torch.empty((1, 1, 1), dtype=img.dtype).uniform_(1.0 - strength, 1.0 + strength)
    color_scale = torch.empty((3, 1, 1), dtype=img.dtype).uniform_(1.0 - strength, 1.0 + strength)
    mean = img.mean(dim=(1, 2), keepdim=True)
    out = (img - mean) * contrast + mean
    out = out * brightness * color_scale
    return out.clamp(0.0, 1.0)


class Stage1TileDataset(Dataset[dict[str, Any]]):
    """Dataset yielding aligned (i_real, i_clean, m_obj, m_water, tile_id) with NO D4 flips/rotations."""

    def __init__(
        self,
        tiles: Sequence[TileRecord],
        crop_size: int = TILE_SIZE,
        is_train: bool = False,
        photometric_jitter: bool = True,
        jitter_strength: float = 0.08,
    ) -> None:
        if crop_size <= 0 or crop_size > TILE_SIZE:
            raise ValueError(f"crop_size must be in [1, {TILE_SIZE}], got {crop_size}")
        if jitter_strength < 0.0 or jitter_strength > 0.5:
            raise ValueError(f"jitter_strength must be in [0.0, 0.5], got {jitter_strength}")
        self.tiles = list(tiles)
        self.crop_size = int(crop_size)
        self.is_train = bool(is_train)
        self.photometric_jitter = bool(photometric_jitter)
        self.jitter_strength = float(jitter_strength)

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> dict[str, Any]:
        tile = self.tiles[index]
        i_real_path = tile.input_path if tile.input_path.name == "i_real.png" else tile.tile_dir / "i_real.png"
        i_clean_path = tile.tile_dir / "i_clean.png"

        i_real = _load_rgb_tensor(i_real_path)
        i_clean = _load_rgb_tensor(i_clean_path)
        m_obj = _load_single_channel_mask(tile.obj_mask_path)
        m_water = _load_single_channel_mask(tile.water_mask_path)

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
            i_real = i_real[:, top:bottom, left:right]
            i_clean = i_clean[:, top:bottom, left:right]
            m_obj = m_obj[:, top:bottom, left:right]
            m_water = m_water[:, top:bottom, left:right]

        if self.is_train and self.photometric_jitter and self.jitter_strength > 0.0:
            i_real = _apply_photometric_jitter(i_real, self.jitter_strength)

        return {
            "i_real": i_real,
            "i_clean": i_clean,
            "m_obj": m_obj,
            "m_water": m_water,
            "tile_id": tile.tile_id,
        }
