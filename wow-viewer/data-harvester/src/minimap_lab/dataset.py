"""Dataset discovery, deterministic splits, and tensor loading for C# FactorExportWriter packs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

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


def _spherical_light_dir(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    horiz = math.cos(el)
    return (horiz * math.cos(az), horiz * math.sin(az), math.sin(el))


# Empirically measured on 3.0.1 curated-301 real Blizzard minimaps (against Nw = (-ny, -nx, nz)):
# Azeroth/Kalimdor/Expansion01: ~90% peak at az=225 deg, el~45-50 deg (med_r=0.73..0.76, mountains 0.95).
# Northrend (3.0.1 beta): ~84% peak at az=120-135 deg, el~30 deg (med_r=0.62).
_REAL_SUN_DEFAULTS_BY_MAP: dict[str, tuple[float, float, float]] = {
    "northrend": _spherical_light_dir(128.0, 30.0),
}
_DEFAULT_REAL_SUN_DIR: tuple[float, float, float] = _spherical_light_dir(225.0, 45.0)
_SUN_CANDIDATE_DIRS: np.ndarray = np.asarray(
    [
        _spherical_light_dir(float(az), float(el))
        for az in range(0, 360, 15)
        for el in (25, 37, 48, 60)
    ],
    dtype=np.float32,
)


def default_real_sun_for_map(map_name: str | None) -> tuple[float, float, float]:
    """Return empirically verified real-Blizzard minimap sun vector (in Nw coords) for a map."""
    if map_name:
        hit = _REAL_SUN_DEFAULTS_BY_MAP.get(map_name.strip().lower())
        if hit is not None:
            return hit
    return _DEFAULT_REAL_SUN_DIR


def fit_real_sun_direction(
    real_rgb_chw: torch.Tensor,
    albedo_rgb_chw: torch.Tensor,
    normal_adt_chw: torch.Tensor,
    water_mask_1hw: torch.Tensor | None = None,
    obj_mask_1hw: torch.Tensor | None = None,
    map_name: str | None = None,
) -> tuple[float, float, float]:
    """Fit the real minimap's sun direction (in Nw=(-ny,-nx,nz) space) via vectorized correlation sweep.

    Falls back cleanly to the continent's measured real-minimap sun vector when a tile has
    too few dry/unoccluded textured pixels or weak shading relief.
    """
    fallback = default_real_sun_for_map(map_name)
    # Stride by 4 (64x64 = 4096 pixels) -> ~0.3 ms per tile
    ir = real_rgb_chw[:, ::4, ::4].numpy().mean(axis=0)
    alb = albedo_rgb_chw[:, ::4, ::4].numpy().mean(axis=0)
    n = normal_adt_chw[:, ::4, ::4].numpy()
    nw = np.stack([-n[1], -n[0], n[2]], axis=-1)  # (64, 64, 3)

    mask = alb > 0.18
    if water_mask_1hw is not None:
        mask &= water_mask_1hw[0, ::4, ::4].numpy() < 0.1
    if obj_mask_1hw is not None:
        mask &= obj_mask_1hw[0, ::4, ::4].numpy() < 0.1

    if int(mask.sum()) < 256:
        return fallback

    ratio = ir[mask] / np.maximum(alb[mask], 1e-3)
    ratio_zero = ratio - ratio.mean()
    ratio_norm = float(np.linalg.norm(ratio_zero))
    if ratio_norm < 1e-4:
        return fallback

    nw_m = nw[mask]  # (M, 3)
    # Score all 96 candidate sun directions in one matrix multiply
    lams = np.clip(nw_m @ _SUN_CANDIDATE_DIRS.T, 0.0, 1.0)  # (M, K)
    lams_zero = lams - lams.mean(axis=0, keepdims=True)
    lams_norms = np.linalg.norm(lams_zero, axis=0)
    valid = lams_norms > 1e-4
    if not np.any(valid):
        return fallback

    corrs = np.full(lams.shape[1], -2.0, dtype=np.float32)
    corrs[valid] = (ratio_zero @ lams_zero[:, valid]) / (ratio_norm * lams_norms[valid])
    best_idx = int(np.argmax(corrs))
    if float(corrs[best_idx]) < 0.35:
        return fallback
    vec = _SUN_CANDIDATE_DIRS[best_idx]
    return (float(vec[0]), float(vec[1]), float(vec[2]))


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
    map_name: str = ""
    real_input_path: Path | None = None
    clean_input_path: Path | None = None
    tile_x: int | None = None
    tile_y: int | None = None


_TILE_COORD_RE = re.compile(r"(?:^|[/_])(\d+)_(\d+)$")
_T_Tile = TypeVar("_T_Tile")


def _extract_meta_coords(meta: dict[str, Any], tile_dir: Path) -> tuple[int | None, int | None]:
    raw_x = meta.get("tile_x")
    raw_y = meta.get("tile_y")
    if (
        isinstance(raw_x, int)
        and not isinstance(raw_x, bool)
        and isinstance(raw_y, int)
        and not isinstance(raw_y, bool)
    ):
        return raw_x, raw_y
    match = _TILE_COORD_RE.search(tile_dir.name)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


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


@dataclass(frozen=True)
class CurationFilter:
    """Dataset-level tile filter removing ocean tiles, whiteplates, and flat planes."""

    enabled: bool = True
    max_water_fraction: float = 0.90
    min_height_range: float = 1.0
    min_shade_std: float = 0.008
    max_untextured_chunk_fraction: float = 0.25
    max_flat_chunk_fraction: float = 0.90
    reject_whiteplates: bool = True


def evaluate_meta_curation(meta: dict[str, Any], filt: CurationFilter) -> list[str]:
    """Return curation rejection reasons ('ocean', 'whiteplate', 'flat') for a tile's meta.json."""
    if not filt.enabled:
        return []

    reasons: list[str] = []
    cur = meta.get("curation") if isinstance(meta.get("curation"), dict) else None

    # 1. Ocean / liquid-dominated tile check
    water_frac: float | None = None
    if cur is not None and isinstance(cur.get("water_fraction"), (int, float)):
        water_frac = float(cur["water_fraction"])
    elif isinstance(meta.get("water_mask_pixel_count"), (int, float)):
        water_frac = float(meta["water_mask_pixel_count"]) / float(TILE_SIZE * TILE_SIZE)
    elif isinstance(meta.get("liquid_pixel_count"), (int, float)):
        water_frac = float(meta["liquid_pixel_count"]) / float(TILE_SIZE * TILE_SIZE)
    if water_frac is not None and math.isfinite(water_frac) and water_frac >= filt.max_water_fraction:
        reasons.append("ocean")

    # 2. Whiteplate / untextured placeholder check
    if filt.reject_whiteplates:
        is_whiteplate = False
        if cur is not None:
            if cur.get("is_whiteplate") is True:
                is_whiteplate = True
            untex = cur.get("untextured_chunk_fraction")
            if isinstance(untex, (int, float)) and float(untex) > filt.max_untextured_chunk_fraction:
                is_whiteplate = True
        decoded_tex = meta.get("decoded_texture_count")
        mtex_names = meta.get("mtex_names")
        if isinstance(decoded_tex, int) and decoded_tex == 0:
            is_whiteplate = True
        if isinstance(mtex_names, list) and len(mtex_names) == 0:
            is_whiteplate = True
        if is_whiteplate:
            reasons.append("whiteplate")

    # 3. Flat / zero-relief tile check
    is_flat = False
    height_range: float | None = None
    if cur is not None and isinstance(cur.get("height_range"), (int, float)):
        height_range = float(cur["height_range"])
    elif isinstance(meta.get("height_stats"), dict):
        hs = meta["height_stats"]
        if isinstance(hs.get("min"), (int, float)) and isinstance(hs.get("max"), (int, float)):
            height_range = float(hs["max"]) - float(hs["min"])
    if height_range is not None and math.isfinite(height_range) and height_range < filt.min_height_range:
        is_flat = True

    if cur is not None:
        flat_frac = cur.get("flat_chunk_fraction")
        if isinstance(flat_frac, (int, float)) and float(flat_frac) >= filt.max_flat_chunk_fraction:
            is_flat = True
        shade_std = cur.get("shade_std")
        if isinstance(shade_std, (int, float)) and float(shade_std) < filt.min_shade_std:
            is_flat = True

    if is_flat:
        reasons.append("flat")

    return reasons


def discover_tiles(
    data_roots: Sequence[str | Path],
    input_mode: str = "clean",
    curation: CurationFilter | None = None,
    curation_stats: dict[str, int] | None = None,
    map_filter: Sequence[str] | None = None,
) -> list[TileRecord]:
    """Recursively discover valid factor-pack tile folders across one or more roots."""
    if input_mode not in ("clean", "real", "mix"):
        raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'clean', 'real', or 'mix'.")

    input_filename = "i_clean.png" if input_mode == "clean" else "i_real.png"
    allowed_maps = {m.strip().lower() for m in map_filter if m.strip()} if map_filter else None
    records: list[TileRecord] = []
    seen_dirs: set[Path] = set()
    stats = {"total": 0, "kept": 0, "dropped": 0, "ocean": 0, "whiteplate": 0, "flat": 0}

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

            map_name = str(meta.get("map") or "").strip()
            if allowed_maps is not None and map_name.lower() not in allowed_maps:
                continue

            seen_dirs.add(resolved_dir)
            stats["total"] += 1

            if curation is not None and curation.enabled:
                reasons = evaluate_meta_curation(meta, curation)
                if reasons:
                    stats["dropped"] += 1
                    for reason in reasons:
                        if reason in stats:
                            stats[reason] += 1
                    continue

            water_candidate = tile_dir / "m_water.png"
            obj_candidate = tile_dir / "m_obj.png"
            real_candidate = tile_dir / "i_real.png"
            clean_candidate = tile_dir / "i_clean.png"
            tile_x, tile_y = _extract_meta_coords(meta, tile_dir)
            stats["kept"] += 1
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
                    map_name=map_name,
                    real_input_path=real_candidate if real_candidate.is_file() else None,
                    clean_input_path=clean_candidate if clean_candidate.is_file() else None,
                    tile_x=tile_x,
                    tile_y=tile_y,
                )
            )

    if curation_stats is not None:
        curation_stats.clear()
        curation_stats.update(stats)

    records.sort(key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    return records


def load_coreset_manifest(
    manifest_path: str | Path,
) -> tuple[list[Path], list[Path], dict[str, Any]]:
    """Load a C# `curate-coreset` JSON manifest and validate every referenced tile directory."""
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Coreset manifest not found: {manifest_file}")

    raw_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Coreset manifest must be a JSON object: {manifest_file}")

    version = raw_data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError(
            f"Unsupported coreset manifest version {version!r} in {manifest_file}; expected integer 1."
        )

    base_dir = manifest_file.parent

    def _parse_split(split_name: str) -> list[Path]:
        entries = raw_data.get(split_name)
        if not isinstance(entries, list):
            raise ValueError(
                f"Coreset manifest {manifest_file} is missing a list for {split_name!r}."
            )
        resolved_dirs: list[Path] = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("tile_dir"), str):
                raise ValueError(
                    f"Coreset manifest {manifest_file} entry {split_name}[{idx}] must be a dict with string 'tile_dir'."
                )
            raw_dir = entry["tile_dir"].strip()
            if not raw_dir:
                raise ValueError(
                    f"Coreset manifest {manifest_file} entry {split_name}[{idx}] has empty 'tile_dir'."
                )
            candidate = Path(raw_dir)
            resolved = candidate if candidate.is_absolute() else (base_dir / candidate).resolve()
            if not resolved.is_dir():
                raise FileNotFoundError(
                    f"Coreset manifest {manifest_file} references missing {split_name} tile_dir: {resolved}"
                )
            resolved_dirs.append(resolved)
        return resolved_dirs

    train_dirs = _parse_split("train")
    val_dirs = _parse_split("val")

    manifest_meta: dict[str, Any] = {
        k: v for k, v in raw_data.items() if k not in ("train", "val")
    }
    manifest_meta.setdefault("stats", {})
    manifest_meta["manifest_path"] = str(manifest_file)
    manifest_meta["train_count"] = len(train_dirs)
    manifest_meta["val_count"] = len(val_dirs)
    return train_dirs, val_dirs, manifest_meta


def _hash_unit_interval(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _extract_tile_spatial_coords(tile: Any) -> tuple[str, int | None, int | None]:
    """Extract `(map_name_lower, tile_x, tile_y)` from any tile record or fallback `tile_id`."""
    raw_map = str(getattr(tile, "map_name", "") or "").strip()
    tile_id = str(getattr(tile, "tile_id", "") or "").strip()
    raw_x = getattr(tile, "tile_x", None)
    raw_y = getattr(tile, "tile_y", None)

    tx = raw_x if isinstance(raw_x, int) and not isinstance(raw_x, bool) else None
    ty = raw_y if isinstance(raw_y, int) and not isinstance(raw_y, bool) else None

    if not raw_map and "/" in tile_id:
        raw_map = tile_id.split("/", 1)[0].strip()

    if tx is None or ty is None:
        match = _TILE_COORD_RE.search(tile_id)
        if match:
            tx = int(match.group(1))
            ty = int(match.group(2))
            if not raw_map:
                prefix = tile_id[: match.start()].strip("/_")
                if prefix:
                    raw_map = prefix
        else:
            tile_dir = getattr(tile, "tile_dir", None)
            if isinstance(tile_dir, Path):
                dir_match = _TILE_COORD_RE.search(tile_dir.name)
                if dir_match:
                    tx = int(dir_match.group(1))
                    ty = int(dir_match.group(2))
                    if not raw_map and tile_dir.parent.name:
                        raw_map = tile_dir.parent.name

    return raw_map.lower() or "unknown", tx, ty


def _tile_sort_key(tile: Any) -> tuple[str, str]:
    tile_dir = getattr(tile, "tile_dir", None)
    dir_key = tile_dir.as_posix() if isinstance(tile_dir, Path) else str(tile_dir or "")
    return (str(getattr(tile, "tile_id", "")), dir_key)


def _assign_groups_to_splits(
    groups: dict[str, list[_T_Tile]],
    total_count: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[_T_Tile], list[_T_Tile]]:
    target_val = max(1, min(total_count - 1, int(round(total_count * val_fraction))))
    ranked_keys = sorted(
        groups.keys(),
        key=lambda gk: (_hash_unit_interval(f"{seed}:{gk}"), gk),
    )

    val_tiles: list[_T_Tile] = []
    train_tiles: list[_T_Tile] = []
    val_keys: set[str] = set()

    for gk in ranked_keys:
        grp = groups[gk]
        if len(val_tiles) < target_val and (len(val_tiles) + len(grp) < total_count):
            val_tiles.extend(grp)
            val_keys.add(gk)
        else:
            train_tiles.extend(grp)

    if not val_tiles and ranked_keys:
        # Pick the smallest group that still leaves at least 1 tile in train.
        pick_key = min(ranked_keys, key=lambda gk: (len(groups[gk]), _hash_unit_interval(f"{seed}:{gk}"), gk))
        if len(groups[pick_key]) < total_count:
            val_keys.add(pick_key)
            val_tiles = list(groups[pick_key])
            train_tiles = [t for gk in ranked_keys if gk != pick_key for t in groups[gk]]

    train_tiles.sort(key=_tile_sort_key)
    val_tiles.sort(key=_tile_sort_key)
    return train_tiles, val_tiles


def split_tiles(
    tiles: Sequence[_T_Tile],
    val_fraction: float = 0.1,
    seed: int = 42,
    block_size: int = 4,
    overfit_n: int = 0,
) -> tuple[list[_T_Tile], list[_T_Tile]]:
    """Deterministically split tiles by leak-free `block_size x block_size` spatial blocks per map.

    Tiles sharing a `(map_name.lower(), tile_x // block_size, tile_y // block_size)` spatial block —
    including identical `(map, x, y)` tiles from multiple roots — always stay on the same side of the split.
    Only when all tiles fall into a single spatial block (`len(blocks) < 2`, e.g., tiny synthetic tests)
    does this fall back to deterministic per-coordinate splitting (still never splitting duplicate coords).
    """
    ordered = sorted(tiles, key=_tile_sort_key)
    if not ordered:
        return [], []

    if overfit_n > 0:
        subset = ordered[:overfit_n]
        return list(subset), list(subset)

    if len(ordered) == 1:
        return list(ordered), list(ordered)

    val_fraction = float(np.clip(val_fraction, 0.0, 1.0))
    if val_fraction <= 0.0:
        return list(ordered), []

    eff_block = max(1, int(block_size))
    blocks: dict[str, list[_T_Tile]] = {}
    coord_groups: dict[str, list[_T_Tile]] = {}

    for tile in ordered:
        map_key, tx, ty = _extract_tile_spatial_coords(tile)
        if tx is not None and ty is not None:
            bkey = f"{map_key}:{tx // eff_block}:{ty // eff_block}"
            ckey = f"{map_key}:{tx}:{ty}"
        else:
            fallback_id = str(getattr(tile, "tile_id", "")).strip().lower()
            bkey = f"{map_key}|id:{fallback_id}"
            ckey = bkey
        blocks.setdefault(bkey, []).append(tile)
        coord_groups.setdefault(ckey, []).append(tile)

    if len(blocks) >= 2:
        return _assign_groups_to_splits(blocks, len(ordered), val_fraction, seed)

    if len(coord_groups) >= 2:
        return _assign_groups_to_splits(coord_groups, len(ordered), val_fraction, seed)

    # All input tiles share the exact same `(map, x, y)` coordinate; never split duplicates across train/val.
    return list(ordered), []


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
        input_mode: str = "clean",
        sun_mode: str = "meta",
    ) -> None:
        if crop_size <= 0 or crop_size > TILE_SIZE:
            raise ValueError(f"crop_size must be in [1, {TILE_SIZE}], got {crop_size}")
        if input_mode not in ("clean", "real", "mix"):
            raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'clean', 'real', or 'mix'.")
        if sun_mode not in ("meta", "real_matched"):
            raise ValueError(f"Unsupported sun_mode={sun_mode!r}; expected 'meta' or 'real_matched'.")
        self.tiles = list(tiles)
        self.crop_size = int(crop_size)
        self.is_train = bool(is_train)
        self.input_mode = input_mode
        self.sun_mode = sun_mode
        self._fitted_sun_cache: dict[str, tuple[float, float, float]] = {}

    def __len__(self) -> int:
        return len(self.tiles)

    def _resolve_sun_dir(
        self,
        tile: TileRecord,
        real_img: torch.Tensor | None,
        albedo: torch.Tensor,
        normal: torch.Tensor,
        water_mask: torch.Tensor,
        obj_mask: torch.Tensor,
    ) -> tuple[float, float, float]:
        if self.sun_mode != "real_matched":
            return tile.light_dir
        cached = self._fitted_sun_cache.get(tile.tile_id)
        if cached is not None:
            return cached
        if real_img is not None:
            fitted = fit_real_sun_direction(
                real_img, albedo, normal, water_mask, obj_mask, map_name=tile.map_name
            )
        else:
            fitted = default_real_sun_for_map(tile.map_name)
        self._fitted_sun_cache[tile.tile_id] = fitted
        return fitted

    def __getitem__(self, index: int) -> dict[str, Any]:
        from minimap_lab.losses import compose_shaded_srgb

        tile = self.tiles[index]
        albedo = _load_rgb_tensor(tile.albedo_path)
        normal = _load_normal_tensor(tile.normal_path)
        water_mask = _load_single_channel_mask(tile.water_mask_path)
        obj_mask = _load_single_channel_mask(tile.obj_mask_path)

        real_img = _load_rgb_tensor(tile.real_input_path) if tile.real_input_path is not None else None
        light_dir = self._resolve_sun_dir(tile, real_img, albedo, normal, water_mask, obj_mask)

        if self.sun_mode == "real_matched":
            # Compute matched linear shade directly from Nw = (-ny, -nx, nz) . light_dir
            nw_x = -normal[1]
            nw_y = -normal[0]
            nw_z = normal[2]
            lam = (nw_x * light_dir[0] + nw_y * light_dir[1] + nw_z * light_dir[2]).clamp(0.0, 1.0)
            shade = (tile.ambient + lam).clamp(0.0, 1.0).unsqueeze(0)
        else:
            shade = _load_shade_tensor(tile.shade_path)

        use_synthetic_matched = (
            self.input_mode == "mix"
            and self.is_train
            and float(torch.rand(1).item()) < 0.5
        )
        if self.input_mode == "clean":
            inp = (
                compose_shaded_srgb(albedo, shade, tile.ambient)
                if self.sun_mode == "real_matched"
                else _load_rgb_tensor(tile.input_path)
            )
            is_real = 0.0
        elif use_synthetic_matched:
            # On-the-fly sun-matched clean terrain (preserve water pixels from i_real when wet)
            synth = compose_shaded_srgb(albedo, shade, tile.ambient)
            if real_img is not None:
                inp = synth * (1.0 - water_mask) + real_img * water_mask
            else:
                inp = synth
            is_real = 0.0
        else:
            inp = real_img if real_img is not None else _load_rgb_tensor(tile.input_path)
            is_real = 1.0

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
            "light_dir": torch.tensor(light_dir, dtype=torch.float32),
            "ambient": torch.tensor([tile.ambient], dtype=torch.float32),
            "is_real": torch.tensor([is_real], dtype=torch.float32),
            "tile_id": tile.tile_id,
        }
