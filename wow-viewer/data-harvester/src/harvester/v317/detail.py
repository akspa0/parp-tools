"""Per-chunk detail classification for Spec 317 (T023).

The output invariant is full chunk coverage (ADR 317 D12), and a donor is accepted only as a
>=4x4-chunk patch whose ``detail_class`` matches the target (D13/D14). This module is the single
authority for that ``detail_class`` (0 flat/void, 1 low, 2 medium, 3 high).

Three signals feed the class, exactly as research R15 / ADR 317 D14 require:

* the **albedo-processed minimap** — shadow-stripped luminance variance per 16x16-px chunk;
* **MCAL/MCLY mask imagery** — layer count, distinct texture ids and alpha variance;
* **MPRR regions** — the number of MPRR regions intersecting the chunk.

The minimap signal is always available (it is the authored record, Amendment A2). The layer and
MPRR signals are optional evidence supplied by the caller; when absent they contribute nothing and
are never fabricated. The class is the maximum of the available signals, so a chunk is only ever
promoted by real evidence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .heightio import CHUNKS, GRID, TILE_CELLS

CHUNK_GRID = 16
CHUNK_PX = TILE_CELLS // CHUNK_GRID  # 16 pixels per chunk edge

DETAIL_FLAT = 0
DETAIL_LOW = 1
DETAIL_MEDIUM = 2
DETAIL_HIGH = 3

# Shadow-stripped luminance std thresholds on the 0-255 scale.
LOW_STD = 2.0
MEDIUM_STD = 8.0
HIGH_STD = 20.0

# Per-chunk height std thresholds in yards (real terrain roughness).
HEIGHT_LOW_STD = 0.5
HEIGHT_MEDIUM_STD = 2.0
HEIGHT_HIGH_STD = 8.0

MINIMAP_PATTERN = re.compile(r"^development_(\d+)_(\d+)\.png$", re.IGNORECASE)

DETAIL_COLUMNS = (
    "tile_x",
    "tile_y",
    "chunk",
    "detail_class",
    "mcal_layers",
    "mcly_ids",
    "alpha_variance",
    "albedo_variance",
    "mprr_regions",
)


class DetailError(ValueError):
    """A detail input or row violates the Spec 317 contract."""


@dataclass(frozen=True)
class DetailEvidence:
    """Optional per-chunk layer/MPRR evidence (never fabricated)."""

    mcal_layers: int = 0
    mcly_ids: tuple[int, ...] = ()
    alpha_variance: float = 0.0
    albedo_variance: float = 0.0
    mprr_regions: int = 0


def luminance(rgb: Any) -> np.ndarray:
    """Rec. 601 luminance of an ``HxWx3`` image on the 0-255 scale."""
    values = np.asarray(rgb, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] < 3:
        raise DetailError(f"minimap must be HxWx3, got {values.shape}")
    return 0.299 * values[..., 0] + 0.587 * values[..., 1] + 0.114 * values[..., 2]


def _block_mean(values: np.ndarray, block: int) -> np.ndarray:
    height, width = values.shape
    if height % block or width % block:
        raise DetailError(f"grid {values.shape} is not divisible by block {block}")
    means = values.reshape(height // block, block, width // block, block).mean(axis=(1, 3))
    return np.repeat(np.repeat(means, block, axis=0), block, axis=1)


def shadow_stripped(lum: np.ndarray, block: int = CHUNK_PX) -> np.ndarray:
    """Remove the low-frequency illumination so only texture detail remains."""
    return lum - _block_mean(lum, block)


def chunk_std_grid(residual: np.ndarray, block: int = CHUNK_PX) -> np.ndarray:
    """Per-chunk standard deviation of a 256x256 residual field."""
    height, width = residual.shape
    if height % block or width % block:
        raise DetailError(f"grid {residual.shape} is not divisible by block {block}")
    return residual.reshape(height // block, block, width // block, block).std(axis=(1, 3))


def class_from_variance(std: Any) -> np.ndarray:
    """Map a 0-255 variance to detail classes 0..3 (vectorised)."""
    values = np.asarray(std, dtype=np.float64)
    return np.digitize(values, [LOW_STD, MEDIUM_STD, HIGH_STD]).astype(np.int32)


def detail_from_minimap(rgb: Any) -> np.ndarray:
    """The 16x16 per-chunk detail grid from the albedo minimap alone."""
    residual = shadow_stripped(luminance(rgb))
    return class_from_variance(chunk_std_grid(residual))


def detail_from_height(height_257: Any) -> np.ndarray:
    """The 16x16 per-chunk detail grid from a real 257x257 height field.

    Used for donor tiles read from the Spec 316 archive, where the real terrain roughness is the
    detail signal (no minimap is required).
    """
    values = np.asarray(height_257, dtype=np.float64)
    if values.shape != (GRID, GRID):
        raise DetailError(f"height_257 must be ({GRID}, {GRID}), got {values.shape}")
    grid = np.zeros((CHUNK_GRID, CHUNK_GRID), dtype=np.int32)
    for row in range(CHUNK_GRID):
        for col in range(CHUNK_GRID):
            window = values[row * CHUNK_PX : (row * CHUNK_PX) + CHUNK_PX + 1,
                            col * CHUNK_PX : (col * CHUNK_PX) + CHUNK_PX + 1]
            std = float(window.std())
            grid[row, col] = int(
                np.digitize(std, [HEIGHT_LOW_STD, HEIGHT_MEDIUM_STD, HEIGHT_HIGH_STD])
            )
    return grid


def class_from_evidence(evidence: DetailEvidence) -> int:
    """The detail class implied by layer/MPRR evidence (0 when nothing is supplied)."""
    layer_class = min(DETAIL_HIGH, max(0, int(evidence.mcal_layers)))
    distinct = len({int(value) for value in evidence.mcly_ids})
    texture_class = min(DETAIL_HIGH, distinct)
    alpha_class = int(class_from_variance(evidence.alpha_variance * 255.0))
    albedo_class = int(class_from_variance(evidence.albedo_variance))
    if evidence.mprr_regions >= 2:
        mprr_class = DETAIL_MEDIUM
    elif evidence.mprr_regions == 1:
        mprr_class = DETAIL_LOW
    else:
        mprr_class = DETAIL_FLAT
    return max(layer_class, texture_class, alpha_class, albedo_class, mprr_class)


def combine_detail(minimap_class: int, evidence_class: int) -> int:
    """A chunk is only promoted by real evidence, never demoted below the minimap."""
    return max(int(minimap_class), int(evidence_class))


def detail_grid(
    rgb: Any,
    evidence_by_chunk: Mapping[int, DetailEvidence] | None = None,
) -> np.ndarray:
    """The 16x16 detail grid, optionally promoted by per-chunk evidence."""
    grid = detail_from_minimap(rgb)
    if evidence_by_chunk:
        for chunk, evidence in evidence_by_chunk.items():
            index = int(chunk)
            if index < 0 or index >= CHUNKS:
                raise DetailError(f"chunk out of range: {chunk}")
            row, col = divmod(index, CHUNK_GRID)
            grid[row, col] = combine_detail(grid[row, col], class_from_evidence(evidence))
    return grid


def detail_rows(
    tile_x: int,
    tile_y: int,
    grid: np.ndarray,
    evidence_by_chunk: Mapping[int, DetailEvidence] | None = None,
) -> list[dict[str, Any]]:
    """One row per chunk (256) for the detail ledger."""
    values = np.asarray(grid)
    if values.shape != (CHUNK_GRID, CHUNK_GRID):
        raise DetailError(f"detail grid must be ({CHUNK_GRID}, {CHUNK_GRID}), got {values.shape}")
    evidence_by_chunk = evidence_by_chunk or {}
    rows: list[dict[str, Any]] = []
    for chunk in range(CHUNKS):
        row, col = divmod(chunk, CHUNK_GRID)
        evidence = evidence_by_chunk.get(chunk, DetailEvidence())
        rows.append(
            {
                "tile_x": int(tile_x),
                "tile_y": int(tile_y),
                "chunk": chunk,
                "detail_class": int(values[row, col]),
                "mcal_layers": int(evidence.mcal_layers),
                "mcly_ids": [int(value) for value in evidence.mcly_ids],
                "alpha_variance": float(evidence.alpha_variance),
                "albedo_variance": float(evidence.albedo_variance),
                "mprr_regions": int(evidence.mprr_regions),
            }
        )
    return rows


def _detail_schema() -> pa.Schema:
    return pa.schema(
        [
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("chunk", pa.int32()),
            ("detail_class", pa.int32()),
            ("mcal_layers", pa.int32()),
            ("mcly_ids", pa.list_(pa.int32())),
            ("alpha_variance", pa.float32()),
            ("albedo_variance", pa.float32()),
            ("mprr_regions", pa.int32()),
        ]
    )


def write_detail(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    ordered = sorted(
        rows, key=lambda row: (int(row["tile_y"]), int(row["tile_x"]), int(row["chunk"]))
    )
    table = pa.Table.from_pylist(ordered, schema=_detail_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_detail(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()


def load_minimap_rgb(path: str | Path) -> np.ndarray:
    with Image.open(Path(path)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def build_detail(
    minimap_dir: str | Path,
    out_dir: str | Path,
    *,
    apply: bool,
) -> dict[str, Any]:
    """Classify every ``development_<x>_<y>.png`` and write ``detail.parquet``."""
    root = Path(minimap_dir)
    if not root.is_dir():
        raise DetailError(f"not a directory: {root}")
    rows: list[dict[str, Any]] = []
    tiles = 0
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        match = MINIMAP_PATTERN.match(path.name)
        if not match:
            continue
        tile_x, tile_y = int(match.group(1)), int(match.group(2))
        grid = detail_from_minimap(load_minimap_rgb(path))
        rows.extend(detail_rows(tile_x, tile_y, grid))
        tiles += 1
    summary = {
        "tiles": tiles,
        "chunks": len(rows),
        "class_histogram": _class_histogram(rows),
        "dry_run": not apply,
    }
    if apply:
        write_detail(Path(out_dir) / "detail.parquet", rows)
    return summary


def _class_histogram(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    histogram = {str(value): 0 for value in range(4)}
    for row in rows:
        histogram[str(int(row["detail_class"]))] += 1
    return histogram
