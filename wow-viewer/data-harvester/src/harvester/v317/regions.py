"""Chunk assignment and donor-patch discovery for Spec 317 (T024).

Amendment A3 makes the **chunk** the unit of output: every one of the 256 chunks of every rebuilt
tile is assigned a source, and a donor is accepted only as a >=4x4-chunk **patch** whose
``detail_class`` matches the target (ADR 317 D12-D14). This module is the planner:

* :func:`discover_patches` finds 4-connected, same-detail-class components on donor tiles and keeps
  only those whose bounding box is at least ``min_extent`` chunks in both axes;
* :func:`assign_tile` assigns every chunk of one tile a source (``donor`` / ``estimate`` /
  ``prior`` / ``preserved``) with a per-chunk D4 transform and Z fit;
* :func:`build_region_plan` runs the planner over the height index and writes
  ``assignments.parquet``, ``patches.parquet`` and the ``region-plan.json`` mirror the C# writer
  reads.

The donor ledger is supplied by the caller (the Spec 316 archive reader is C#); when no donor is
supplied every chunk is ``estimate`` (a height field exists) or ``prior`` (no height field), never
empty. A donor chunk is never written from an unpatched donor.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .curation import read_curation
from .detail import CHUNK_GRID, read_detail
from .heightio import CHUNKS, TILE_CELLS, read_height_index, read_height_npz
from .pairing import read_pairing

MIN_PATCH_EXTENT = 4
CHUNK_CELLS = TILE_CELLS // CHUNK_GRID  # 16 cells per chunk edge
PERIMETER_CELLS = 8

SOURCE_DONOR = "donor"
SOURCE_ESTIMATE = "estimate"
SOURCE_PRIOR = "prior"
SOURCE_PRESERVED = "preserved"
SOURCES = (SOURCE_DONOR, SOURCE_ESTIMATE, SOURCE_PRIOR, SOURCE_PRESERVED)

TRANSFORMS = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "flipx",
    "flipy",
    "transpose",
    "antitranspose",
)

ASSIGNMENT_COLUMNS = (
    "tile_x",
    "tile_y",
    "chunk",
    "source",
    "donor_ref",
    "transform",
    "z_scale",
    "z_offset",
    "detail_class",
    "confidence",
    "patch_id",
)

PATCH_COLUMNS = (
    "patch_id",
    "tile_x",
    "tile_y",
    "chunk_mask",
    "min_extent_chunks",
    "detail_class",
    "mcal_layers",
    "mcly_ids",
    "albedo_variance",
    "mprr_regions",
    "mae_yd",
)


class RegionError(ValueError):
    """A region-plan input or row violates the Spec 317 contract."""


@dataclass(frozen=True)
class DonorTile:
    """One donor tile: its per-chunk detail grid and optional height field."""

    build: str
    map_name: str
    tile_x: int
    tile_y: int
    detail_grid: np.ndarray
    height_257: np.ndarray | None = None
    mcal_layers: int = 0
    mcly_ids: tuple[int, ...] = ()
    albedo_variance: float = 0.0
    mprr_regions: int = 0

    @property
    def ref(self) -> str:
        return f"{self.build}/{self.map_name}/{self.tile_x}_{self.tile_y}"


@dataclass(frozen=True)
class DonorPatch:
    """A donor patch: the identification unit (never written as a block)."""

    patch_id: str
    tile_x: int
    tile_y: int
    chunk_mask: bytes
    min_extent_chunks: int
    detail_class: int
    mae_yd: float
    donor_ref: str
    transform: str
    z_scale: float
    z_offset: float
    chunks: tuple[int, ...]
    mcal_layers: int = 0
    mcly_ids: tuple[int, ...] = ()
    albedo_variance: float = 0.0
    mprr_regions: int = 0

    def to_row(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "chunk_mask": self.chunk_mask,
            "min_extent_chunks": self.min_extent_chunks,
            "detail_class": self.detail_class,
            "mcal_layers": self.mcal_layers,
            "mcly_ids": [int(value) for value in self.mcly_ids],
            "albedo_variance": self.albedo_variance,
            "mprr_regions": self.mprr_regions,
            "mae_yd": self.mae_yd,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "chunk_mask_base64": base64.b64encode(self.chunk_mask).decode("ascii"),
            "min_extent_chunks": self.min_extent_chunks,
            "detail_class": self.detail_class,
            "mae_yd": self.mae_yd,
        }


@dataclass(frozen=True)
class ChunkAssignment:
    """One chunk's assignment (256 per tile)."""

    tile_x: int
    tile_y: int
    chunk: int
    source: str
    donor_ref: str | None
    transform: str | None
    z_scale: float | None
    z_offset: float | None
    detail_class: int
    confidence: float
    patch_id: str | None

    def to_row(self) -> dict[str, Any]:
        return {
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "chunk": self.chunk,
            "source": self.source,
            "donor_ref": self.donor_ref,
            "transform": self.transform,
            "z_scale": self.z_scale,
            "z_offset": self.z_offset,
            "detail_class": self.detail_class,
            "confidence": self.confidence,
            "patch_id": self.patch_id,
        }

    def to_json(self) -> dict[str, Any]:
        return self.to_row()


def _components(mask: np.ndarray) -> list[list[int]]:
    """4-connected components of a 16x16 boolean grid, each as sorted chunk ids."""
    seen = np.zeros_like(mask, dtype=bool)
    components: list[list[int]] = []
    for row in range(CHUNK_GRID):
        for col in range(CHUNK_GRID):
            if not mask[row, col] or seen[row, col]:
                continue
            stack = [(row, col)]
            seen[row, col] = True
            component: list[int] = []
            while stack:
                current_row, current_col = stack.pop()
                component.append(current_row * CHUNK_GRID + current_col)
                for delta_row, delta_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if (
                        0 <= next_row < CHUNK_GRID
                        and 0 <= next_col < CHUNK_GRID
                        and mask[next_row, next_col]
                        and not seen[next_row, next_col]
                    ):
                        seen[next_row, next_col] = True
                        stack.append((next_row, next_col))
            components.append(sorted(component))
    return components


def _chunk_mask(chunks: Iterable[int]) -> bytes:
    bits = bytearray(CHUNKS // 8)
    for chunk in chunks:
        bits[chunk // 8] |= 1 << (chunk % 8)
    return bytes(bits)


def _extent(chunks: Sequence[int]) -> tuple[int, int]:
    rows = [chunk // CHUNK_GRID for chunk in chunks]
    cols = [chunk % CHUNK_GRID for chunk in chunks]
    return max(rows) - min(rows) + 1, max(cols) - min(cols) + 1


def discover_patches(
    donor_tiles: Iterable[DonorTile],
    *,
    run_id: str = "run",
    min_extent: int = MIN_PATCH_EXTENT,
) -> list[DonorPatch]:
    """Find >=``min_extent`` x ``min_extent`` 4-connected same-detail donor patches."""
    patches: list[DonorPatch] = []
    counter = 0
    ordered = sorted(
        donor_tiles, key=lambda donor: (donor.build, donor.map_name, donor.tile_y, donor.tile_x)
    )
    for donor in ordered:
        grid = np.asarray(donor.detail_grid)
        if grid.shape != (CHUNK_GRID, CHUNK_GRID):
            raise RegionError(
                f"donor {donor.ref}: detail grid must be ({CHUNK_GRID}, {CHUNK_GRID}), "
                f"got {grid.shape}"
            )
        for detail_class in range(4):
            for component in _components(grid == detail_class):
                height, width = _extent(component)
                if height < min_extent or width < min_extent:
                    continue
                patches.append(
                    DonorPatch(
                        patch_id=f"patch/{run_id}/{counter}",
                        tile_x=donor.tile_x,
                        tile_y=donor.tile_y,
                        chunk_mask=_chunk_mask(component),
                        min_extent_chunks=min(height, width),
                        detail_class=detail_class,
                        mae_yd=0.0,
                        donor_ref=donor.ref,
                        transform="identity",
                        z_scale=1.0,
                        z_offset=0.0,
                        chunks=tuple(component),
                        mcal_layers=donor.mcal_layers,
                        mcly_ids=donor.mcly_ids,
                        albedo_variance=donor.albedo_variance,
                        mprr_regions=donor.mprr_regions,
                    )
                )
                counter += 1
    return patches


def chunk_heights(height_257: np.ndarray, chunk: int) -> np.ndarray:
    """The 17x17 vertex window of one chunk in a 257x257 field."""
    row, col = divmod(int(chunk), CHUNK_GRID)
    row0 = row * CHUNK_CELLS
    col0 = col * CHUNK_CELLS
    return np.asarray(height_257)[row0 : row0 + CHUNK_CELLS + 1, col0 : col0 + CHUNK_CELLS + 1]


def fit_chunk_z(target_chunk: Any, donor_chunk: Any) -> tuple[float, float]:
    """Least-squares ``z = a*d + b`` for one chunk; identity when it cannot be fitted."""
    target = np.asarray(target_chunk, dtype=np.float64).ravel()
    donor = np.asarray(donor_chunk, dtype=np.float64).ravel()
    if target.size != donor.size or target.size < 2:
        return 1.0, 0.0
    variance = float(np.var(donor))
    if variance < 1e-9:
        return 1.0, float(np.mean(target) - np.mean(donor))
    scale = float(np.cov(donor, target, bias=True)[0, 1] / variance)
    offset = float(np.mean(target) - scale * np.mean(donor))
    return scale, offset


def _map_chunk(patch: DonorPatch, row: int, col: int) -> int:
    """Map a target chunk to a donor chunk: same position in the patch, else the first chunk."""
    chunk = row * CHUNK_GRID + col
    if chunk in patch.chunks:
        return chunk
    return patch.chunks[0]


def assign_tile(
    tile_x: int,
    tile_y: int,
    target_detail: np.ndarray,
    target_height: np.ndarray | None,
    patches: Sequence[DonorPatch],
    donor_tiles: Mapping[str, DonorTile],
    *,
    preserved: bool,
    confidence: float = 0.8,
) -> list[ChunkAssignment]:
    """Assign every one of the 256 chunks of one tile a source."""
    grid = np.asarray(target_detail)
    if grid.shape != (CHUNK_GRID, CHUNK_GRID):
        raise RegionError(
            f"tile {tile_x}_{tile_y}: detail grid must be ({CHUNK_GRID}, {CHUNK_GRID}), "
            f"got {grid.shape}"
        )
    if preserved:
        return [
            ChunkAssignment(
                tile_x, tile_y, chunk, SOURCE_PRESERVED, None, None, None, None,
                int(grid[chunk // CHUNK_GRID, chunk % CHUNK_GRID]), 1.0, None,
            )
            for chunk in range(CHUNKS)
        ]

    by_class: dict[int, list[DonorPatch]] = {}
    for patch in patches:
        by_class.setdefault(patch.detail_class, []).append(patch)

    assignments: list[ChunkAssignment] = []
    for chunk in range(CHUNKS):
        row, col = divmod(chunk, CHUNK_GRID)
        detail_class = int(grid[row, col])
        candidates = by_class.get(detail_class, [])
        if candidates:
            patch = candidates[0]
            donor_chunk = _map_chunk(patch, row, col)
            donor = donor_tiles.get(patch.donor_ref)
            z_scale, z_offset = 1.0, 0.0
            if donor is not None and donor.height_257 is not None and target_height is not None:
                z_scale, z_offset = fit_chunk_z(
                    chunk_heights(target_height, chunk),
                    chunk_heights(donor.height_257, donor_chunk),
                )
            assignments.append(
                ChunkAssignment(
                    tile_x, tile_y, chunk, SOURCE_DONOR,
                    f"{patch.donor_ref}/{donor_chunk}", patch.transform,
                    z_scale, z_offset, detail_class, confidence, patch.patch_id,
                )
            )
        elif target_height is not None:
            assignments.append(
                ChunkAssignment(
                    tile_x, tile_y, chunk, SOURCE_ESTIMATE, None, None, None, None,
                    detail_class, confidence, None,
                )
            )
        else:
            assignments.append(
                ChunkAssignment(
                    tile_x, tile_y, chunk, SOURCE_PRIOR, None, None, None, None,
                    detail_class, 0.5, None,
                )
            )
    return assignments


def _detail_grids(detail_path: str | Path) -> dict[str, np.ndarray]:
    grids: dict[str, np.ndarray] = {}
    for row in read_detail(detail_path):
        tile = f"{int(row['tile_x'])}_{int(row['tile_y'])}"
        grid = grids.setdefault(tile, np.zeros((CHUNK_GRID, CHUNK_GRID), dtype=np.int32))
        chunk = int(row["chunk"])
        grid[chunk // CHUNK_GRID, chunk % CHUNK_GRID] = int(row["detail_class"])
    return grids


def load_donors(path: str | Path) -> list[DonorTile]:
    """Load a donor ledger JSON (``{"donors": [...]}``)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload.get("donors")
    if not isinstance(entries, list):
        raise RegionError("donor ledger has no 'donors' list")
    donors: list[DonorTile] = []
    for entry in entries:
        detail = np.asarray(entry["detail"], dtype=np.int32)
        height = entry.get("height")
        donors.append(
            DonorTile(
                build=str(entry["build"]),
                map_name=str(entry["map"]),
                tile_x=int(entry["tile_x"]),
                tile_y=int(entry["tile_y"]),
                detail_grid=detail,
                height_257=np.asarray(height, dtype=np.float32) if height is not None else None,
                mcal_layers=int(entry.get("mcal_layers", 0)),
                mcly_ids=tuple(int(value) for value in entry.get("mcly_ids", [])),
                albedo_variance=float(entry.get("albedo_variance", 0.0)),
                mprr_regions=int(entry.get("mprr_regions", 0)),
            )
        )
    return donors


def build_region_plan(
    height_index_path: str | Path,
    height_dir: str | Path,
    curation_path: str | Path,
    out_dir: str | Path,
    *,
    apply: bool,
    base_dir: str | Path | None = None,
    pairing_path: str | Path | None = None,
    detail_path: str | Path | None = None,
    donors: Iterable[DonorTile] | None = None,
    run_id: str = "run",
) -> dict[str, Any]:
    """Assign every chunk of every indexed tile and write the plan artifacts."""
    index = read_height_index(height_index_path)
    curation = {str(row["subject"]): row for row in read_curation(curation_path)}
    pairing = (
        {f"{int(row['tile_x'])}_{int(row['tile_y'])}": row for row in read_pairing(pairing_path)}
        if pairing_path is not None
        else {}
    )
    detail_by_tile = _detail_grids(detail_path) if detail_path is not None else {}
    donor_tiles = list(donors or [])
    donor_by_ref = {donor.ref: donor for donor in donor_tiles}
    patches = discover_patches(donor_tiles, run_id=run_id)

    assignments: list[ChunkAssignment] = []
    skipped: list[dict[str, str]] = []
    for row in index:
        tile_x, tile_y = int(row["tile_x"]), int(row["tile_y"])
        tile = f"{tile_x}_{tile_y}"
        verdict = str(curation.get(f"tile:{tile}", {}).get("verdict", "accepted"))
        if verdict != "accepted":
            skipped.append({"tile": tile, "reason": f"curation:{verdict}"})
            continue
        preserved = bool(pairing.get(tile, {}).get("has_real_terrain", False))
        target_detail = detail_by_tile.get(
            tile, np.zeros((CHUNK_GRID, CHUNK_GRID), dtype=np.int32)
        )
        target_height = read_height_npz(Path(height_dir) / f"{tile}.npz").height_257
        assignments.extend(
            assign_tile(
                tile_x,
                tile_y,
                target_detail,
                target_height,
                patches,
                donor_by_ref,
                preserved=preserved,
            )
        )

    summary = {
        "tiles": len(index),
        "assigned_tiles": len({(a.tile_x, a.tile_y) for a in assignments}),
        "assignments": len(assignments),
        "patches": len(patches),
        "donor_chunks": sum(1 for a in assignments if a.source == SOURCE_DONOR),
        "estimate_chunks": sum(1 for a in assignments if a.source == SOURCE_ESTIMATE),
        "prior_chunks": sum(1 for a in assignments if a.source == SOURCE_PRIOR),
        "preserved_chunks": sum(1 for a in assignments if a.source == SOURCE_PRESERVED),
        "skipped": skipped,
        "dry_run": not apply,
    }
    if apply:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        write_assignments(target / "assignments.parquet", assignments)
        write_patches(target / "patches.parquet", patches)
        write_region_plan_json(target / "region-plan.json", assignments, patches)
    return summary


def _assignment_schema() -> pa.Schema:
    return pa.schema(
        [
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("chunk", pa.int32()),
            ("source", pa.string()),
            ("donor_ref", pa.string()),
            ("transform", pa.string()),
            ("z_scale", pa.float32()),
            ("z_offset", pa.float32()),
            ("detail_class", pa.int32()),
            ("confidence", pa.float32()),
            ("patch_id", pa.string()),
        ]
    )


def _patch_schema() -> pa.Schema:
    return pa.schema(
        [
            ("patch_id", pa.string()),
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("chunk_mask", pa.binary()),
            ("min_extent_chunks", pa.int32()),
            ("detail_class", pa.int32()),
            ("mcal_layers", pa.int32()),
            ("mcly_ids", pa.list_(pa.int32())),
            ("albedo_variance", pa.float32()),
            ("mprr_regions", pa.int32()),
            ("mae_yd", pa.float32()),
        ]
    )


def write_assignments(path: str | Path, assignments: Iterable[ChunkAssignment]) -> None:
    ordered = sorted(
        assignments, key=lambda a: (a.tile_y, a.tile_x, a.chunk)
    )
    table = pa.Table.from_pylist([a.to_row() for a in ordered], schema=_assignment_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_assignments(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()


def write_patches(path: str | Path, patches: Iterable[DonorPatch]) -> None:
    ordered = sorted(patches, key=lambda patch: patch.patch_id)
    table = pa.Table.from_pylist([patch.to_row() for patch in ordered], schema=_patch_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_patches(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()


def write_region_plan_json(
    path: str | Path,
    assignments: Iterable[ChunkAssignment],
    patches: Iterable[DonorPatch],
) -> None:
    payload = {
        "assignments": [a.to_json() for a in sorted(assignments, key=lambda a: (a.tile_y, a.tile_x, a.chunk))],
        "patches": [patch.to_json() for patch in sorted(patches, key=lambda p: p.patch_id)],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_region_plan_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
