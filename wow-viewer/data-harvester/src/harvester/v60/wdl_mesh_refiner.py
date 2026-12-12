"""Donor fine-detail transfer and 4x4 MCNK pack (Spec 314 T012).

Transfer model (relationship map section 4, amendment A3)::

    F_D   = fan(W_D)                       donor WDL fan
    R_D   = H_D - F_D                      donor fine residual above its own fan
    R_w   = warp(R_D; transform, offset)   8 D4 transforms + integer dense-cell offsets
    t     = cosine taper, 0 on the perimeter, 1 at 16 dense cells inward
    H_out = F_T + t * R_w                  compose onto the target fan
    H_out[a] = W_T[a]                      hard-restore the 545 target anchors
    N_out = normalize(-dH/dx, -dH/dy, 1)   recomputed dense normals

Order of operations (relationship map Q4): taper first, then hard-restore the
anchors, so border anchors stay exact and two adjacent tiles whose WDL edges
match keep an exact shared seam.

The warp mirrors ``DonorHeight257Sampler.TransformDensePoint`` exactly: target
dense coordinate ``(x, y)`` maps to donor ``(sx, sy)`` under one of the eight
dihedral transforms, then an integer dense-cell offset is added and the result
is clamped to ``[0, 256]``.  Because 256 is even, every transform preserves the
``(x & 1) == (y & 1)`` parity, so even-integer shifts land on authentic donor
MCVT vertices bit-for-bit.

v1 transfer contract (ratification pending; recorded in
``specs/314-wdl-heightmap-refiner/evidence/mesh-refiner-2026-12-11.md``)::

    TRANSFER_CONTRACT = {
        "schema": "wdl-mesh-transfer-contract-v1",
        "transforms": 8 D4 dihedral transforms,
        "offsets": "integer dense-cell offsets, edge-clamped",
        "taper": "cosine over the outer 16 dense cells",
        "acceptance": "centered MAE <= 28.0 yd (calibration maximum)",
    }

The acceptance threshold is the ceiling of the largest centered MAE measured
between adjacent calibration descriptors in the Alpha Kalidar catalog
(16.397, 27.573, 4.430 yd -> 28.0 yd).  A donor at or below that value is
"matched"; the operator ratifies or replaces the number.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from harvester.v24.lattice import FULL_DIM, INNER_DIM, OUTER_DIM
from harvester.v60.wdl_mesh_catalog import (
    DESCRIPTOR_LEN,
    RECORDS_PER_CHUNK,
    centered_mae,
    chunk_vertices,
    descriptor_from_height,
    descriptor_key_for_tile,
    full_key,
    index_key,
)
from harvester.v60.wdl_normal_refiner import fan_gradients
from harvester.v60.wdl_refiner import DEFAULT_METHOD, height_digest, refine_heightmap

GRID = FULL_DIM  # 257
PITCH = GRID - 1  # 256
CHUNKS_PER_AXIS = 16
PATCH_CHUNKS = 16  # 4x4 chunk block
PATCH_RECORDS = PATCH_CHUNKS * RECORDS_PER_CHUNK  # 2,320 packed records
PATCH_UNIQUE_VERTICES = 33**2 + 32**2  # 2,113 unique vertices
PATCH_BLOCKS_PER_AXIS = CHUNKS_PER_AXIS // 4  # 4

D4_TRANSFORMS = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "flipx",
    "flipy",
    "transpose",
    "antitranspose",
)
TAPER_CELLS = 16
# Centered MAE between adjacent Alpha Kalidar calibration descriptors.
CALIBRATION_CENTERED_MAE_YD = (16.397, 27.573, 4.430)
DEFAULT_ACCEPT_CENTERED_MAE_YD = 28.0

TRANSFER_CONTRACT = {
    "schema": "wdl-mesh-transfer-contract-v1",
    "transforms": list(D4_TRANSFORMS),
    "offsets": "integer dense-cell offsets, edge-clamped",
    "taper": f"cosine over the outer {TAPER_CELLS} dense cells",
    "acceptance": f"centered MAE <= {DEFAULT_ACCEPT_CENTERED_MAE_YD} yd (calibration maximum)",
    "calibration_centered_mae_yd": list(CALIBRATION_CENTERED_MAE_YD),
    "ratification": "pending operator approval",
}

_HEIGHT_DTYPE = np.dtype("<f4")
_NORMAL_DTYPE = np.dtype("<f4")
_MCNR_DTYPE = np.dtype("<i1")


# ---------------------------------------------------------------------------
# D4 warp and taper
# ---------------------------------------------------------------------------


def transform_indices(transform: str, size: int = GRID) -> tuple[np.ndarray, np.ndarray]:
    """Source ``(sy, sx)`` index arrays for ``target[y, x]`` under a D4 transform.

    Mirrors ``DonorHeight257Sampler.TransformDensePoint`` with ``maxCoord = size - 1``.
    """
    if transform not in D4_TRANSFORMS:
        raise ValueError(f"unknown transform {transform!r}. Choose from {D4_TRANSFORMS}.")
    if size < 2:
        raise ValueError("size must be at least 2")
    y, x = np.indices((size, size), dtype=np.int64)
    m = size - 1
    if transform == "identity":
        sx, sy = x, y
    elif transform == "rot90":
        sx, sy = m - y, x
    elif transform == "rot180":
        sx, sy = m - x, m - y
    elif transform == "rot270":
        sx, sy = y, m - x
    elif transform == "flipx":
        sx, sy = m - x, y
    elif transform == "flipy":
        sx, sy = x, m - y
    elif transform == "transpose":
        sx, sy = y, x
    else:  # antitranspose
        sx, sy = m - y, m - x
    return sy, sx


def _offset_pair(offset_cells: tuple[int, int]) -> tuple[int, int]:
    if len(offset_cells) != 2:
        raise ValueError("offset_cells must be a (x, y) pair")
    values = []
    for name, value in zip(("x", "y"), offset_cells, strict=True):
        if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
            raise ValueError(f"offset {name} must be an integer dense-cell shift")
        values.append(int(value))
    return values[0], values[1]


def warp_field(
    field: ArrayLike,
    transform: str = "identity",
    offset_cells: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Apply a D4 transform and an integer dense-cell offset with edge clamping."""
    values = np.asarray(field, dtype=np.float64)
    if values.shape != (GRID, GRID):
        raise ValueError(f"field must have shape {(GRID, GRID)}, got {values.shape}")
    offset_x, offset_y = _offset_pair(offset_cells)
    sy, sx = transform_indices(transform)
    sy = np.clip(sy + offset_y, 0, PITCH)
    sx = np.clip(sx + offset_x, 0, PITCH)
    return values[sy, sx]


def cosine_taper(cells: int = TAPER_CELLS, size: int = GRID) -> np.ndarray:
    """Cosine ramp: 0 on the tile perimeter, 1 at ``cells`` dense cells inward."""
    if not 1 <= cells <= size // 2:
        raise ValueError(f"taper cells must be in 1..{size // 2}")
    axis = np.arange(size, dtype=np.float64)
    edge = np.minimum(axis, size - 1 - axis)
    distance = np.minimum(edge[:, None], edge[None, :])
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip(distance, 0.0, cells) / cells)
    return np.where(distance >= cells, 1.0, ramp)


# ---------------------------------------------------------------------------
# Residual, compose, anchors, normals
# ---------------------------------------------------------------------------


def _anchor_arrays(outer: ArrayLike, inner: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    outer_values = np.asarray(outer, dtype=np.float64)
    inner_values = np.asarray(inner, dtype=np.float64)
    if outer_values.shape != (OUTER_DIM, OUTER_DIM):
        raise ValueError(f"outer must have shape {(OUTER_DIM, OUTER_DIM)}, got {outer_values.shape}")
    if inner_values.shape != (INNER_DIM, INNER_DIM):
        raise ValueError(f"inner must have shape {(INNER_DIM, INNER_DIM)}, got {inner_values.shape}")
    if not np.isfinite(outer_values).all() or not np.isfinite(inner_values).all():
        raise ValueError("WDL anchors must be finite")
    return outer_values, inner_values


def donor_residual(
    donor_height: ArrayLike,
    donor_outer: ArrayLike,
    donor_inner: ArrayLike,
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """``R_D = H_D - fan(W_D)`` in world yards."""
    height = np.asarray(donor_height, dtype=np.float64)
    if height.shape != (GRID, GRID):
        raise ValueError(f"donor_height must have shape {(GRID, GRID)}, got {height.shape}")
    if not np.isfinite(height).all():
        raise ValueError("donor_height must be finite")
    fan = refine_heightmap(donor_outer, donor_inner, method).astype(np.float64)
    return height - fan


def compose_transfer(
    target_outer: ArrayLike,
    target_inner: ArrayLike,
    residual_warped: ArrayLike,
    taper: ArrayLike,
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """``H_out = F_T + t * R_w`` before anchor restoration."""
    fan = refine_heightmap(target_outer, target_inner, method).astype(np.float64)
    residual = np.asarray(residual_warped, dtype=np.float64)
    weight = np.asarray(taper, dtype=np.float64)
    if residual.shape != (GRID, GRID) or weight.shape != (GRID, GRID):
        raise ValueError("residual and taper must both be 257x257")
    return fan + weight * residual


def restore_anchors(height: ArrayLike, outer: ArrayLike, inner: ArrayLike) -> np.ndarray:
    """Hard-restore the 545 WDL anchors (289 outer + 256 inner) exactly."""
    result = np.array(height, dtype=np.float64, copy=True)
    if result.shape != (GRID, GRID):
        raise ValueError(f"height must have shape {(GRID, GRID)}, got {result.shape}")
    outer_values, inner_values = _anchor_arrays(outer, inner)
    result[::16, ::16] = outer_values
    result[8::16, 8::16] = inner_values
    return result


def analytic_normals(height: ArrayLike) -> np.ndarray:
    """``N = normalize(-dh/dx, -dh/dy, 1)`` on the dense grid (grid frame, ch2 up)."""
    field = np.asarray(height, dtype=np.float64)
    if field.shape != (GRID, GRID):
        raise ValueError(f"height must have shape {(GRID, GRID)}, got {field.shape}")
    p, q = fan_gradients(field)
    normals = np.stack((-p, -q, np.ones_like(p)), axis=-1)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / norm


def encode_normals(normals: ArrayLike) -> np.ndarray:
    """Quantise grid-frame normals to signed MCNR bytes (scale 127, clipped)."""
    values = np.asarray(normals, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError(f"normals must end in 3 channels, got {values.shape}")
    scaled = np.rint(values * 127.0)
    return np.ascontiguousarray(np.clip(scaled, -127, 127), dtype=_MCNR_DTYPE)


# ---------------------------------------------------------------------------
# Error probes
# ---------------------------------------------------------------------------


def anchor_max_error(height: ArrayLike, outer: ArrayLike, inner: ArrayLike) -> float:
    """Largest absolute deviation at the 545 WDL anchors."""
    field = np.asarray(height, dtype=np.float64)
    outer_values, inner_values = _anchor_arrays(outer, inner)
    return float(
        max(
            np.abs(field[::16, ::16] - outer_values).max(),
            np.abs(field[8::16, 8::16] - inner_values).max(),
        )
    )


def perimeter_max_error(height: ArrayLike, fan: ArrayLike) -> float:
    """Largest absolute deviation on the tile perimeter against the fan."""
    field = np.asarray(height, dtype=np.float64)
    baseline = np.asarray(fan, dtype=np.float64)
    if field.shape != (GRID, GRID) or baseline.shape != (GRID, GRID):
        raise ValueError("height and fan must both be 257x257")
    edges = (
        np.abs(field[0, :] - baseline[0, :]).max(),
        np.abs(field[-1, :] - baseline[-1, :]).max(),
        np.abs(field[:, 0] - baseline[:, 0]).max(),
        np.abs(field[:, -1] - baseline[:, -1]).max(),
    )
    return float(max(edges))


def shared_edge_max_error(left: ArrayLike, right: ArrayLike, axis: str = "x") -> float:
    """Largest absolute difference on a shared tile edge.

    ``axis="x"`` compares ``left``'s east column with ``right``'s west column;
    ``axis="y"`` compares ``left``'s south row with ``right``'s north row.
    """
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != (GRID, GRID) or b.shape != (GRID, GRID):
        raise ValueError("both tiles must be 257x257")
    if axis == "x":
        return float(np.abs(a[:, -1] - b[:, 0]).max())
    if axis == "y":
        return float(np.abs(a[-1, :] - b[0, :]).max())
    raise ValueError("axis must be 'x' or 'y'")


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferResult:
    """Dense output field, recomputed normals and the receipt metrics."""

    height: np.ndarray  # (257, 257) float32 world yards
    normals: np.ndarray  # (257, 257, 3) float32 grid frame, ch2 up
    residual: np.ndarray  # (257, 257) float64 donor residual before warp
    transform: str
    offset_cells: tuple[int, int]
    metrics: dict


def transfer(
    target_outer: ArrayLike,
    target_inner: ArrayLike,
    donor_height: ArrayLike,
    donor_outer: ArrayLike,
    donor_inner: ArrayLike,
    *,
    transform: str = "identity",
    offset_cells: tuple[int, int] = (0, 0),
    taper_cells: int = TAPER_CELLS,
    method: str = DEFAULT_METHOD,
) -> TransferResult:
    """Transfer the donor's fine residual onto the target and restore its anchors."""
    residual = donor_residual(donor_height, donor_outer, donor_inner, method)
    warped = warp_field(residual, transform, offset_cells)
    taper = cosine_taper(taper_cells)
    composed = compose_transfer(target_outer, target_inner, warped, taper, method)
    restored = restore_anchors(composed, target_outer, target_inner)
    height = np.ascontiguousarray(restored, dtype=_HEIGHT_DTYPE)
    normals = np.ascontiguousarray(analytic_normals(height), dtype=_NORMAL_DTYPE)
    fan = refine_heightmap(target_outer, target_inner, method)
    metrics = {
        "anchor_max_error_yd": anchor_max_error(height, target_outer, target_inner),
        "perimeter_max_error_yd": perimeter_max_error(height, fan),
        "residual_abs_max_yd": float(np.abs(residual).max()),
        "residual_mae_yd": float(np.abs(residual).mean()),
        "height_sha256": height_digest(height),
        "normal_sha256": hashlib.sha256(normals.tobytes()).hexdigest(),
    }
    return TransferResult(
        height=height,
        normals=normals,
        residual=residual,
        transform=transform,
        offset_cells=_offset_pair(offset_cells),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 4x4 MCNK pack
# ---------------------------------------------------------------------------


def pack_patch(
    height: ArrayLike,
    normals: ArrayLike,
    block_x: int = 0,
    block_y: int = 0,
) -> dict:
    """Pack a 4x4 chunk block into ``(16, 145)`` MCVT and ``(16, 145, 3)`` MCNR."""
    field = np.asarray(height, dtype=np.float64)
    normal_field = np.asarray(normals, dtype=np.float64)
    if field.shape != (GRID, GRID):
        raise ValueError(f"height must have shape {(GRID, GRID)}, got {field.shape}")
    if normal_field.shape != (GRID, GRID, 3):
        raise ValueError(f"normals must have shape {(GRID, GRID, 3)}, got {normal_field.shape}")
    if not 0 <= block_x < PATCH_BLOCKS_PER_AXIS or not 0 <= block_y < PATCH_BLOCKS_PER_AXIS:
        raise ValueError(f"block coordinates must be in 0..{PATCH_BLOCKS_PER_AXIS - 1}")

    mcvt = np.empty((PATCH_CHUNKS, RECORDS_PER_CHUNK), dtype=_HEIGHT_DTYPE)
    mcnr = np.empty((PATCH_CHUNKS, RECORDS_PER_CHUNK, 3), dtype=_MCNR_DTYPE)
    chunk_indices = np.empty(PATCH_CHUNKS, dtype=np.int64)
    for dy in range(4):
        for dx in range(4):
            chunk = CHUNKS_PER_AXIS * (4 * block_y + dy) + (4 * block_x + dx)
            gx, gy = chunk_vertices(chunk)
            position = 4 * dy + dx
            mcvt[position] = field[gy, gx]
            mcnr[position] = encode_normals(normal_field[gy, gx])
            chunk_indices[position] = chunk
    return {
        "mcvt": mcvt,
        "mcnr": mcnr,
        "chunk_indices": chunk_indices,
        "block": (int(block_x), int(block_y)),
        "unique_vertices": PATCH_UNIQUE_VERTICES,
    }


def pack_from_height(height: ArrayLike, block_x: int = 0, block_y: int = 0) -> dict:
    """Recompute normals from a height field, then pack the 4x4 block."""
    field = np.asarray(height, dtype=np.float64)
    return pack_patch(field, analytic_normals(field), block_x, block_y)


def patch_digest(patch: dict) -> str:
    """SHA-256 over the packed MCVT and MCNR bytes."""
    digest = hashlib.sha256()
    digest.update(b"wdl-mesh-patch-v1\0")
    digest.update(np.ascontiguousarray(patch["mcvt"], dtype=_HEIGHT_DTYPE).tobytes())
    digest.update(np.ascontiguousarray(patch["mcnr"], dtype=_MCNR_DTYPE).tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Catalog access and descriptor helpers
# ---------------------------------------------------------------------------


def split_descriptor(descriptor: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Split a 545-value descriptor into ``(17, 17)`` outer and ``(16, 16)`` inner."""
    values = np.asarray(descriptor, dtype=np.float64)
    if values.shape != (DESCRIPTOR_LEN,):
        raise ValueError(f"descriptor must have {DESCRIPTOR_LEN} values, got {values.shape}")
    outer = values[: OUTER_DIM * OUTER_DIM].reshape(OUTER_DIM, OUTER_DIM)
    inner = values[OUTER_DIM * OUTER_DIM :].reshape(INNER_DIM, INNER_DIM)
    return outer, inner


def parse_descriptor_key(key: str) -> dict:
    """Parse ``wdl/v1/<lane>/<build>/<map>/<x>_<y>/<digest>`` into its identity."""
    parts = key.split("/")
    if parts and parts[-1] == "descriptor":
        parts = parts[:-1]
    if len(parts) != 7 or parts[0] != "wdl" or parts[1] != "v1":
        raise ValueError(f"not a descriptor key: {key}")
    x_text, y_text = parts[5].split("_")
    return {
        "lane": parts[2],
        "build": parts[3],
        "map": parts[4],
        "x": int(x_text),
        "y": int(y_text),
        "digest": parts[6],
    }


def load_catalog_tile(catalog, build: str, map_name: str, x: int, y: int) -> dict:
    """Read one tile's descriptor, full arrays and index record from the catalog."""
    descriptor_key = descriptor_key_for_tile(catalog, build, map_name, x, y)
    descriptor = catalog.read_array(descriptor_key)
    outer, inner = split_descriptor(descriptor)
    record = catalog.read_record(index_key(build, map_name, x, y))
    if record is None:
        raise KeyError(f"mesh/v1/{build}/{map_name}/{x}_{y}")
    return {
        "build": build,
        "map": map_name,
        "x": int(x),
        "y": int(y),
        "descriptor": descriptor,
        "descriptor_key": descriptor_key,
        "descriptor_digest": record.get("descriptor_digest"),
        "outer": outer,
        "inner": inner,
        "height": np.asarray(
            catalog.read_array(full_key(build, map_name, x, y, "height_257")), dtype="<f4"
        ),
        "normal": np.asarray(
            catalog.read_array(full_key(build, map_name, x, y, "normal_xyz")), dtype="<f4"
        ),
        "mask": np.asarray(
            catalog.read_array(full_key(build, map_name, x, y, "normal_mask")), dtype=bool
        ),
        "normal_frame": record.get("normal_frame"),
        "source_row": record.get("source_row"),
        "source_index_sha256": record.get("source_index_sha256"),
        "tile_sha256": record.get("tile_sha256"),
    }


def donor_fan_anchors(donor_height: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Fallback donor anchors sampled from its own height field."""
    descriptor = descriptor_from_height(np.asarray(donor_height, dtype="<f4"))
    return split_descriptor(descriptor)


def match_metrics(target_descriptor: ArrayLike, donor_descriptor: ArrayLike) -> dict:
    """Vertically-centered MAE, absolute MAE and offset between two descriptors."""
    centered, absolute, offset = centered_mae(target_descriptor, donor_descriptor)
    return {
        "centered_mae_yd": centered,
        "absolute_mae_yd": absolute,
        "offset_yd": offset,
        "accepted": centered <= DEFAULT_ACCEPT_CENTERED_MAE_YD,
        "accept_threshold_yd": DEFAULT_ACCEPT_CENTERED_MAE_YD,
    }


def calibration_threshold(samples: ArrayLike) -> float:
    """Ceiling of the largest calibration centered MAE (the v1 acceptance rule)."""
    values = [float(value) for value in np.asarray(samples, dtype=np.float64).reshape(-1)]
    if not values:
        raise ValueError("calibration samples must not be empty")
    return float(np.ceil(max(values)))


# ---------------------------------------------------------------------------
# Output writing and verification
# ---------------------------------------------------------------------------


def write_patch(output: Path, patch: dict) -> dict:
    """Write the packed patch arrays and a JSON sidecar; return the sidecar."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "patch_mcvt_16x145.npy", patch["mcvt"], allow_pickle=False)
    np.save(output / "patch_mcnr_16x145x3.npy", patch["mcnr"], allow_pickle=False)
    sidecar = {
        "schema": "wdl-mesh-patch-v1",
        "block": list(patch["block"]),
        "chunk_indices": [int(value) for value in patch["chunk_indices"]],
        "mcvt_shape": list(patch["mcvt"].shape),
        "mcnr_shape": list(patch["mcnr"].shape),
        "packed_records": int(patch["mcvt"].size),
        "unique_vertices": int(patch["unique_vertices"]),
        "mcvt_sha256": hashlib.sha256(patch["mcvt"].tobytes()).hexdigest(),
        "mcnr_sha256": hashlib.sha256(patch["mcnr"].tobytes()).hexdigest(),
        "patch_sha256": patch_digest(patch),
        "units": "absolute world yards",
        "normal_frame": "grid ch2 up",
    }
    (output / "patch.json").write_text(
        json.dumps(sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return sidecar


def write_transfer(
    output: Path,
    target: dict,
    donor: dict,
    result: TransferResult,
    patch: dict,
    *,
    method: str = DEFAULT_METHOD,
    selection: str = "explicit",
) -> dict:
    """Write the NPY, viewer PNG/JSON, patch and transfer report under ``output``."""
    from harvester.v60.wdl_refiner_benchmark import write_heightmap, write_json
    from harvester.v60.wdl_store import TileKey

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    key = TileKey(target["build"], target["map"], target["x"], target["y"])
    write_heightmap(output, key, result.height)
    sidecar = write_patch(output, patch)
    report = {
        "schema": "wdl-mesh-transfer-v1",
        "contract": TRANSFER_CONTRACT,
        "method": method,
        "target": {
            "build": target["build"],
            "map": target["map"],
            "x": target["x"],
            "y": target["y"],
            "descriptor_key": target["descriptor_key"],
            "descriptor_digest": target["descriptor_digest"],
            "tile_sha256": target["tile_sha256"],
            "source_row": target["source_row"],
            "source_index_sha256": target["source_index_sha256"],
            "normal_frame": target["normal_frame"],
        },
        "donor": {
            "build": donor["build"],
            "map": donor["map"],
            "x": donor["x"],
            "y": donor["y"],
            "descriptor_key": donor["descriptor_key"],
            "descriptor_digest": donor["descriptor_digest"],
            "tile_sha256": donor["tile_sha256"],
            "source_row": donor["source_row"],
            "source_index_sha256": donor["source_index_sha256"],
            "normal_frame": donor["normal_frame"],
        },
        "donor_selection": selection,
        "match": match_metrics(target["descriptor"], donor["descriptor"]),
        "transform": result.transform,
        "offset_cells": list(result.offset_cells),
        "taper_cells": TAPER_CELLS,
        "metrics": result.metrics,
        "patch": sidecar,
        "outputs": {
            "height_npy": "height_257.npy",
            "viewer_png": f"tile_{target['x']}_{target['y']}_height_257.png",
            "viewer_json": f"tile_{target['x']}_{target['y']}_height_257.json",
            "patch_mcvt": "patch_mcvt_16x145.npy",
            "patch_mcnr": "patch_mcnr_16x145x3.npy",
            "patch_json": "patch.json",
        },
    }
    write_json(output / "transfer.json", report)
    return report


def verify_transfer(
    target_outer: ArrayLike,
    target_inner: ArrayLike,
    donor_height: ArrayLike,
    donor_outer: ArrayLike,
    donor_inner: ArrayLike,
    *,
    transform: str = "identity",
    offset_cells: tuple[int, int] = (0, 0),
    taper_cells: int = TAPER_CELLS,
    method: str = DEFAULT_METHOD,
    neighbor_height: ArrayLike | None = None,
    neighbor_axis: str = "x",
) -> dict:
    """Assert anchors, perimeter, optional shared edge and two-run determinism."""
    first = transfer(
        target_outer,
        target_inner,
        donor_height,
        donor_outer,
        donor_inner,
        transform=transform,
        offset_cells=offset_cells,
        taper_cells=taper_cells,
        method=method,
    )
    second = transfer(
        target_outer,
        target_inner,
        donor_height,
        donor_outer,
        donor_inner,
        transform=transform,
        offset_cells=offset_cells,
        taper_cells=taper_cells,
        method=method,
    )
    report = {
        "schema": "wdl-mesh-transfer-verify-v1",
        "anchor_max_error_yd": first.metrics["anchor_max_error_yd"],
        "perimeter_max_error_yd": first.metrics["perimeter_max_error_yd"],
        "anchors_exact": first.metrics["anchor_max_error_yd"] == 0.0,
        "perimeter_matches_fan": first.metrics["perimeter_max_error_yd"] == 0.0,
        "deterministic": bool(
            first.height.tobytes() == second.height.tobytes()
            and first.normals.tobytes() == second.normals.tobytes()
        ),
        "height_sha256": first.metrics["height_sha256"],
        "normal_sha256": first.metrics["normal_sha256"],
        "shared_edge_max_yd": None,
        "shared_edge_axis": None,
    }
    if neighbor_height is not None:
        report["shared_edge_max_yd"] = shared_edge_max_error(
            first.height, neighbor_height, neighbor_axis
        )
        report["shared_edge_axis"] = neighbor_axis
    return report
