"""Height-field IO for Spec 317 (T006).

The interchange format between the Python estimator and the C# writer is a
257x257 float32 height field in yards, plus a confidence grid, the 256x256
object mask and the calibration record. Arrays are written as canonical
little-endian float32 so the SHA-256 is stable across machines.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

GRID = 257
TILE_CELLS = 256
CHUNKS = 256
WORLD_MIN_YD = -20000.0
WORLD_MAX_YD = 20000.0

HEIGHT_INDEX_COLUMNS = (
    "tile_x",
    "tile_y",
    "model_key",
    "calibration_kind",
    "a",
    "b",
    "anchor_max_error",
    "masked_fraction",
    "confidence_mean",
    "sha256",
)


class HeightFieldError(ValueError):
    """A height field violates the Spec 317 contract."""


@dataclass(frozen=True)
class HeightField:
    """One tile's estimate: dense height, confidence, object mask, calibration."""

    height_257: np.ndarray
    confidence_257: np.ndarray
    mask_256: np.ndarray
    calibration: dict[str, Any]
    sha256: str


def canonical_bytes(array: Any) -> bytes:
    """Little-endian, C-contiguous float32 bytes (the hashing contract)."""
    values = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
    return values.tobytes()


def array_sha256(array: Any) -> str:
    return hashlib.sha256(canonical_bytes(array)).hexdigest()


def validate_height(
    height: Any,
    confidence: Any | None = None,
    mask: Any | None = None,
) -> None:
    """Fail closed on shape, finiteness, world bounds and value ranges."""
    values = np.asarray(height)
    if values.shape != (GRID, GRID):
        raise HeightFieldError(f"height_257 must be ({GRID}, {GRID}), got {values.shape}")
    if not np.isfinite(values).all():
        raise HeightFieldError("non_finite_height")
    if float(np.abs(values).max()) > WORLD_MAX_YD:
        raise HeightFieldError("out_of_world_bounds")
    if confidence is not None:
        conf = np.asarray(confidence)
        if conf.shape != (GRID, GRID):
            raise HeightFieldError(f"confidence_257 must be ({GRID}, {GRID}), got {conf.shape}")
        if not np.isfinite(conf).all():
            raise HeightFieldError("non_finite_confidence")
        if float(conf.min()) < 0.0 or float(conf.max()) > 1.0:
            raise HeightFieldError("confidence_out_of_range")
    if mask is not None:
        values_mask = np.asarray(mask)
        if values_mask.shape != (TILE_CELLS, TILE_CELLS):
            raise HeightFieldError(
                f"mask_256 must be ({TILE_CELLS}, {TILE_CELLS}), got {values_mask.shape}"
            )
        if not np.isfinite(values_mask).all():
            raise HeightFieldError("non_finite_mask")
        if float(values_mask.min()) < 0.0 or float(values_mask.max()) > 1.0:
            raise HeightFieldError("mask_out_of_range")


def write_height_npz(
    path: str | Path,
    height: Any,
    confidence: Any,
    mask: Any,
    calibration: dict[str, Any],
) -> HeightField:
    """Write one tile's estimate and return the validated record."""
    validate_height(height, confidence, mask)
    height_257 = np.ascontiguousarray(np.asarray(height, dtype="<f4"))
    confidence_257 = np.ascontiguousarray(np.asarray(confidence, dtype="<f4"))
    mask_256 = np.ascontiguousarray(np.asarray(mask, dtype="<f4"))
    digest = array_sha256(height_257)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        height_257=height_257,
        confidence_257=confidence_257,
        mask_256=mask_256,
        calibration=np.asarray(json.dumps(calibration, sort_keys=True)),
    )
    return HeightField(height_257, confidence_257, mask_256, dict(calibration), digest)


def read_height_npz(path: str | Path) -> HeightField:
    with np.load(Path(path), allow_pickle=False) as payload:
        height_257 = np.asarray(payload["height_257"], dtype="<f4")
        confidence_257 = np.asarray(payload["confidence_257"], dtype="<f4")
        mask_256 = np.asarray(payload["mask_256"], dtype="<f4")
        calibration = json.loads(str(payload["calibration"]))
    validate_height(height_257, confidence_257, mask_256)
    return HeightField(
        height_257,
        confidence_257,
        mask_256,
        dict(calibration),
        array_sha256(height_257),
    )


def _height_index_schema() -> pa.Schema:
    return pa.schema(
        [
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("model_key", pa.string()),
            ("calibration_kind", pa.string()),
            ("a", pa.float32()),
            ("b", pa.float32()),
            ("anchor_max_error", pa.float32()),
            ("masked_fraction", pa.float32()),
            ("confidence_mean", pa.float32()),
            ("sha256", pa.string()),
        ]
    )


def write_height_index(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write the per-tile index; rows are sorted by (tile_y, tile_x)."""
    ordered = sorted(rows, key=lambda row: (int(row["tile_y"]), int(row["tile_x"])))
    table = pa.Table.from_pylist(ordered, schema=_height_index_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_height_index(path: str | Path) -> list[dict[str, Any]]:
    table = pq.read_table(Path(path))
    return table.to_pylist()
