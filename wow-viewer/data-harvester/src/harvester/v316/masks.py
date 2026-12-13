"""Object and liquid masks (Spec 316 T029).

Rasterizes placement footprints and liquid instance rectangles into the
257x257 / 256x256 mask kinds. The mask math is independent of storage; the
ragged placement/liquid rows land with the Phase 7 storage work.
"""

from __future__ import annotations

import numpy as np


def rasterize_object_mask(
    placements: list[dict[str, float]],
    *,
    size: int = 257,
    default_radius_cells: float = 2.0,
) -> np.ndarray:
    """Rasterize placements (tile-normalized ``x``/``y`` in 0..1) into a mask."""
    mask = np.zeros((size, size), dtype=np.float32)
    for placement in placements:
        x = float(placement.get("x", 0.0))
        y = float(placement.get("y", 0.0))
        radius = float(placement.get("radius", default_radius_cells / (size - 1)))
        cx = int(round(x * (size - 1)))
        cy = int(round(y * (size - 1)))
        r = max(1, int(round(radius * (size - 1))))
        x0, x1 = max(0, cx - r), min(size, cx + r + 1)
        y0, y1 = max(0, cy - r), min(size, cy + r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], disk.astype(np.float32))
    return mask


def liquid_mask_from_instances(
    instances: list[dict[str, int]],
    *,
    size: int = 257,
) -> np.ndarray:
    """Rasterize liquid instances (chunk row/col + cell rect) into a mask."""
    mask = np.zeros((size, size), dtype=np.float32)
    cells_per_side = 256
    scale = (size - 1) / cells_per_side
    for instance in instances:
        chunk_row = int(instance.get("chunk_row", 0))
        chunk_col = int(instance.get("chunk_col", 0))
        x_offset = int(instance.get("x_offset", 0))
        y_offset = int(instance.get("y_offset", 0))
        width = int(instance.get("width", 0))
        height = int(instance.get("height", 0))
        if width <= 0 or height <= 0:
            continue
        x0 = int(round((chunk_col * 16 + x_offset) * scale))
        y0 = int(round((chunk_row * 16 + y_offset) * scale))
        x1 = int(round((chunk_col * 16 + x_offset + width) * scale))
        y1 = int(round((chunk_row * 16 + y_offset + height) * scale))
        mask[max(0, y0) : min(size, y1), max(0, x0) : min(size, x1)] = 1.0
    return mask
