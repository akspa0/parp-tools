"""Synthesized-minimap lane (Spec 316 T033, A3).

Tiles that exist in the archives but are unlinked/out-of-bounds/absent from the
WDT hide development-era data. This lane synthesizes a minimap from the stored
height field and writes it to a **labeled derived layer** with generator identity
and similarity evidence — never into the source signal layer (A2).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .contracts import SCHEMA_VERSION

MINIMAP_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("png_sha256", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("generator", pa.string()),
        ("derivation", pa.string()),
        ("similarity_to_source", pa.float64()),
    ]
)


def synthesize_minimap(
    height_257: np.ndarray,
    *,
    size: int = 256,
    light_azimuth_deg: float = 315.0,
    light_altitude_deg: float = 45.0,
) -> np.ndarray:
    """Hillshade a 257x257 height field into an RGB minimap."""
    height = np.asarray(height_257, dtype=np.float64)
    if height.shape != (257, 257):
        raise ValueError(f"height_257 must be (257,257), got {height.shape}")
    step = 257 / size
    coords = (np.arange(size) * step).astype(int)
    sampled = height[np.ix_(coords, coords)]
    dy, dx = np.gradient(sampled)
    azimuth = np.deg2rad(light_azimuth_deg)
    altitude = np.deg2rad(light_altitude_deg)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    shade = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    shade = np.clip(shade, 0.0, 1.0)
    rgb = np.stack([shade, shade, shade], axis=-1)
    return (rgb * 255.0).round().astype(np.uint8)


def store_synthesized_minimap(
    archive: Path | str,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    rgb: np.ndarray,
    *,
    generator: str = "hillshade-v1",
    similarity_to_source: float = 0.0,
) -> dict[str, Any]:
    """Write a synthesized minimap into the labeled derived layer."""
    root = Path(archive)
    target = root / "derived" / "minimaps" / build_id / map_name
    target.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buffer, format="PNG")
    png_bytes = buffer.getvalue()
    png_sha = hashlib.sha256(png_bytes).hexdigest()
    (target / f"{tile_x}_{tile_y}.png").write_bytes(png_bytes)
    row = {
        "build_id": build_id,
        "map": map_name,
        "tile_x": tile_x,
        "tile_y": tile_y,
        "png_sha256": png_sha,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "generator": generator,
        "derivation": "derived:synthesized-minimap",
        "similarity_to_source": float(similarity_to_source),
    }
    index_path = target / "index.parquet"
    if index_path.exists():
        existing = [
            r
            for r in pq.read_table(index_path).to_pylist()
            if not (
                r["map"] == map_name
                and int(r["tile_x"]) == tile_x
                and int(r["tile_y"]) == tile_y
            )
        ]
        table = pa.Table.from_pylist(existing + [row], schema=MINIMAP_SCHEMA)
    else:
        table = pa.Table.from_pylist([row], schema=MINIMAP_SCHEMA)
    pq.write_table(table, index_path)
    (target / "meta.json").write_text(
        json.dumps(
            {
                "generator": generator,
                "derivation": "derived:synthesized-minimap",
                "schema_version": SCHEMA_VERSION,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {**row, "schema_version": SCHEMA_VERSION}
