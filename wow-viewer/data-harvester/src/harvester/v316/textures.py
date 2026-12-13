"""Texture-PNG lane (Spec 316 T031, A1).

Stores decoded PNGs content-addressed under ``textures/<build_id>/`` and records
the measured ``has_alpha``, dimensions and source BLP digest. The raw BLP stays
addressable through ``source_blp_sha256``; the PNG lane never replaces it.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from .contracts import SCHEMA_VERSION

TEXTURE_SCHEMA = pa.schema(
    [
        ("texture_id", pa.int32()),
        ("dbc_name", pa.string()),
        ("scope", pa.string()),
        ("model_path", pa.string()),
        ("texture_slot", pa.int32()),
        ("source_blp_path", pa.string()),
        ("source_blp_sha256", pa.string()),
        ("png_sha256", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("has_alpha", pa.bool_()),
        ("decode_profile", pa.string()),
        ("rgba_sha256", pa.string()),
    ]
)


def _measure_png(png_bytes: bytes) -> tuple[int, int, bool, str]:
    image = Image.open(io.BytesIO(png_bytes))
    image.load()
    rgba = image.convert("RGBA")
    array = np.asarray(rgba, dtype=np.uint8)
    has_alpha = bool((array[..., 3] != 255).any())
    return image.width, image.height, has_alpha, hashlib.sha256(array.tobytes()).hexdigest()


def store_texture(
    archive: Path | str,
    build_id: str,
    png_bytes: bytes,
    *,
    texture_id: int = -1,
    scope: str = "tileset",
    model_path: str = "",
    texture_slot: int = 0,
    source_blp_path: str = "",
    source_blp_sha256: str = "",
    decode_profile: str = "external",
    dbc_name: str = "",
) -> dict[str, Any]:
    """Store one PNG and append its index row."""
    if scope not in ("tileset", "object"):
        raise ValueError(f"scope must be 'tileset' or 'object', got {scope!r}")
    root = Path(archive)
    target = root / "textures" / build_id
    target.mkdir(parents=True, exist_ok=True)
    png_sha = hashlib.sha256(png_bytes).hexdigest()
    png_path = target / f"{png_sha}.png"
    if not png_path.exists():
        png_path.write_bytes(png_bytes)
    width, height, has_alpha, rgba_sha = _measure_png(png_bytes)
    row = {
        "texture_id": int(texture_id),
        "dbc_name": dbc_name,
        "scope": scope,
        "model_path": model_path,
        "texture_slot": int(texture_slot),
        "source_blp_path": source_blp_path,
        "source_blp_sha256": source_blp_sha256,
        "png_sha256": png_sha,
        "width": width,
        "height": height,
        "has_alpha": has_alpha,
        "decode_profile": decode_profile,
        "rgba_sha256": rgba_sha,
    }
    index_path = target / "index.parquet"
    table = pa.Table.from_pylist([row], schema=TEXTURE_SCHEMA)
    if index_path.exists():
        existing = pq.read_table(index_path)
        keep = existing.filter(pc.not_equal(existing["png_sha256"], png_sha))
        table = pa.concat_tables([keep, table], promote_options="default")
    pq.write_table(table, index_path)
    return {**row, "schema_version": SCHEMA_VERSION}


def load_texture_index(archive: Path | str, build_id: str) -> list[dict[str, Any]]:
    path = Path(archive) / "textures" / build_id / "index.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()
