"""Real minimap_rgb import lane (Spec 316 A12 T053).

The authored client BLP is decoded by the C# exporter (``BlpRgbReader``) into a
256x256x3 RGB grid. This module imports that decoded grid as a ``donor-stream-v1``
frame so the generic ``build`` verb can ingest it into the archive. No synthesis
happens here: the pixels are the client's, and the source BLP digest is carried
on the frame for provenance.
"""

from __future__ import annotations

from typing import Any, BinaryIO

import numpy as np

from .contracts import resolve_era_profile
from .stream import SENTINEL, make_header, write_frame

MINIMAP_SHAPE: tuple[int, int, int] = (256, 256, 3)


def real_minimap_frame(
    *,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    rgb: np.ndarray,
    source_blp_path: str,
    source_blp_sha256: str,
) -> tuple[dict[str, Any], bytes]:
    """Build the contract-complete header and payload for one real minimap frame."""
    array = np.asarray(rgb, dtype=np.uint8)
    if array.shape != MINIMAP_SHAPE:
        raise ValueError(f"minimap_rgb must be {MINIMAP_SHAPE}, got {array.shape}")
    payload = array.tobytes()
    header = make_header(
        build_id=build_id,
        map_name=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        kind="minimap_rgb",
        dtype="uint8",
        shape=MINIMAP_SHAPE,
        payload=payload,
        source_path=source_blp_path,
        source_sha256=source_blp_sha256,
        era_profile=resolve_era_profile(build_id).value,
        derivation="harvested:authored-minimap-blp",
    )
    return header, payload


def write_real_minimap_stream(stream: BinaryIO, **kwargs: Any) -> dict[str, Any]:
    """Write one real minimap frame plus the stream sentinel; return its header."""
    header, payload = real_minimap_frame(**kwargs)
    write_frame(stream, header, payload)
    stream.write(SENTINEL)
    return header
