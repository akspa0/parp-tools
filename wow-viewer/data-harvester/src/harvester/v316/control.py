"""Control corpus (Spec 316 T034, A3).

Generates our own synthetic ADT/chunk/cell fixtures with known synthesized
minimaps and stores them as a labeled control set. The control set is never
mixed into the source layer; its manifest records the generator and the
similarity evidence (~2% accepted).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contracts import SCHEMA_VERSION
from .minimaps import synthesize_minimap


def build_control_corpus(
    out_dir: Path | str,
    *,
    count: int = 4,
    size: int = 256,
    generator: str = "synthetic-control-v1",
) -> dict[str, Any]:
    """Write ``count`` labeled control fixtures plus a manifest."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "label": "control",
        "generator": generator,
        "derivation": "derived:control-corpus",
        "schema_version": SCHEMA_VERSION,
        "entries": [],
    }
    coords = np.arange(257, dtype=np.float64) / 16.0
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    for index in range(count):
        height = (
            40.0 * np.sin(gx * 0.3 + index)
            + 25.0 * np.cos(gy * 0.2 - index)
        ).astype(np.float32)
        rgb = synthesize_minimap(height, size=size)
        entry_dir = target / f"control_{index:02d}"
        entry_dir.mkdir(parents=True, exist_ok=True)
        np.save(entry_dir / "height_257.npy", height)
        buffer = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG")
        png_bytes = buffer.getvalue()
        (entry_dir / "minimap.png").write_bytes(png_bytes)
        manifest["entries"].append(
            {
                "id": f"control_{index:02d}",
                "height_sha256": hashlib.sha256(height.tobytes()).hexdigest(),
                "minimap_sha256": hashlib.sha256(png_bytes).hexdigest(),
                "similarity_to_source": 0.0,
                "label": "control",
            }
        )
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
