"""Shared fixtures for the Spec 317 tests (T003)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from harvester.v317.heightio import GRID, TILE_CELLS


@pytest.fixture
def height_field() -> np.ndarray:
    """A smooth 257x257 field with a few yards of relief."""
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    return (np.sin(x / 24.0) * 6.0 + np.cos(y / 31.0) * 4.0 + 100.0).astype(np.float32)


@pytest.fixture
def confidence_grid() -> np.ndarray:
    return np.full((GRID, GRID), 0.8, dtype=np.float32)


@pytest.fixture
def mask_grid() -> np.ndarray:
    mask = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.float32)
    mask[64:96, 64:96] = 1.0
    return mask


@pytest.fixture
def minimap_png(tmp_path):
    path = tmp_path / "development_0_0.png"
    rng = np.random.default_rng(317)
    pixels = rng.integers(0, 256, size=(TILE_CELLS, TILE_CELLS, 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").save(path)
    return path


@pytest.fixture
def wdl_anchors() -> tuple[np.ndarray, np.ndarray]:
    outer = np.linspace(90.0, 110.0, 17 * 17, dtype=np.float32).reshape(17, 17)
    inner = np.linspace(92.0, 108.0, 16 * 16, dtype=np.float32).reshape(16, 16)
    return outer, inner


@pytest.fixture
def manifest_row():
    def _row(tile_x: int = 0, tile_y: int = 0, **overrides):
        row = {
            "tile_x": tile_x,
            "tile_y": tile_y,
            "action": "rebuilt",
            "source": "estimate",
            "model_key": "depthanything-v2-comfyui@vitl",
            "confidence": 0.8,
            "curation_verdict": "accepted",
            "curation_reason": "",
            "object_mask": "present",
            "chunks_written": 256,
            "missing_chunks": 0,
            "donor_chunks": 0,
            "estimate_chunks": 256,
            "prior_chunks": 0,
            "seam_max_error_yd": 0.0,
            "mccv": True,
            "textures": False,
            "adt_sha256": "a" * 64,
            "base_sha256": None,
        }
        row.update(overrides)
        return row

    return _row
