"""Tests for the Spec 319 A2 alpha-mask-guided swath matcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from harvester.v316.pastes import (
    BLOCK_SCHEMA,
    INSTANCE_SCHEMA,
    PATTERN_SCHEMA,
    chunk_alpha_signature,
)
from harvester.v319.swaths import (
    Swath,
    alpha_crop_rgb,
    alpha_key_grid,
    discover_swaths,
    load_dev_alpha_grid,
    minimap_crop_corr,
    query_swath,
)


def _empty_keys() -> list[str]:
    return [""] * 256


def _write_alpha(path: Path, grid: np.ndarray) -> None:
    path.write_bytes(np.asarray(grid, dtype="<f4").tobytes())


def test_alpha_grid_round_trip_and_signature_reuse(tmp_path: Path) -> None:
    grid = np.zeros((256, 256, 4), dtype=np.float32)
    grid[32:48, 48:64, 1] = 0.75
    grid[32:48, 48:64, 3] = 0.25
    path = tmp_path / "development_7_9_tex0_alpha.bin"
    _write_alpha(path, grid)

    loaded = load_dev_alpha_grid(path)
    assert loaded.shape == (256, 256, 4)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, grid)

    keys = alpha_key_grid(loaded)
    assert len(keys) == 256
    assert keys[2 * 16 + 3] == chunk_alpha_signature(grid, 2 * 16 + 3)
    assert keys[0] == ""


def test_discover_swaths_on_synthetic_block_pattern() -> None:
    keys = _empty_keys()
    for row in range(2, 5):
        for col in range(3, 5):
            keys[row * 16 + col] = "AAAA"
    keys[10 * 16 + 10] = "BBBB"

    swaths = discover_swaths(keys, min_chunks=4)
    assert len(swaths) == 1
    swath = swaths[0]
    assert swath.key == "AAAA"
    assert swath.chunk_count == 6
    assert swath.rect == (2, 3, 3, 2)
    assert swath.members == tuple(sorted(swath.members))
    assert 10 * 16 + 10 not in swath.members


def test_discover_swaths_key_alias_tolerance() -> None:
    keys = _empty_keys()
    keys[1 * 16 + 1] = "A"
    keys[1 * 16 + 2] = "B"
    swaths = discover_swaths(keys, 2, key_alias={"A": "C", "B": "C"})
    assert len(swaths) == 1
    assert swaths[0].key == "C"
    assert swaths[0].chunk_count == 2


def _write_synthetic_atlas(atlas_dir: Path) -> None:
    atlas_dir.mkdir(parents=True, exist_ok=True)
    pattern = {
        "pattern_id": "AAAA",
        "signal": "alpha",
        "chunk_count": 6,
        "tile_count": 1,
        "mcvt_sha256": "",
        "mcnr_sha256": "",
        "alpha_sha256": "a" * 64,
        "mcly_tuple": [1, 1, 0, 0],
        "first_address": "test_build/TestMap/1_1/88/alpha",
    }
    pq.write_table(pa.Table.from_pylist([pattern], schema=PATTERN_SCHEMA), atlas_dir / "patterns.parquet")

    instances = []
    for row in range(5, 8):
        for col in range(8, 10):
            chunk = row * 16 + col
            instances.append(
                {
                    "pattern_id": "AAAA",
                    "signal": "alpha",
                    "block_id": "block1",
                    "build_id": "test_build",
                    "map": "TestMap",
                    "tile_x": 1,
                    "tile_y": 1,
                    "chunk": chunk,
                    "block_width": 2,
                    "block_height": 3,
                    "address": f"test_build/TestMap/1_1/{chunk}/alpha",
                }
            )
    pq.write_table(
        pa.Table.from_pylist(instances, schema=INSTANCE_SCHEMA), atlas_dir / "instances.parquet"
    )

    block = {
        "block_id": "block1",
        "pattern_id": "AAAA",
        "signal": "alpha",
        "build_id": "test_build",
        "map": "TestMap",
        "tile_x": 1,
        "tile_y": 1,
        "row_min": 5,
        "col_min": 8,
        "width": 2,
        "height": 3,
        "chunk_count": 6,
    }
    pq.write_table(pa.Table.from_pylist([block], schema=BLOCK_SCHEMA), atlas_dir / "blocks.parquet")


def test_query_swath_on_synthetic_atlas(tmp_path: Path) -> None:
    atlas_dir = tmp_path / "atlas"
    _write_synthetic_atlas(atlas_dir)
    members = tuple(row * 16 + col for row in range(1, 4) for col in range(2, 4))
    swath = Swath(key="AAAA", members=members, row_min=1, col_min=2, height=3, width=2)

    candidates = query_swath(swath, atlas_dir)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert (candidate.build_id, candidate.map, candidate.tile_x, candidate.tile_y) == (
        "test_build",
        "TestMap",
        1,
        1,
    )
    assert (candidate.offset_row, candidate.offset_col) == (-4, -6)
    assert candidate.matched_chunks == 6
    assert candidate.alpha_score == 1.0
    assert candidate.block_id == "block1"


def test_query_swath_rejects_partial_offset(tmp_path: Path) -> None:
    atlas_dir = tmp_path / "atlas"
    _write_synthetic_atlas(atlas_dir)
    # A 3x3 swath cannot fit inside the 3x2 donor block at any constant offset.
    oversized = Swath(
        key="AAAA",
        members=tuple(row * 16 + col for row in range(1, 4) for col in range(2, 5)),
        row_min=1,
        col_min=2,
        height=3,
        width=3,
    )
    assert query_swath(oversized, atlas_dir) == []
    # The 3x2 swath does match at a constant offset.
    members = tuple(row * 16 + col for row in range(1, 4) for col in range(2, 4))
    swath = Swath(key="AAAA", members=members, row_min=1, col_min=2, height=3, width=2)
    assert query_swath(swath, atlas_dir)


def test_minimap_crop_corr_on_synthetic_images() -> None:
    rng = np.random.default_rng(1234)
    dev = rng.random((256, 256, 3), dtype=np.float32) * 255.0
    donor = rng.random((256, 256, 3), dtype=np.float32) * 255.0
    donor[64:112, 80:112] = dev[32:80, 48:80]

    # Same crop, translated by offset (-2, -2) chunks.
    matched = minimap_crop_corr(dev, donor, (2, 3, 3, 2), (-2, -2))
    assert matched > 0.999
    # Wrong offset samples unrelated minimap content.
    wrong = minimap_crop_corr(dev, donor, (2, 3, 3, 2), (0, 0))
    assert wrong < matched - 0.2
    # Out-of-bounds crop is a safe zero, never a crash.
    assert minimap_crop_corr(dev, donor, (15, 15, 3, 2), (0, 0)) == 0.0


def test_no_single_chunk_placement_invariant() -> None:
    keys = _empty_keys()
    keys[4 * 16 + 4] = "SINGLE"
    for row in range(8, 12):
        for col in range(1, 5):
            keys[row * 16 + col] = "BLOCK"

    swaths = discover_swaths(keys, min_chunks=4)
    assert swaths
    assert all(swath.chunk_count >= 4 for swath in swaths)
    assert all(4 * 16 + 4 not in swath.members for swath in swaths)


def test_alpha_crop_rgb_shape() -> None:
    grid = np.zeros((256, 256, 4), dtype=np.float32)
    grid[..., 0] = 0.5
    crop = alpha_crop_rgb(grid, (1, 2, 3, 2))
    assert crop.shape == (48, 32, 3)
    assert float(crop.min()) >= 0.0
    assert float(crop.max()) <= 1.0
