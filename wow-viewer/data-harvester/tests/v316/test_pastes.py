"""Paste-atlas tests (Spec 316 A6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from harvester.v316.pastes import (
    build_paste_atlas,
    chunk_key_grid,
    chunk_pattern_key,
    grow_blocks,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for, synthetic_mcnr, synthetic_mcvt


def test_chunk_pattern_key_is_stable_and_shape_sensitive() -> None:
    base = synthetic_mcvt(0, 3, 5, 0.0)
    assert chunk_pattern_key(base, None, None) == chunk_pattern_key(base.copy(), None, None)
    different = base + np.float32(0.5)
    assert chunk_pattern_key(base, None, None) != chunk_pattern_key(different, None, None)


def test_grow_blocks_groups_rectangle() -> None:
    keys = ["B"] * 256
    for row in (2, 3):
        for col in (4, 5, 6):
            keys[row * 16 + col] = "A"
    blocks = grow_blocks(keys, min_block_chunks=2)
    a_blocks = [block for block in blocks if block["pattern_id"] == "A"]
    assert len(a_blocks) == 1
    block = a_blocks[0]
    assert block["width"] == 3
    assert block["height"] == 2
    assert len(block["chunks"]) == 6


def _write_tile(store, rev, map_name: str, seed: int) -> None:
    for chunk in range(256):
        row, col = divmod(chunk, 16)
        # A 2x2 block of identical chunks gives the atlas a real paste to grow.
        source_row, source_col = (0, 0) if (row < 2 and col < 2) else (row, col)
        payload = synthetic_mcvt(seed, source_row, source_col, 0.0).tobytes()
        header, payload = frame_for(
            "mcvt", payload, map_name=map_name, chunk_row=row, chunk_col=col
        )
        store.write_frame(rev, Frame(header, payload))
    normals = synthetic_mcnr()
    for chunk in range(256):
        row, col = divmod(chunk, 16)
        header, payload = frame_for(
            "mcnr",
            normals,
            map_name=map_name,
            chunk_row=row,
            chunk_col=col,
            dtype="uint8",
            shape=(448,),
        )
        store.write_frame(rev, Frame(header, payload))
    mcly = np.zeros((16, 16, 4), dtype=np.int32)
    mcly[:, :, 0] = 100
    header, payload = frame_for(
        "mcly_texture_ids",
        mcly.tobytes(),
        map_name=map_name,
        dtype="int32",
        shape=(16, 16, 4),
    )
    store.write_frame(rev, Frame(header, payload))


def test_build_paste_atlas_groups_repeated_tiles(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    _write_tile(store, rev, "MapA", seed=0)
    _write_tile(store, rev, "MapB", seed=0)
    _write_tile(store, rev, "MapC", seed=9)
    store.finalize(rev)

    summary = build_paste_atlas(archive_root, rev.rev_id, maps={"MapA", "MapB", "MapC"})
    assert summary["tiles"] == 3
    assert summary["patterns"] > 0
    assert summary["instances"] > 0
    assert summary["blocks"] > 0
    assert (archive_root / "pastes" / "patterns.parquet").exists()
    assert (archive_root / "pastes" / "instances.parquet").exists()
    assert (archive_root / "pastes" / "summary.json").exists()


def test_chunk_key_grid_uses_mcly() -> None:
    mcvt = np.stack([synthetic_mcvt(0, row, col, 0.0) for row in range(16) for col in range(16)])
    mcly = np.zeros((16, 16, 4), dtype=np.int32)
    mcly[:, :, 0] = 100
    keys_a = chunk_key_grid(mcvt, None, mcly)
    mcly[:, :, 0] = 200
    keys_b = chunk_key_grid(mcvt, None, mcly)
    assert keys_a != keys_b
