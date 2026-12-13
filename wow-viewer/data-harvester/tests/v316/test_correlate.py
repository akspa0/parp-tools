"""Correlation tests (T018–T021) and request-object tests (T017)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from harvester.v316.addressing import query
from harvester.v316.correlate import (
    D4_TRANSFORMS,
    TileSignals,
    aggregate_paste_blocks,
    apply_transform,
    fit_z_scale,
    generate_candidates,
    mcvt_to_grid,
    minimap_descriptor,
    minimap_similarity,
    query_blocks,
    run_correlation,
    signature_distance,
    verify_chunk_pair,
    verify_pair,
    wdl_signature,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import (
    frame_for,
    synthetic_mcvt,
    synthetic_wdl_outer,
)


def _tile(build: str, map_name: str, seed: int = 0) -> TileSignals:
    mcvt = np.stack(
        [synthetic_mcvt(seed, row, col, 0.0) for row in range(16) for col in range(16)]
    )
    outer = synthetic_wdl_outer(seed)
    inner = np.zeros((16, 16), dtype=np.float32)
    flags = np.zeros((16, 16), dtype=np.int32)
    return TileSignals(
        build_id=build,
        map=map_name,
        tile_x=12,
        tile_y=28,
        mcvt=mcvt,
        wdl_outer=outer,
        wdl_inner=inner,
        mcnk_flags=flags,
        area_ids=np.full(256, 394, dtype=np.int32),
    )


def test_mcvt_to_grid_corners_match_wdl() -> None:
    mcvt = synthetic_mcvt(0, 3, 5, 0.0)
    grid = mcvt_to_grid(mcvt)
    wdl = synthetic_wdl_outer(0)
    assert grid.shape == (17, 17)
    assert grid[0, 0] == pytest.approx(wdl[3, 5], abs=1e-4)
    assert grid[16, 16] == pytest.approx(wdl[4, 6], abs=1e-4)


def test_apply_transform_identity_and_rot90() -> None:
    grid = np.arange(17 * 17, dtype=np.float64).reshape(17, 17)
    assert np.array_equal(apply_transform(grid, 0), grid)
    rotated = apply_transform(grid, 1)
    assert rotated[0, 16] == grid[0, 0]
    assert rotated[16, 16] == grid[0, 16]


def test_fit_z_scale() -> None:
    src = np.linspace(0, 10, 100)
    z, rmse, anchors = fit_z_scale(src, src * 2.0)
    assert z == pytest.approx(2.0)
    assert rmse == pytest.approx(0.0, abs=1e-9)
    assert anchors == 100


def test_verify_chunk_pair_identity_and_rotation() -> None:
    grid = mcvt_to_grid(synthetic_mcvt(0, 3, 5, 0.0))
    transform, z, rmse, anchors, status = verify_chunk_pair(grid, grid)
    assert transform == 0
    assert z == pytest.approx(1.0)
    assert rmse == pytest.approx(0.0, abs=1e-6)
    assert status in ("unique", "ambiguous")

    rotated = apply_transform(grid, 1)
    transform, z, rmse, _, status = verify_chunk_pair(grid, rotated)
    assert transform == 1
    assert rmse == pytest.approx(0.0, abs=1e-6)
    assert status in ("unique", "ambiguous")


def test_wdl_signature_is_d4_canonical() -> None:
    outer = synthetic_wdl_outer(0)
    inner = np.zeros((16, 16), dtype=np.float32)
    base = wdl_signature(outer, inner)
    for transform_id in range(len(D4_TRANSFORMS)):
        transformed = wdl_signature(
            apply_transform(outer, transform_id), apply_transform(inner, transform_id)
        )
        assert transformed == base
    assert signature_distance(base, base) == 0.0


def test_minimap_descriptor_similarity() -> None:
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[..., 0] = 128
    descriptor = minimap_descriptor(rgb)
    assert len(descriptor) == 32 * 32
    assert minimap_similarity(descriptor, descriptor) == pytest.approx(1.0)


def test_generate_candidates_uses_wdl() -> None:
    a = _tile("3_0_1_8303", "MapA")
    b = _tile("3_0_1_8303", "MapB")
    c = _tile("3_0_1_8303", "MapC", seed=9)
    candidates = generate_candidates([a, b, c])
    pairs = {(c.src.map, c.dst.map) for c in candidates}
    assert ("MapA", "MapB") in pairs
    assert ("MapA", "MapC") not in pairs


def test_verify_pair_and_blocks() -> None:
    a = _tile("3_0_1_8303", "MapA")
    b = _tile("3_0_1_8303", "MapB")
    candidate = generate_candidates([a, b])[0]
    pair_row, matches = verify_pair(candidate, "run")
    assert pair_row["status"] == "matched"
    assert len(matches) == 256
    blocks = aggregate_paste_blocks(matches)
    assert len(blocks) == 1
    assert blocks[0].member_chunks == 256
    assert blocks[0].transform_id == 0
    assert blocks[0].provenance_level == "exact"


def test_aggregate_splits_on_transform() -> None:
    a = _tile("3_0_1_8303", "MapA")
    b = _tile("3_0_1_8303", "MapB")
    candidate = generate_candidates([a, b])[0]
    _, matches = verify_pair(candidate, "run")
    # Force half the matches onto a different transform; they must not merge.
    for match in matches[:128]:
        match.transform_id = 1
    blocks = aggregate_paste_blocks(matches)
    assert len(blocks) == 2
    assert {b.transform_id for b in blocks} == {0, 1}


def _write_tile(store, rev, map_name: str, seed: int = 0) -> None:
    for chunk in range(256):
        row, col = divmod(chunk, 16)
        payload = synthetic_mcvt(seed, row, col, 0.0).tobytes()
        header, payload = frame_for(
            "mcvt", payload, map_name=map_name, chunk_row=row, chunk_col=col
        )
        store.write_frame(rev, Frame(header, payload))
    outer = synthetic_wdl_outer(seed).tobytes()
    header, outer = frame_for("wdl_outer_17", outer, map_name=map_name, shape=(17, 17))
    store.write_frame(rev, Frame(header, outer))
    inner = np.zeros((16, 16), dtype=np.float32).tobytes()
    header, inner = frame_for("wdl_inner_16", inner, map_name=map_name, shape=(16, 16))
    store.write_frame(rev, Frame(header, inner))


def test_run_correlation_and_query(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    _write_tile(store, rev, "MapA")
    _write_tile(store, rev, "MapB")
    store.finalize(rev)

    out_dir = archive_root / "correlations" / "test-run"
    summary = run_correlation(
        archive_root, [rev.rev_id], maps={"MapA", "MapB"}, out_dir=out_dir
    )
    assert summary["tiles"] == 2
    assert summary["candidates"] == 1
    assert summary["chunk_matches"] == 256
    assert summary["blocks"] == 1
    assert (out_dir / "pairs.parquet").exists()
    assert (out_dir / "chunk-matches.parquet").exists()
    assert (out_dir / "blocks.parquet").exists()
    assert (out_dir / "run.json").exists()

    blocks = query_blocks(archive_root, "test-run", dst_map="MapB")
    assert len(blocks) == 1
    assert blocks[0]["transform_id"] == 0
    assert blocks[0]["member_chunks"] == 256


def test_query_request_object(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    store.write_frame(rev, Frame(header, payload))
    store.finalize(rev)

    request = {
        "build_id": "3_0_1_8303",
        "map": "Northrend",
        "tile": "12_28",
        "chunk": [3, 5],
        "kinds": ["mcvt"],
        "object": {"kind": "mddf", "unique_id": 4021},
        "units": ["cell-shape"],
        "top_k": 20,
        "include_raw": False,
    }
    result = query(archive_root, request)
    assert result["query_meta"]["rev_id"] == rev.rev_id
    assert result["query_meta"]["stages_used"] == [
        "exact-address",
        "object-resolution",
        "embedding",
    ]
    assert result["addresses"][0]["address"] == "3_0_1_8303/Northrend/12_28/53/mcvt"
    assert result["objects"][0]["resolved"] is False
    assert result["similar"] == []
    assert result["query_meta"]["embedding_note"] is not None
