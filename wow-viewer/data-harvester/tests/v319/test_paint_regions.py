"""Tests for the Spec 319 A6 paint-region matcher."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from harvester.v319.native_swaths import (
    ALPHA_BYTES,
    ALPHA_SIZE,
    CHUNK_COUNT,
    CHUNKS_PER_TILE,
    NativeLayer,
    NativePaint,
)
from harvester.v319.paint_regions import (
    DonorCoarseIndex,
    build_donor_coarse_index,
    chunk_descriptor_from_alpha256,
    chunk_descriptor_from_paint,
    chunk_is_painted,
    chunk_paint_field,
    discover_paint_regions,
    donor_region_field,
    masked_similarity,
    match_region,
    normalize_descriptor,
    query_coarse_index,
)


def _layer(fill: int = 0) -> NativeLayer:
    return NativeLayer(1, 0, 0, 0, bytes([fill]) * ALPHA_BYTES)


def _graded_stack(seed: int) -> tuple[NativeLayer, ...]:
    """Layer 0 base (all zero) + layer 1 graded band -- a real brush fragment."""
    alpha = bytearray(ALPHA_BYTES)
    start = 8 + (seed % 5) * 8
    for row in range(start, min(start + 24, ALPHA_SIZE)):
        for col in range(ALPHA_SIZE):
            alpha[row * ALPHA_SIZE + col] = 96 + ((row + col + seed) % 64)
    return (NativeLayer(0, 0, 0, 0, bytes(ALPHA_BYTES)), NativeLayer(seed, 0, 0, 0, bytes(alpha)))


def _blanket_stack() -> tuple[NativeLayer, ...]:
    """The generic all-0/all-255 blanket: no graded bytes."""
    return (NativeLayer(0, 0, 0, 0, bytes(ALPHA_BYTES)), _layer(255))


def _empty_chunks() -> list[tuple[NativeLayer, ...]]:
    return [() for _ in range(CHUNK_COUNT)]


def _paint(chunks: list[tuple[NativeLayer, ...]], tile_x: int = 0, tile_y: int = 0) -> NativePaint:
    return NativePaint(tile_x=tile_x, tile_y=tile_y, chunks=tuple(chunks), source="test")


def _sharp_stack(seed: int) -> tuple[NativeLayer, ...]:
    """Layer 0 base + layer 1 pixel-level graded pattern (not block-constant)."""
    alpha = bytearray(ALPHA_BYTES)
    for row in range(ALPHA_SIZE):
        for col in range(ALPHA_SIZE):
            alpha[row * ALPHA_SIZE + col] = 64 + ((row * 7 + col * 13 + seed) % 128)
    return (NativeLayer(0, 0, 0, 0, bytes(ALPHA_BYTES)), NativeLayer(seed, 0, 0, 0, bytes(alpha)))


def _write_paint(path: Path, paint: NativePaint) -> None:
    """Write a PAINT1 dump matching ``load_native_paint``'s layout."""
    data = bytearray(b"PAINT1")
    data += struct.pack("<iii", paint.tile_x, paint.tile_y, CHUNK_COUNT)
    for stack in paint.chunks:
        data += struct.pack("<i", len(stack))
        for layer in stack:
            data += struct.pack(
                "<iiii",
                layer.texture_id,
                layer.flags,
                layer.alpha_map_offset,
                layer.effect_id,
            )
            data += layer.alpha
    path.write_bytes(bytes(data))


def _graded_field() -> np.ndarray:
    """A non-uniform graded field (a ramp) so the descriptor has shape."""
    field = np.zeros((ALPHA_SIZE, ALPHA_SIZE), dtype=np.float32)
    ramp = np.linspace(0.1, 0.9, ALPHA_SIZE, dtype=np.float32)
    field[8:32, :] = ramp[None, :]
    return field


def _write_zarr_alpha(path: Path, tiles: dict[tuple[int, int], np.ndarray]) -> None:
    """Write a minimal zarr v3 ``alpha_256`` array (shape 64,64,256,256,4)."""
    path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [64, 64, 256, 256, 4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 256, 256, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "data_type": "float32",
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
        ],
        "fill_value": 0.0,
        "attributes": {"kind": "alpha_256"},
    }
    (path / "zarr.json").write_text(json.dumps(metadata), encoding="utf-8")
    for (tile_x, tile_y), array in tiles.items():
        chunk_path = path / "c" / str(tile_y) / str(tile_x) / "0" / "0" / "0"
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(np.asarray(array, dtype="<f4").tobytes())


def _write_catalog(archive: Path, rows: list[dict]) -> None:
    schema = pa.schema(
        [
            ("build_id", pa.string()),
            ("map", pa.string()),
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("kind", pa.string()),
            ("present", pa.bool_()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), archive / "catalog.parquet")


def _alpha256_from_paint(paint: NativePaint) -> np.ndarray:
    """Downsample a native paint to the (256, 256, 4) alpha_256 layout."""
    field = np.zeros((256, 256, 4), dtype=np.float32)
    for chunk in range(CHUNK_COUNT):
        row, col = divmod(chunk, CHUNKS_PER_TILE)
        stack = paint.chunk_at(row, col)
        for layer_index, layer in enumerate(stack[:4]):
            native = np.frombuffer(layer.alpha, dtype=np.uint8).reshape(ALPHA_SIZE, ALPHA_SIZE)
            down = native.reshape(16, 4, 16, 4).mean(axis=(1, 3)) / 255.0
            field[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, layer_index] = down
    return field


def _synthetic_archive(tmp_path: Path, donor_paint: NativePaint) -> Path:
    archive = tmp_path / "archive"
    rev_dir = archive / "revisions" / "rev1"
    rev_dir.mkdir(parents=True)
    (rev_dir / "zarr.json").write_text(
        json.dumps({"attributes": {"build_id": "3_0_1_8303"}}), encoding="utf-8"
    )
    _write_zarr_alpha(
        rev_dir / "signals" / "Northrend" / "alpha_256",
        {(donor_paint.tile_x, donor_paint.tile_y): _alpha256_from_paint(donor_paint)},
    )
    _write_catalog(
        archive,
        [
            {
                "build_id": "3_0_1_8303",
                "map": "Northrend",
                "tile_x": donor_paint.tile_x,
                "tile_y": donor_paint.tile_y,
                "kind": "alpha_256",
                "present": True,
            }
        ],
    )
    return archive


def test_chunk_paint_field_excludes_layer0() -> None:
    stack = (
        NativeLayer(0, 0, 0, 0, bytes([255]) * ALPHA_BYTES),
        NativeLayer(1, 0, 0, 0, bytes([128]) * ALPHA_BYTES),
    )
    field = chunk_paint_field(stack)
    assert field.shape == (ALPHA_SIZE, ALPHA_SIZE)
    assert abs(float(field.max()) - 128 / 255) < 1e-6
    assert abs(float(field.min()) - 128 / 255) < 1e-6


def test_chunk_is_painted_rejects_blanket_accepts_graded() -> None:
    assert not chunk_is_painted(_blanket_stack())
    assert not chunk_is_painted(())
    assert chunk_is_painted(_graded_stack(0))


def test_discover_paint_regions_components() -> None:
    chunks = _empty_chunks()
    # Two separate 2x2 painted clusters.
    for row in range(2):
        for col in range(2):
            chunks[row * CHUNKS_PER_TILE + col] = _graded_stack(row * 2 + col)
    for row in range(10, 12):
        for col in range(10, 12):
            chunks[row * CHUNKS_PER_TILE + col] = _graded_stack(row + col)
    # A blanket chunk is not painted.
    chunks[5 * CHUNKS_PER_TILE + 5] = _blanket_stack()
    paint = _paint(chunks)

    regions = discover_paint_regions(paint)
    assert len(regions) == 2
    assert regions[0].chunk_count == 4
    assert regions[0].bbox == (0, 0, 2, 2)
    assert regions[0].field.shape == (2 * ALPHA_SIZE, 2 * ALPHA_SIZE)
    assert regions[0].mask.any()
    assert 0.0 < regions[0].density <= 1.0
    assert regions[1].bbox == (10, 10, 2, 2)


def test_normalize_descriptor_masked_and_normalized() -> None:
    field = _graded_field()
    mask = field > 0.02
    descriptor = normalize_descriptor(field, mask, grid=8)
    assert descriptor.shape == (64,)
    assert abs(float(np.linalg.norm(descriptor)) - 1.0) < 1e-5

    # Uniform field -> zero descriptor (no shape).
    uniform = np.full((ALPHA_SIZE, ALPHA_SIZE), 0.5, dtype=np.float32)
    assert not normalize_descriptor(uniform, uniform > 0.02, grid=8).any()

    # Unpainted blocks are zero.
    sparse = np.zeros((ALPHA_SIZE, ALPHA_SIZE), dtype=np.float32)
    sparse[:8, :8] = np.linspace(0.1, 0.9, 64, dtype=np.float32).reshape(8, 8)
    sparse_desc = normalize_descriptor(sparse, sparse > 0.02, grid=8).reshape(8, 8)
    assert not sparse_desc[4:, :].any()
    assert not sparse_desc[:, 4:].any()


def test_masked_similarity_identical() -> None:
    field = _graded_field()
    mask = field > 0.02
    metrics = masked_similarity(field, mask, field, mask)
    assert metrics["masked_mae"] == 0.0
    assert abs(metrics["masked_corr"] - 1.0) < 1e-6
    assert metrics["mask_iou"] == 1.0
    assert abs(metrics["density_ratio"] - 1.0) < 1e-6


def test_masked_similarity_shared_zeros_do_not_dominate() -> None:
    """The A5 failure mode: a faint blob and an opaque speck must not score as similar."""
    faint = np.zeros((ALPHA_SIZE, ALPHA_SIZE), dtype=np.float32)
    faint[8:40, 8:40] = 0.05
    speck = np.zeros((ALPHA_SIZE, ALPHA_SIZE), dtype=np.float32)
    speck[50:54, 50:54] = 1.0
    metrics = masked_similarity(faint, faint > 0.02, speck, speck > 0.02)
    assert metrics["mask_iou"] == 0.0
    assert metrics["masked_corr"] <= 0.0
    assert metrics["masked_mae"] > 0.05


def test_masked_similarity_ignores_unpainted_zeros() -> None:
    left = _graded_field()
    right = _graded_field()
    # Different zeros outside the paint do not change the masked score.
    right[40:, :] = 0.0
    metrics = masked_similarity(left, left > 0.02, right, right > 0.02)
    assert metrics["masked_mae"] == 0.0
    assert abs(metrics["masked_corr"] - 1.0) < 1e-6
    assert metrics["mask_iou"] == 1.0


def test_query_coarse_index_returns_best() -> None:
    descriptors = np.zeros((3, 64), dtype=np.float32)
    descriptors[0, 0] = 1.0
    descriptors[1, 1] = 1.0
    descriptors[2, 0] = 1.0
    index = DonorCoarseIndex(
        descriptors=descriptors,
        build_ids=("3_0_1_8303",),
        map_names=("Northrend",),
        build_index=np.zeros(3, dtype=np.int16),
        map_index=np.zeros(3, dtype=np.int16),
        tile_x=np.array([1, 2, 3], dtype=np.int16),
        tile_y=np.array([4, 5, 6], dtype=np.int16),
        chunk=np.array([0, 1, 2], dtype=np.int16),
        densities=np.ones(3, dtype=np.float32),
        grid=8,
    )
    query = np.zeros(64, dtype=np.float32)
    query[0] = 1.0
    results = query_coarse_index(query, index, top_k=2)
    assert results[0][0] in (0, 2)
    assert abs(results[0][1] - 1.0) < 1e-6
    assert index.address(0) == ("3_0_1_8303", "Northrend", 1, 4, 0)


def test_match_region_finds_constant_offset(tmp_path: Path) -> None:
    # Dev tile: a 2x2 painted cluster at (2, 3).
    dev_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            dev_chunks[(2 + row) * CHUNKS_PER_TILE + (3 + col)] = _graded_stack(row * 2 + col)
    dev_paint = _paint(dev_chunks, tile_x=10, tile_y=20)
    region = discover_paint_regions(dev_paint)[0]

    # Donor tile: the same paint at (5, 6) -> offset (2-5, 3-6) = (-3, -3).
    donor_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            donor_chunks[(5 + row) * CHUNKS_PER_TILE + (6 + col)] = _graded_stack(row * 2 + col)
    donor_paint = _paint(donor_chunks, tile_x=1, tile_y=2)
    archive = _synthetic_archive(tmp_path, donor_paint)

    index = build_donor_coarse_index(archive, ["3_0_1_8303"], ["Northrend"])
    assert len(index) > 0

    candidates = match_region(
        region,
        dev_paint,
        index,
        archive,
        min_consensus=1,
        min_mask_iou=0.3,
        min_masked_corr=0.5,
        max_masked_mae=0.5,
    )
    assert candidates
    best = candidates[0]
    assert best.donor_build == "3_0_1_8303"
    assert best.donor_map == "Northrend"
    assert (best.donor_tile_x, best.donor_tile_y) == (1, 2)
    assert (best.offset_row, best.offset_col) == (-3, -3)
    assert best.mask_iou > 0.5
    assert best.masked_corr > 0.5


def test_match_region_prefers_same_coordinate_donor(tmp_path: Path) -> None:
    """A same-coordinate donor outranks a lookalike at a different tile coordinate.

    Operator ground truth: dev 2_0 comes from Azeroth 2_0, not Azeroth 31_49,
    even when both carry the same paint pattern at offset (0,0).
    """
    dev_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            dev_chunks[row * CHUNKS_PER_TILE + col] = _graded_stack(row * 2 + col)
    dev_paint = _paint(dev_chunks, tile_x=2, tile_y=0)
    region = discover_paint_regions(dev_paint)[0]

    # Two donors with identical paint at offset (0,0): one same-coordinate, one not.
    donor_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            donor_chunks[row * CHUNKS_PER_TILE + col] = _graded_stack(row * 2 + col)
    same = _paint(donor_chunks, tile_x=2, tile_y=0)
    lookalike = _paint(donor_chunks, tile_x=31, tile_y=49)

    archive = tmp_path / "archive"
    rev_dir = archive / "revisions" / "rev1"
    rev_dir.mkdir(parents=True)
    (rev_dir / "zarr.json").write_text(
        json.dumps({"attributes": {"build_id": "0_5_3_3368"}}), encoding="utf-8"
    )
    _write_zarr_alpha(
        rev_dir / "signals" / "Azeroth" / "alpha_256",
        {
            (2, 0): _alpha256_from_paint(same),
            (31, 49): _alpha256_from_paint(lookalike),
        },
    )
    _write_catalog(
        archive,
        [
            {"build_id": "0_5_3_3368", "map": "Azeroth", "tile_x": 2, "tile_y": 0,
             "kind": "alpha_256", "present": True},
            {"build_id": "0_5_3_3368", "map": "Azeroth", "tile_x": 31, "tile_y": 49,
             "kind": "alpha_256", "present": True},
        ],
    )

    index = build_donor_coarse_index(archive, ["0_5_3_3368"], ["Azeroth"])
    candidates = match_region(
        region,
        dev_paint,
        index,
        archive,
        min_consensus=1,
        min_mask_iou=0.3,
        min_masked_corr=0.5,
        max_masked_mae=0.5,
    )
    assert candidates
    best = candidates[0]
    assert (best.donor_tile_x, best.donor_tile_y) == (2, 0)
    assert best.is_same_coordinate
    assert best.same_coordinate


def test_match_region_rejects_blanket(tmp_path: Path) -> None:
    # Dev tile: a 2x2 painted cluster.
    dev_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            dev_chunks[row * CHUNKS_PER_TILE + col] = _graded_stack(row * 2 + col)
    dev_paint = _paint(dev_chunks)
    region = discover_paint_regions(dev_paint)[0]

    # Donor tile: only the generic blanket (no graded paint).
    donor_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            donor_chunks[row * CHUNKS_PER_TILE + col] = _blanket_stack()
    donor_paint = _paint(donor_chunks, tile_x=1, tile_y=2)
    archive = _synthetic_archive(tmp_path, donor_paint)

    index = build_donor_coarse_index(archive, ["3_0_1_8303"], ["Northrend"])
    assert len(index) == 0
    assert match_region(region, dev_paint, index, archive) == []


def test_chunk_descriptor_from_alpha256_matches_paint_descriptor() -> None:
    stack = _graded_stack(3)
    paint_desc = chunk_descriptor_from_paint(stack)
    block = np.zeros((16, 16, 4), dtype=np.float32)
    native = np.frombuffer(stack[1].alpha, dtype=np.uint8).reshape(ALPHA_SIZE, ALPHA_SIZE)
    block[:, :, 1] = native.reshape(16, 4, 16, 4).mean(axis=(1, 3)) / 255.0
    alpha_desc = chunk_descriptor_from_alpha256(block)
    assert paint_desc.shape == alpha_desc.shape == (64,)
    assert float(np.dot(paint_desc, alpha_desc)) > 0.9


def test_donor_region_field_native_vs_native(tmp_path: Path) -> None:
    # Dev tile: a 2x2 painted cluster at (2, 3).
    dev_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            dev_chunks[(2 + row) * CHUNKS_PER_TILE + (3 + col)] = _graded_stack(row * 2 + col)
    dev_paint = _paint(dev_chunks, tile_x=10, tile_y=20)
    region = discover_paint_regions(dev_paint)[0]

    # Donor tile: a sharp pixel-level 2x2 cluster at (5, 6) -> offset (-3, -3).
    donor_chunks = _empty_chunks()
    for row in range(2):
        for col in range(2):
            donor_chunks[(5 + row) * CHUNKS_PER_TILE + (6 + col)] = _sharp_stack(row * 2 + col)
    donor_paint = _paint(donor_chunks, tile_x=1, tile_y=2)
    _write_paint(tmp_path / "Northrend_1_2_paint.bin", donor_paint)

    archive = _synthetic_archive(tmp_path, donor_paint)
    rev_by_build = {"3_0_1_8303": "rev1"}

    field, mask, donor_source = donor_region_field(
        archive,
        rev_by_build,
        "3_0_1_8303",
        "Northrend",
        1,
        2,
        region,
        -3,
        -3,
        0.02,
        donor_paint_dir=tmp_path,
    )
    assert donor_source == "native"
    assert field.shape == (2 * ALPHA_SIZE, 2 * ALPHA_SIZE)
    assert mask.shape == field.shape

    # The field is the native 64x64 paint, not a 4x upsampled 16x16 block mean.
    expected = np.zeros_like(field)
    for chunk in region.members:
        row, col = divmod(chunk, CHUNKS_PER_TILE)
        donor_row, donor_col = row + 3, col + 3
        chunk_field = chunk_paint_field(donor_paint.chunk_at(donor_row, donor_col))
        row0 = (row - region.row_min) * ALPHA_SIZE
        col0 = (col - region.col_min) * ALPHA_SIZE
        expected[row0 : row0 + ALPHA_SIZE, col0 : col0 + ALPHA_SIZE] = chunk_field
    assert np.allclose(field, expected)
    # Pixel-level variation survives inside a 4x4 block (upsampling would be flat).
    assert float(field[0:4, 0:4].std()) > 0.0

    # Fallback: no PAINT1 file for the donor tile -> zarr alpha_256.
    fallback_field, _fallback_mask, fallback_source = donor_region_field(
        archive,
        rev_by_build,
        "3_0_1_8303",
        "Northrend",
        1,
        2,
        region,
        -3,
        -3,
        0.02,
        donor_paint_dir=tmp_path / "absent",
    )
    assert fallback_source == "alpha_256"
    assert fallback_field.shape == (2 * ALPHA_SIZE, 2 * ALPHA_SIZE)
