"""Tests for the Spec 319 A3 native-resolution MCAL/MCLY swath matcher."""

from __future__ import annotations

import inspect
import struct
from pathlib import Path

from harvester.v319.native_swaths import (
    ALPHA_BYTES,
    ALPHA_SIZE,
    CHUNK_COUNT,
    CHUNKS_PER_TILE,
    HEADER_BYTES,
    MAGIC,
    NativeLayer,
    NativeSwath,
    alpha_mae,
    build_donor_paint_index,
    chunk_paint_signature,
    discover_native_swaths,
    layer_count_agreement,
    load_native_paint,
    paint_score,
    query_native_swath,
)


def _layer(
    texture_id: int,
    *,
    flags: int = 0,
    alpha_map_offset: int = 0,
    effect_id: int = 0,
    fill: int = 0,
    pixel: tuple[int, int, int] | None = None,
) -> NativeLayer:
    alpha = bytearray([fill]) * ALPHA_BYTES
    if pixel is not None:
        row, col, value = pixel
        alpha[row * ALPHA_SIZE + col] = value
    return NativeLayer(texture_id, flags, alpha_map_offset, effect_id, bytes(alpha))


def _empty_chunks() -> list[tuple[NativeLayer, ...]]:
    return [() for _ in range(CHUNK_COUNT)]


def _write_paint(
    path: Path,
    tile_x: int,
    tile_y: int,
    chunks: list[tuple[NativeLayer, ...]],
) -> None:
    buffer = bytearray(MAGIC)
    buffer += struct.pack("<iii", tile_x, tile_y, CHUNK_COUNT)
    for stack in chunks:
        buffer += struct.pack("<i", len(stack))
        for layer in stack:
            buffer += struct.pack(
                "<iiii",
                layer.texture_id,
                layer.flags,
                layer.alpha_map_offset,
                layer.effect_id,
            )
            buffer += layer.alpha
    path.write_bytes(buffer)


def test_binary_round_trip(tmp_path: Path) -> None:
    chunks = _empty_chunks()
    for chunk_index, layer_count in enumerate((1, 2, 3, 4)):
        chunks[chunk_index] = tuple(
            _layer(
                texture_id=100 * chunk_index + layer_index,
                flags=layer_index,
                alpha_map_offset=layer_index * 8,
                effect_id=layer_index + 1,
                fill=(chunk_index * 17 + layer_index) % 256,
            )
            for layer_index in range(layer_count)
        )
    path = tmp_path / "development_7_9_paint.bin"
    _write_paint(path, 7, 9, chunks)

    loaded = load_native_paint(path)
    assert loaded.tile_x == 7
    assert loaded.tile_y == 9
    assert loaded.source == str(path)
    assert len(loaded.chunks) == CHUNK_COUNT
    assert loaded.chunks == tuple(chunks)
    for chunk_index in range(4):
        for layer_index, layer in enumerate(loaded.chunks[chunk_index]):
            assert layer.alpha == chunks[chunk_index][layer_index].alpha
            assert len(layer.alpha) == ALPHA_BYTES

    signature = chunk_paint_signature(loaded.chunks[3])
    assert len(signature) == 4
    for layer_index, (flags, alpha) in enumerate(signature):
        assert flags == loaded.chunks[3][layer_index].flags
        assert alpha == loaded.chunks[3][layer_index].alpha
    # Amendment A4: texture IDs are provenance only, never in the signature.
    assert all(len(entry) == 2 for entry in signature)


def test_no_resizing_invariant(tmp_path: Path) -> None:
    chunks = _empty_chunks()
    chunks[0] = (
        _layer(1, pixel=(63, 63, 255)),
        _layer(2, pixel=(0, 0, 17), fill=3),
    )
    path = tmp_path / "development_0_0_paint.bin"
    _write_paint(path, 0, 0, chunks)

    loaded = load_native_paint(path)
    assert all(len(layer.alpha) == ALPHA_BYTES for stack in loaded.chunks for layer in stack)
    first = loaded.chunks[0][0].alpha
    assert first[63 * ALPHA_SIZE + 63] == 255
    assert sum(first) == 255
    second = loaded.chunks[0][1].alpha
    assert second[0] == 17
    assert second[1] == 3
    assert second[-1] == 3
    assert len(second) == ALPHA_BYTES


def test_layer_stack_equality_and_scoring() -> None:
    left = (_layer(10, fill=7), _layer(11, fill=9))
    same = (_layer(10, fill=7), _layer(11, fill=9))
    assert chunk_paint_signature(left) == chunk_paint_signature(same)
    assert alpha_mae(left, same) == 0.0
    assert layer_count_agreement(left, same) == 1.0
    assert paint_score(left, same) == (1.0, 1.0, 0.0)

    # Amendment A4: texture IDs are provenance only — changing them must NOT
    # change the signature, agreement or score.
    texture_changed = (_layer(99, fill=7), _layer(11, fill=9))
    assert chunk_paint_signature(left) == chunk_paint_signature(texture_changed)
    assert paint_score(left, texture_changed) == (1.0, 1.0, 0.0)

    alpha_changed = (_layer(10, fill=7, pixel=(0, 0, 255)), _layer(11, fill=9))
    assert chunk_paint_signature(left) != chunk_paint_signature(alpha_changed)
    assert alpha_mae(left, alpha_changed) > 0.0
    assert paint_score(left, alpha_changed)[0] < 1.0

    # Layer count is part of the paint pattern.
    fewer_layers = (_layer(10, fill=7),)
    assert layer_count_agreement(left, fewer_layers) == 0.0
    assert paint_score(left, fewer_layers)[0] == 0.0

    assert alpha_mae((), ()) == 0.0
    assert layer_count_agreement((), ()) == 1.0
    assert alpha_mae(left, ()) == 1.0


def test_discover_native_swaths(tmp_path: Path) -> None:
    chunks = _empty_chunks()
    block_stack = (_layer(42, fill=11),)
    for row in range(2, 5):
        for col in range(3, 5):
            chunks[row * CHUNKS_PER_TILE + col] = block_stack
    chunks[10 * CHUNKS_PER_TILE + 10] = (_layer(43, fill=13),)
    path = tmp_path / "development_1_1_paint.bin"
    _write_paint(path, 1, 1, chunks)

    paint = load_native_paint(path)
    swaths = discover_native_swaths(paint, min_chunks=4)
    assert len(swaths) == 1
    swath = swaths[0]
    assert swath.rect == (2, 3, 3, 2)
    assert swath.chunk_count == 6
    assert swath.members == tuple(sorted(swath.members))
    assert 10 * CHUNKS_PER_TILE + 10 not in swath.members

    unpainted_included = discover_native_swaths(paint, min_chunks=4, skip_unpainted=False)
    assert any(other.signature == () for other in unpainted_included)


def test_constant_offset_query(tmp_path: Path) -> None:
    block_stack = (_layer(77, fill=21), _layer(78, fill=22))
    dev_chunks = _empty_chunks()
    for row in range(2, 5):
        for col in range(3, 5):
            dev_chunks[row * CHUNKS_PER_TILE + col] = block_stack
    dev_path = tmp_path / "development_2_2_paint.bin"
    _write_paint(dev_path, 2, 2, dev_chunks)

    donor_chunks = _empty_chunks()
    for row in range(5, 8):
        for col in range(8, 10):
            donor_chunks[row * CHUNKS_PER_TILE + col] = block_stack
    donor_path = tmp_path / "development_3_3_paint.bin"
    _write_paint(donor_path, 3, 3, donor_chunks)

    swath = discover_native_swaths(load_native_paint(dev_path), min_chunks=4)[0]
    index = build_donor_paint_index([donor_path])
    candidates = query_native_swath(swath, index)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert (candidate.offset_row, candidate.offset_col) == (-3, -5)
    assert candidate.matched_chunks == 6
    assert candidate.score == 1.0
    assert candidate.alpha_mae == 0.0
    assert candidate.donor_tile == donor_path.name

    oversized = NativeSwath(
        signature=swath.signature,
        members=tuple(row * CHUNKS_PER_TILE + col for row in range(1, 4) for col in range(2, 5)),
        row_min=1,
        col_min=2,
        height=3,
        width=3,
    )
    assert query_native_swath(oversized, index) == []


def test_water_tile_no_minimap_needed(tmp_path: Path) -> None:
    water_stack = (_layer(555, fill=0, pixel=(63, 63, 200)),)
    dev_chunks = _empty_chunks()
    for row in range(6, 8):
        for col in range(6, 8):
            dev_chunks[row * CHUNKS_PER_TILE + col] = water_stack
    dev_path = tmp_path / "development_4_4_paint.bin"
    _write_paint(dev_path, 4, 4, dev_chunks)

    donor_chunks = _empty_chunks()
    for row in range(10, 12):
        for col in range(1, 3):
            donor_chunks[row * CHUNKS_PER_TILE + col] = water_stack
    donor_path = tmp_path / "development_5_5_paint.bin"
    _write_paint(donor_path, 5, 5, donor_chunks)

    swath = discover_native_swaths(load_native_paint(dev_path), min_chunks=4)[0]
    index = build_donor_paint_index([donor_path])
    candidates = query_native_swath(swath, index)
    assert candidates
    assert candidates[0].score == 1.0
    assert candidates[0].matched_chunks == 4

    params = inspect.signature(query_native_swath).parameters
    assert "minimap" not in params
    assert "corr" not in params


def test_malformed_binary_rejected(tmp_path: Path) -> None:
    good = bytearray(MAGIC)
    good += struct.pack("<iii", 0, 0, CHUNK_COUNT)
    good += struct.pack("<i", 0) * CHUNK_COUNT
    assert len(good) == HEADER_BYTES + 4 * CHUNK_COUNT

    truncated = tmp_path / "truncated_paint.bin"
    truncated.write_bytes(good[:-5])
    try:
        load_native_paint(truncated)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated PAINT1 file must raise ValueError")

    bad_magic = tmp_path / "bad_magic_paint.bin"
    bad_magic.write_bytes(b"NOPE!!" + bytes(good[len(MAGIC) :]))
    try:
        load_native_paint(bad_magic)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong PAINT1 magic must raise ValueError")

    trailing = tmp_path / "trailing_paint.bin"
    trailing.write_bytes(bytes(good) + b"\x00")
    try:
        load_native_paint(trailing)
    except ValueError:
        pass
    else:
        raise AssertionError("trailing bytes must raise ValueError")
