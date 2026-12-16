"""Tests for the Spec 319 A5 canvas-based alpha brush pattern matcher."""

from __future__ import annotations

import struct
from pathlib import Path

from harvester.v319.canvas_swaths import (
    CanvasWindow,
    assemble_layer_canvas,
    build_donor_canvas_index,
    canvas_informative_fraction,
    canvas_is_informative,
    canvas_mae,
    canvas_mask_iou,
    canvas_phash,
    canvas_signature,
    discover_canvas_windows,
    query_canvas_window,
)
from harvester.v319.native_swaths import (
    ALPHA_BYTES,
    ALPHA_SIZE,
    CHUNK_COUNT,
    CHUNKS_PER_TILE,
    MAGIC,
    NativeLayer,
    NativePaint,
    load_native_paint,
)


def _layer(fill: int = 0) -> NativeLayer:
    return NativeLayer(1, 0, 0, 0, bytes([fill]) * ALPHA_BYTES)


def _brush_stack(seed: int) -> tuple[NativeLayer, ...]:
    """One graded band spanning a chunk -- a fragment of a larger brush shape."""
    alpha = bytearray(ALPHA_BYTES)
    start = 8 + (seed % 5) * 8
    for row in range(start, min(start + 24, ALPHA_SIZE)):
        for col in range(ALPHA_SIZE):
            alpha[row * ALPHA_SIZE + col] = 96 + ((row + col + seed) % 64)
    return (NativeLayer(seed, 0, 0, 0, bytes(alpha)),)


def _empty_chunks() -> list[tuple[NativeLayer, ...]]:
    return [() for _ in range(CHUNK_COUNT)]


def _paint(chunks: list[tuple[NativeLayer, ...]], source: str = "test") -> NativePaint:
    return NativePaint(tile_x=0, tile_y=0, chunks=tuple(chunks), source=source)


def _write_paint(
    path: Path, chunks: list[tuple[NativeLayer, ...]], tile_x: int = 0, tile_y: int = 0
) -> None:
    buffer = bytearray(MAGIC)
    buffer += struct.pack("<iii", tile_x, tile_y, CHUNK_COUNT)
    for stack in chunks:
        buffer += struct.pack("<i", len(stack))
        for layer in stack:
            buffer += struct.pack(
                "<iiii", layer.texture_id, layer.flags, layer.alpha_map_offset, layer.effect_id
            )
            buffer += layer.alpha
    path.write_bytes(buffer)


def _fill_window(
    chunks: list[tuple[NativeLayer, ...]], row0: int, col0: int, size: int, seed_base: int
) -> None:
    for row in range(row0, row0 + size):
        for col in range(col0, col0 + size):
            chunks[row * CHUNKS_PER_TILE + col] = _brush_stack(seed_base + (row - row0) * size + (col - col0))


def test_assemble_layer_canvas_4x4_no_resize() -> None:
    chunks = _empty_chunks()
    for row in range(4):
        for col in range(4):
            chunks[row * CHUNKS_PER_TILE + col] = (_layer(10 + row * 4 + col),)
    paint = _paint(chunks)

    canvas = assemble_layer_canvas(paint, 0, 0, 4, 4, 0)
    assert len(canvas) == 256 * 256 == 65536
    stride = 4 * ALPHA_SIZE
    for row in range(4):
        for col in range(4):
            expected = 10 + row * 4 + col
            top = row * ALPHA_SIZE * stride + col * ALPHA_SIZE
            assert canvas[top] == expected
            assert canvas[top + ALPHA_SIZE - 1] == expected
            assert canvas[top + (ALPHA_SIZE - 1) * stride] == expected
            assert canvas[top + (ALPHA_SIZE - 1) * stride + ALPHA_SIZE - 1] == expected

    # A chunk with no such layer contributes a 64x64 zero hole, not a shifted block.
    chunks[0] = ()
    canvas = assemble_layer_canvas(_paint(chunks), 0, 0, 4, 4, 0)
    for row in range(ALPHA_SIZE):
        assert canvas[row * stride : row * stride + ALPHA_SIZE] == bytes(ALPHA_SIZE)
    assert canvas[ALPHA_SIZE] == 11


def test_canvas_is_informative_rejects_uniform_accepts_graded() -> None:
    assert not canvas_is_informative(bytes(ALPHA_BYTES))
    assert not canvas_is_informative(bytes([255]) * ALPHA_BYTES)
    assert not canvas_is_informative(bytes([128]) * ALPHA_BYTES)
    assert not canvas_is_informative(b"")

    graded = bytearray(ALPHA_BYTES)
    for index in range(100):
        graded[index] = 128
    assert canvas_is_informative(bytes(graded), min_informative=0.01)
    assert not canvas_is_informative(bytes(graded), min_informative=0.5)
    assert abs(canvas_informative_fraction(bytes(graded)) - 100 / ALPHA_BYTES) < 1e-9

    # Binary-only 0/255 shapes are excluded by A5's graded-coverage rule.
    binary = bytearray(ALPHA_BYTES)
    binary[: ALPHA_BYTES // 2] = bytes([255]) * (ALPHA_BYTES // 2)
    assert not canvas_is_informative(bytes(binary))


def test_shape_gates_reject_sparse_mae_false_positives() -> None:
    """MAE alone rates a large faint blob and a small opaque speck as similar."""
    blob = bytearray(65536)
    for row in range(64):
        for col in range(64):
            blob[row * 256 + col] = 20
    speck = bytearray(65536)
    for row in range(8):
        for col in range(8):
            speck[(200 + row) * 256 + (200 + col)] = 200

    assert canvas_mae(bytes(blob), bytes(speck)) < 0.05
    assert canvas_mask_iou(bytes(blob), bytes(speck)) == 0.0
    assert canvas_mask_iou(bytes(blob), bytes(blob)) == 1.0


def test_canvas_signature_and_phash() -> None:
    chunks = _empty_chunks()
    _fill_window(chunks, 0, 0, 4, 100)
    canvas = assemble_layer_canvas(_paint(chunks), 0, 0, 4, 4, 0)
    assert canvas_signature(canvas) == canvas
    assert canvas_phash(canvas, 4, 4) == canvas_phash(canvas, 4, 4)
    assert len(canvas_phash(canvas, 4, 4)) == 64
    assert canvas_mae(canvas, canvas) == 0.0
    assert canvas_mae(canvas, bytes(len(canvas))) > 0.0


def test_discover_canvas_windows_synthetic_brush() -> None:
    chunks = _empty_chunks()
    _fill_window(chunks, 2, 3, 4, 200)
    paint = _paint(chunks)

    windows = discover_canvas_windows(paint, window=4)
    assert windows
    target = [item for item in windows if (item.row0, item.col0, item.layer_index) == (2, 3, 0)]
    assert len(target) == 1
    item = target[0]
    assert (item.h, item.w) == (4, 4)
    assert len(item.canvas) == 65536
    assert canvas_is_informative(item.canvas)
    assert item.signature == item.canvas
    assert windows == sorted(
        windows, key=lambda value: (value.row0, value.col0, value.layer_index)
    )

    uniform_chunks = [(_layer(255),) for _ in range(CHUNK_COUNT)]
    assert discover_canvas_windows(_paint(uniform_chunks), window=4) == []


def test_constant_offset_query(tmp_path: Path) -> None:
    dev_chunks = _empty_chunks()
    _fill_window(dev_chunks, 2, 3, 4, 300)
    dev_path = tmp_path / "development_2_2_paint.bin"
    _write_paint(dev_path, dev_chunks, 2, 2)

    donor_chunks = _empty_chunks()
    _fill_window(donor_chunks, 5, 8, 4, 300)
    donor_path = tmp_path / "northrend_3_3_paint.bin"
    _write_paint(donor_path, donor_chunks, 3, 3)

    dev_paint = load_native_paint(dev_path)
    donor_paint = load_native_paint(donor_path)
    windows = discover_canvas_windows(dev_paint, window=4)
    target = next(item for item in windows if (item.row0, item.col0) == (2, 3))
    index = build_donor_canvas_index([donor_paint], window=4)

    candidates = query_canvas_window(target, index, max_mae=0.05)
    assert candidates
    best = candidates[0]
    assert (best.offset_row, best.offset_col) == (-3, -5)
    assert (best.donor_row0, best.donor_col0) == (5, 8)
    assert best.canvas_mae == 0.0
    assert best.score == 1.0
    assert best.donor_tile == donor_path.name
    assert best.layer_index == 0
    assert best.informative_fraction > 0.0

    # A donor with a different brush pattern produces no candidate.
    other_chunks = _empty_chunks()
    _fill_window(other_chunks, 5, 8, 4, 900)
    other_path = tmp_path / "northrend_4_4_paint.bin"
    _write_paint(other_path, other_chunks, 4, 4)
    other_index = build_donor_canvas_index([load_native_paint(other_path)], window=4)
    assert query_canvas_window(target, other_index, max_mae=0.01) == []


def test_a4_uniform_blanket_not_returned(tmp_path: Path) -> None:
    uniform_chunks = [(_layer(255),) for _ in range(CHUNK_COUNT)]
    dev_path = tmp_path / "development_9_9_paint.bin"
    donor_path = tmp_path / "northrend_9_9_paint.bin"
    _write_paint(dev_path, uniform_chunks, 9, 9)
    _write_paint(donor_path, uniform_chunks, 9, 9)

    dev_paint = load_native_paint(dev_path)
    donor_paint = load_native_paint(donor_path)
    assert discover_canvas_windows(dev_paint, window=4) == []
    index = build_donor_canvas_index([donor_paint], window=4)
    assert index.by_signature == {}
    assert index.by_phash == {}

    # Even a hand-built uniform window cannot produce a candidate.
    uniform_canvas = bytes([255]) * 65536
    blanket = CanvasWindow(0, 0, 4, 4, 0, uniform_canvas, uniform_canvas)
    assert query_canvas_window(blanket, index, max_mae=0.05) == []
