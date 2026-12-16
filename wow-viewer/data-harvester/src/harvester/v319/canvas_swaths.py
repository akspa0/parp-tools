"""Canvas-based alpha brush pattern matching (Spec 319 Amendment A5).

A2-A4 grouped chunks with *identical* alpha signatures, which can only find
repeated flat blankets (all-zero / all-255) -- the blank/black contact sheet the
operator rejected. A real brush is a **shape spanning chunks**: each chunk's
64x64 alpha differs, but assembled into a canvas the chunks form a road, river
or field. This module assembles a window of chunks into a native-resolution
alpha canvas per layer and matches that canvas shape against donor canvases.

The unit is the assembled pattern, not the identical chunk. There is no
resizing, no minimap gate and no texture-ID comparison. Uniform layers carry no
shape and are excluded by :func:`canvas_is_informative`. Texture IDs remain
provenance on :class:`~harvester.v319.native_swaths.NativeLayer` only.

Only PAINT1 dumps are read; ADT parsing stays in the C# tooling.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harvester.v319.native_swaths import (
    ALPHA_BYTES,
    ALPHA_SIZE,
    CHUNKS_PER_TILE,
    MAX_LAYERS,
    NativePaint,
)

DEFAULT_WINDOW = 4
DEFAULT_STRIDE = 1
DEFAULT_MAX_MAE = 0.05
DEFAULT_MIN_INFORMATIVE = 0.01
DEFAULT_MAX_MASS_DELTA = 0.25
DEFAULT_MIN_MASK_IOU = 0.3
CANVAS_SIGNAL_SOURCE = "native-paint1-assembled-alpha-canvas"

_ZERO_ALPHA = bytes(ALPHA_BYTES)


@dataclass(frozen=True)
class CanvasWindow:
    """One informative layer canvas assembled from a chunk window."""

    row0: int
    col0: int
    h: int
    w: int
    layer_index: int
    canvas: bytes
    signature: bytes

    @property
    def canvas_height(self) -> int:
        return self.h * ALPHA_SIZE

    @property
    def canvas_width(self) -> int:
        return self.w * ALPHA_SIZE


@dataclass(frozen=True)
class CanvasCandidate:
    """One donor canvas matching a dev canvas at a constant chunk offset."""

    donor_tile: str
    donor_row0: int
    donor_col0: int
    offset_row: int
    offset_col: int
    layer_index: int
    canvas_mae: float
    score: float
    informative_fraction: float


@dataclass(frozen=True)
class DonorCanvasIndex:
    """Donor paints plus exact-signature and coarse-perceptual canvas indexes."""

    paints: tuple[NativePaint, ...]
    by_signature: dict[bytes, tuple[tuple[int, CanvasWindow], ...]]
    by_phash: dict[bytes, tuple[tuple[int, CanvasWindow], ...]]


def assemble_layer_canvas(
    paint: NativePaint,
    row0: int,
    col0: int,
    h: int,
    w: int,
    layer_index: int,
) -> bytes:
    """Assemble an ``h x w`` chunk window into an ``(h*64) x (w*64)`` alpha canvas.

    Chunks are concatenated row-major at native 64x64 resolution -- no resize,
    no quantisation. A chunk with fewer than ``layer_index + 1`` layers
    contributes 64x64 zero bytes, so a missing layer is a transparent hole in
    the canvas rather than a shifted or dropped block.
    """
    if h < 1 or w < 1:
        raise ValueError(f"window must be at least 1x1, got {h}x{w}")
    if row0 < 0 or col0 < 0 or row0 + h > CHUNKS_PER_TILE or col0 + w > CHUNKS_PER_TILE:
        raise ValueError(
            f"window ({row0},{col0}) {h}x{w} outside the {CHUNKS_PER_TILE}x{CHUNKS_PER_TILE} grid"
        )
    if layer_index < 0:
        raise ValueError(f"layer_index must be >= 0, got {layer_index}")

    rows: list[bytes] = []
    for row in range(row0, row0 + h):
        alphas: list[bytes] = []
        for col in range(col0, col0 + w):
            stack = paint.chunk_at(row, col)
            alphas.append(stack[layer_index].alpha if layer_index < len(stack) else _ZERO_ALPHA)
        # Interleave at native resolution: each of the 64 pixel rows contributes
        # one 64-byte slice per chunk, so the result is a true (h*64)x(w*64)
        # image with row stride w*64 -- not 16 stacked chunk blobs.
        for local_row in range(ALPHA_SIZE):
            start = local_row * ALPHA_SIZE
            rows.append(b"".join(alpha[start : start + ALPHA_SIZE] for alpha in alphas))
    return b"".join(rows)


def graded_count(data: bytes) -> int:
    """Count partially-covered bytes (``0 < v < 255``) in ``data``."""
    if not data:
        return 0
    array = np.frombuffer(data, dtype=np.uint8)
    return int(np.count_nonzero((array > 0) & (array < 255)))


def canvas_informative_fraction(canvas: bytes) -> float:
    """Fraction of canvas bytes with partial coverage (``0 < v < 255``)."""
    if not canvas:
        return 0.0
    return graded_count(canvas) / len(canvas)


def canvas_is_informative(
    canvas: bytes, min_informative: float = DEFAULT_MIN_INFORMATIVE
) -> bool:
    """Reject uniform blankets; accept canvases with real graded brush coverage.

    A uniform all-zero / all-255 (or any single-value) canvas has no shape and
    is rejected. A canvas is informative when at least ``min_informative`` of
    its bytes are partially covered (``0 < v < 255``) -- the graded edge of a
    fractal brush. Binary-only 0/255 shapes are excluded by design (A5): the
    probe showed ~half of real layers are graded, so this keeps the signal that
    actually distinguishes brush patterns from flat paint.
    """
    if not canvas:
        return False
    array = np.frombuffer(canvas, dtype=np.uint8)
    if int(array.min()) == int(array.max()):
        return False
    return canvas_informative_fraction(canvas) >= min_informative


def canvas_signature(canvas: bytes) -> bytes:
    """Lossless canvas signature: the canvas bytes verbatim."""
    return canvas


def canvas_mae(left: bytes, right: bytes) -> float:
    """Normalised mean absolute byte difference over two equal-length canvases."""
    if len(left) != len(right):
        return 1.0
    if not left:
        return 0.0
    a = np.frombuffer(left, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(right, dtype=np.uint8).astype(np.int16)
    return float(np.abs(a - b).mean() / 255.0)


def canvas_mask_iou(left: bytes, right: bytes) -> float:
    """IoU of the painted (alpha > 0) masks -- a shape-agreement measure.

    MAE over a mostly-transparent canvas is dominated by shared zeros, so two
    different brush shapes can score well. IoU of the nonzero masks rejects
    those false positives: a real match has overlapping paint footprints.
    """
    if len(left) != len(right) or not left:
        return 0.0
    a = np.frombuffer(left, dtype=np.uint8) > 0
    b = np.frombuffer(right, dtype=np.uint8) > 0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return int(np.count_nonzero(a & b)) / union


def canvas_phash(canvas: bytes, h: int, w: int, grid: int = 8, levels: int = 8) -> bytes:
    """Coarse perceptual hash: block-mean canvas downsampled to ``grid x grid``.

    Used only to bucket near-matches for :func:`query_canvas_window`; the
    authoritative score is the full-canvas MAE. ``h``/``w`` are chunk counts so
    the reshape is exact (64 is divisible by 8).
    """
    array = np.frombuffer(canvas, dtype=np.uint8).reshape(h * ALPHA_SIZE, w * ALPHA_SIZE)
    block_h = (h * ALPHA_SIZE) // grid
    block_w = (w * ALPHA_SIZE) // grid
    blocks = array.reshape(grid, block_h, grid, block_w).mean(axis=(1, 3))
    quantised = np.clip((blocks * levels / 256.0).astype(np.int16), 0, levels - 1)
    return quantised.astype(np.uint8).tobytes()


def _graded_prefix_sums(paint: NativePaint) -> list[list[list[int]]]:
    """2D prefix sums of graded-byte counts per layer over the 16x16 chunk grid."""
    per_chunk = [
        [[0] * (CHUNKS_PER_TILE + 1) for _ in range(CHUNKS_PER_TILE + 1)]
        for _ in range(MAX_LAYERS)
    ]
    for row in range(CHUNKS_PER_TILE):
        for col in range(CHUNKS_PER_TILE):
            stack = paint.chunk_at(row, col)
            for layer_index, layer in enumerate(stack[:MAX_LAYERS]):
                per_chunk[layer_index][row + 1][col + 1] = graded_count(layer.alpha)
    prefix = [
        [[0] * (CHUNKS_PER_TILE + 1) for _ in range(CHUNKS_PER_TILE + 1)]
        for _ in range(MAX_LAYERS)
    ]
    for layer_index in range(MAX_LAYERS):
        for row in range(CHUNKS_PER_TILE):
            row_accumulator = 0
            for col in range(CHUNKS_PER_TILE):
                row_accumulator += per_chunk[layer_index][row + 1][col + 1]
                prefix[layer_index][row + 1][col + 1] = (
                    prefix[layer_index][row][col + 1] + row_accumulator
                )
    return prefix


def _window_graded_count(
    prefix: list[list[list[int]]], layer_index: int, row0: int, col0: int, size: int
) -> int:
    table = prefix[layer_index]
    return (
        table[row0 + size][col0 + size]
        - table[row0][col0 + size]
        - table[row0 + size][col0]
        + table[row0][col0]
    )


def discover_canvas_windows(
    paint: NativePaint,
    window: int = DEFAULT_WINDOW,
    min_informative: float = DEFAULT_MIN_INFORMATIVE,
    stride: int = DEFAULT_STRIDE,
) -> list[CanvasWindow]:
    """Slide a ``window x window`` chunk window and keep informative layer canvases.

    Positions start at 0 and advance by ``stride`` (default 1) while the window
    stays inside the 16x16 grid. For each position and layer index the canvas is
    assembled at native resolution; a graded-byte prefix sum skips assembly for
    layers that cannot reach ``min_informative``. Results are sorted by
    ``(row0, col0, layer_index)`` for deterministic output.
    """
    if window < 1 or window > CHUNKS_PER_TILE:
        raise ValueError(f"window must be in 1..{CHUNKS_PER_TILE}, got {window}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if not 0.0 <= min_informative <= 1.0:
        raise ValueError(f"min_informative must be in 0..1, got {min_informative}")

    prefix = _graded_prefix_sums(paint)
    threshold = min_informative * window * window * ALPHA_BYTES
    positions = range(0, CHUNKS_PER_TILE - window + 1, stride)
    found: list[CanvasWindow] = []
    for row0 in positions:
        for col0 in positions:
            for layer_index in range(MAX_LAYERS):
                if _window_graded_count(prefix, layer_index, row0, col0, window) < threshold:
                    continue
                canvas = assemble_layer_canvas(paint, row0, col0, window, window, layer_index)
                if not canvas_is_informative(canvas, min_informative):
                    continue
                found.append(
                    CanvasWindow(
                        row0=row0,
                        col0=col0,
                        h=window,
                        w=window,
                        layer_index=layer_index,
                        canvas=canvas,
                        signature=canvas_signature(canvas),
                    )
                )
    found.sort(key=lambda item: (item.row0, item.col0, item.layer_index))
    return found


def build_donor_canvas_index(
    donor_paints: Iterable[NativePaint],
    window: int = DEFAULT_WINDOW,
    min_informative: float = DEFAULT_MIN_INFORMATIVE,
    stride: int = DEFAULT_STRIDE,
) -> DonorCanvasIndex:
    """Assemble informative canvases for every donor tile and index them.

    Donor paints are sorted by source name then tile coordinates for stable
    ordering. Exact canvas signatures are the primary index; a coarse
    perceptual hash buckets near-matches for :func:`query_canvas_window`.
    """
    paints = tuple(
        sorted(donor_paints, key=lambda paint: (Path(paint.source).name, paint.tile_x, paint.tile_y))
    )
    by_signature: dict[bytes, list[tuple[int, CanvasWindow]]] = {}
    by_phash: dict[bytes, list[tuple[int, CanvasWindow]]] = {}
    for paint_index, paint in enumerate(paints):
        for item in discover_canvas_windows(paint, window, min_informative, stride):
            by_signature.setdefault(item.signature, []).append((paint_index, item))
            by_phash.setdefault(canvas_phash(item.canvas, item.h, item.w), []).append(
                (paint_index, item)
            )
    return DonorCanvasIndex(
        paints=paints,
        by_signature={key: tuple(value) for key, value in by_signature.items()},
        by_phash={key: tuple(value) for key, value in by_phash.items()},
    )


def _candidate_rank(candidate: CanvasCandidate) -> tuple:
    """Deterministic rank: lowest MAE, then stable address fields."""
    return (
        candidate.canvas_mae,
        candidate.donor_tile,
        candidate.offset_row,
        candidate.offset_col,
        candidate.donor_row0,
        candidate.donor_col0,
    )


def query_canvas_window(
    window: CanvasWindow,
    donor_index: DonorCanvasIndex,
    max_mae: float = DEFAULT_MAX_MAE,
    top: int = 8,
    max_mass_delta: float = DEFAULT_MAX_MASS_DELTA,
    min_mask_iou: float = DEFAULT_MIN_MASK_IOU,
) -> list[CanvasCandidate]:
    """Find donor canvases matching ``window`` at a constant chunk offset.

    Candidates come from the exact-signature bucket and the coarse-perceptual
    bucket, then are scored by full-canvas normalised MAE. Because real alpha
    canvases are sparse, MAE alone can rate a large faint blob and a small
    opaque speck as similar; ``max_mass_delta`` and ``min_mask_iou`` reject such
    false positives by requiring similar total alpha mass and overlapping
    painted footprints. The offset is
    ``(dev_row0 - donor_row0, dev_col0 - donor_col0)``. Only same-layer,
    same-size canvases are compared. Candidates are deduplicated by
    ``(donor_tile, offset_row, offset_col, layer_index)`` keeping the lowest
    MAE, then ranked by :func:`_candidate_rank`. ``top <= 0`` returns all.
    """
    if max_mae < 0.0:
        raise ValueError(f"max_mae must be >= 0, got {max_mae}")
    if not 0.0 <= max_mass_delta <= 1.0:
        raise ValueError(f"max_mass_delta must be in 0..1, got {max_mass_delta}")
    if not 0.0 <= min_mask_iou <= 1.0:
        raise ValueError(f"min_mask_iou must be in 0..1, got {min_mask_iou}")

    phash = canvas_phash(window.canvas, window.h, window.w)
    seen: set[tuple[int, int, int, int, int, int]] = set()
    pool: list[tuple[int, CanvasWindow]] = []
    entries = (
        *donor_index.by_signature.get(window.signature, ()),
        *donor_index.by_phash.get(phash, ()),
    )
    for paint_index, donor_window in entries:
        key = (
            paint_index,
            donor_window.row0,
            donor_window.col0,
            donor_window.h,
            donor_window.w,
            donor_window.layer_index,
        )
        if key in seen:
            continue
        seen.add(key)
        if (
            donor_window.layer_index != window.layer_index
            or donor_window.h != window.h
            or donor_window.w != window.w
        ):
            continue
        pool.append((paint_index, donor_window))

    informative_fraction = canvas_informative_fraction(window.canvas)
    dev_mass = int(np.frombuffer(window.canvas, dtype=np.uint8).sum())
    best: dict[tuple[str, int, int, int], CanvasCandidate] = {}
    for paint_index, donor_window in pool:
        donor_mass = int(np.frombuffer(donor_window.canvas, dtype=np.uint8).sum())
        if max(dev_mass, donor_mass) == 0:
            mass_delta = 0.0
        else:
            mass_delta = abs(dev_mass - donor_mass) / max(dev_mass, donor_mass)
        if mass_delta > max_mass_delta:
            continue
        if canvas_mask_iou(window.canvas, donor_window.canvas) < min_mask_iou:
            continue
        mae = canvas_mae(window.canvas, donor_window.canvas)
        if mae > max_mae:
            continue
        offset_row = window.row0 - donor_window.row0
        offset_col = window.col0 - donor_window.col0
        donor_tile = Path(donor_index.paints[paint_index].source).name
        candidate = CanvasCandidate(
            donor_tile=donor_tile,
            donor_row0=donor_window.row0,
            donor_col0=donor_window.col0,
            offset_row=offset_row,
            offset_col=offset_col,
            layer_index=window.layer_index,
            canvas_mae=mae,
            score=1.0 - mae,
            informative_fraction=informative_fraction,
        )
        key = (donor_tile, offset_row, offset_col, window.layer_index)
        previous = best.get(key)
        if previous is None or _candidate_rank(candidate) < _candidate_rank(previous):
            best[key] = candidate

    ranked = sorted(best.values(), key=_candidate_rank)
    return ranked[:top] if top > 0 else ranked
