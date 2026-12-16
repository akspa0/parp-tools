"""Native-resolution MCAL/MCLY swath matcher (Spec 319 Amendment A3, part 2).

The only input is the C# ``inspect adt native-paint-dump`` PAINT1 binary: native
64x64 MCAL alpha bytes plus the full MCLY layer stack (texture IDs, flags, alpha
offsets, effect IDs) for all 256 chunks of a tile. There is no resizing, no
16x16 quantisation, no single-hash collapse and no minimap gate anywhere in this
module. Water tiles match on paint alone.

A *swath* is a 4-connected block of chunks whose layer stacks match a donor
block at one constant chunk offset. Equality is decided by
:func:`chunk_paint_signature`, a lossless ordered tuple of
``(texture_id, flags, alpha)`` per layer. ``alpha_map_offset`` and ``effect_id``
are provenance fields, not paint, so they are deliberately excluded from the
equality authority (but retained on :class:`NativeLayer` for round-tripping).
"""

from __future__ import annotations

import struct
import sys
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"PAINT1"
HEADER_BYTES = 18  # 6 magic + 3 * int32 (tileX, tileY, chunkCount)
CHUNKS_PER_TILE = 16
CHUNK_COUNT = 256
ALPHA_SIZE = 64
ALPHA_BYTES = 4096  # 64 * 64 raw uint8
MAX_LAYERS = 4
DEFAULT_MIN_CHUNKS = 4

_LAYER_HEADER = struct.Struct("<iiii")
_INT32 = struct.Struct("<i")
_HEADER_TAIL = struct.Struct("<iii")
_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class NativeLayer:
    """One MCLY layer with its verbatim 64x64 MCAL alpha map."""

    texture_id: int
    flags: int
    alpha_map_offset: int
    effect_id: int
    alpha: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.alpha, bytes):
            object.__setattr__(self, "alpha", bytes(self.alpha))
        if len(self.alpha) != ALPHA_BYTES:
            raise ValueError(f"alpha must be exactly {ALPHA_BYTES} bytes, got {len(self.alpha)}")


LayerStack = tuple[NativeLayer, ...]


@dataclass(frozen=True)
class NativePaint:
    """One tile's 256 native layer stacks, in ``chunkY * 16 + chunkX`` order."""

    tile_x: int
    tile_y: int
    chunks: tuple[LayerStack, ...]
    source: str = ""

    def __post_init__(self) -> None:
        assert len(self.chunks) == CHUNK_COUNT, f"expected {CHUNK_COUNT} chunks, got {len(self.chunks)}"

    def chunk_at(self, row: int, col: int) -> LayerStack:
        """Return the layer stack at chunk ``(row, col)`` (0-based, row-major)."""
        if not (0 <= row < CHUNKS_PER_TILE and 0 <= col < CHUNKS_PER_TILE):
            raise IndexError(f"chunk ({row}, {col}) outside the 16x16 grid")
        return self.chunks[row * CHUNKS_PER_TILE + col]


@dataclass(frozen=True)
class NativeSwath:
    """A 4-connected block of chunks sharing one lossless paint signature."""

    signature: tuple
    members: tuple[int, ...]
    row_min: int
    col_min: int
    height: int
    width: int

    @property
    def chunk_count(self) -> int:
        return len(self.members)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        """``(row_min, col_min, height, width)`` in chunk units."""
        return (self.row_min, self.col_min, self.height, self.width)

    @property
    def member_cells(self) -> frozenset[tuple[int, int]]:
        return frozenset(divmod(chunk, CHUNKS_PER_TILE) for chunk in self.members)


@dataclass(frozen=True)
class NativeCandidate:
    """One donor block matching a swath at a constant chunk offset."""

    donor_tile: str
    donor_tile_x: int
    donor_tile_y: int
    donor_chunk: int
    offset_row: int
    offset_col: int
    matched_chunks: int
    texture_agreement: float
    alpha_mae: float
    score: float


@dataclass(frozen=True)
class DonorPaintIndex:
    """All donor paints plus a signature -> ``((paint_index, chunk_index), ...)`` map."""

    paints: tuple[NativePaint, ...]
    by_signature: dict[tuple, tuple[tuple[int, int], ...]]


def load_native_paint(path: Path | str) -> NativePaint:
    """Strictly parse a PAINT1 dump; reject truncation, bad magic and trailing bytes.

    Layout (all little-endian): ``PAINT1`` (6 bytes), int32 tileX, int32 tileY,
    int32 chunkCount=256, then 256 chunks in ``chunkY * 16 + chunkX`` order. Each
    chunk is int32 layerCount (0..4) followed, per layer, by int32 textureId,
    int32 flags, int32 alphaMapOffset, int32 effectId and 4096 raw alpha bytes.
    """
    source = str(path)
    data = Path(path).read_bytes()
    if len(data) < HEADER_BYTES:
        raise ValueError(f"{source}: truncated PAINT1 header: {len(data)} bytes < {HEADER_BYTES}")
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{source}: bad PAINT1 magic {data[: len(MAGIC)]!r}")

    def need(offset: int, size: int, what: str) -> None:
        if offset + size > len(data):
            raise ValueError(f"{source}: truncated {what} at byte {offset} (file has {len(data)})")

    tile_x, tile_y, chunk_count = _HEADER_TAIL.unpack_from(data, len(MAGIC))
    if chunk_count != CHUNK_COUNT:
        raise ValueError(f"{source}: chunkCount must be {CHUNK_COUNT}, got {chunk_count}")

    offset = HEADER_BYTES
    chunks: list[LayerStack] = []
    for chunk_index in range(CHUNK_COUNT):
        need(offset, _INT32.size, f"layerCount of chunk {chunk_index}")
        (layer_count,) = _INT32.unpack_from(data, offset)
        offset += _INT32.size
        if not 0 <= layer_count <= MAX_LAYERS:
            raise ValueError(
                f"{source}: chunk {chunk_index} layerCount {layer_count} outside 0..{MAX_LAYERS}"
            )
        layers: list[NativeLayer] = []
        for layer_index in range(layer_count):
            need(offset, _LAYER_HEADER.size, f"header of chunk {chunk_index} layer {layer_index}")
            texture_id, flags, alpha_map_offset, effect_id = _LAYER_HEADER.unpack_from(data, offset)
            offset += _LAYER_HEADER.size
            need(offset, ALPHA_BYTES, f"alpha of chunk {chunk_index} layer {layer_index}")
            alpha = data[offset : offset + ALPHA_BYTES]
            offset += ALPHA_BYTES
            layers.append(
                NativeLayer(
                    texture_id=texture_id,
                    flags=flags,
                    alpha_map_offset=alpha_map_offset,
                    effect_id=effect_id,
                    alpha=alpha,
                )
            )
        chunks.append(tuple(layers))

    if offset != len(data):
        raise ValueError(f"{source}: trailing bytes: consumed {offset}, file has {len(data)}")
    return NativePaint(tile_x=tile_x, tile_y=tile_y, chunks=tuple(chunks), source=source)


def chunk_paint_signature(layer_stack: LayerStack) -> tuple[tuple[int, int, bytes], ...]:
    """Lossless ordered paint authority: ``(texture_id, flags, alpha)`` per layer.

    No quantisation, no downsampling, no hashing. The 4096 alpha bytes are kept
    verbatim, so equality of two signatures means byte-exact paint equality.
    """
    return tuple((layer.texture_id, layer.flags, layer.alpha) for layer in layer_stack)


def alpha_mae(left: LayerStack, right: LayerStack) -> float:
    """Mean absolute alpha difference normalised to [0, 1] (divide by 255).

    Layers are compared index-by-index up to ``min(len(left), len(right))``. If
    the layer counts differ the stacks are not the same paint, so 1.0 is
    returned. Two empty stacks have MAE 0.0.
    """
    if len(left) != len(right):
        return 1.0
    if not left:
        return 0.0
    total = 0
    for left_layer, right_layer in zip(left, right, strict=True):
        total += sum(abs(a - b) for a, b in zip(left_layer.alpha, right_layer.alpha, strict=True))
    return total / (len(left) * ALPHA_BYTES * 255)


def texture_agreement(left: LayerStack, right: LayerStack) -> float:
    """Fraction of layers whose texture_id matches at the same index.

    The denominator is ``max(len(left), len(right), 1)``; missing layers count
    as disagreements. Two empty stacks agree completely (1.0).
    """
    if not left and not right:
        return 1.0
    matches = sum(
        1
        for left_layer, right_layer in zip(left, right, strict=False)
        if left_layer.texture_id == right_layer.texture_id
    )
    return matches / max(len(left), len(right), 1)


def paint_score(left: LayerStack, right: LayerStack) -> tuple[float, float, float]:
    """Return ``(score, texture_agreement, alpha_mae)``.

    The score formula is ``texture_agreement * (1.0 - alpha_mae)``: texture IDs
    gate the paint, and byte-exact alpha with full texture agreement scores 1.0.
    """
    agreement = texture_agreement(left, right)
    mae = alpha_mae(left, right)
    return (agreement * (1.0 - mae), agreement, mae)


def _is_painted(layer_stack: LayerStack) -> bool:
    return any(byte != 0 for layer in layer_stack for byte in layer.alpha)


def _stack_from_signature(signature: tuple) -> LayerStack:
    """Rebuild a comparable stack from a lossless signature.

    ``alpha_map_offset`` and ``effect_id`` are not paint fields and are not in
    the signature, so they are set to 0 here. This reference is the swath's seed
    stack and is used for tolerance comparisons in :func:`query_native_swath`.
    """
    return tuple(
        NativeLayer(
            texture_id=int(texture_id),
            flags=int(flags),
            alpha_map_offset=0,
            effect_id=0,
            alpha=bytes(alpha),
        )
        for texture_id, flags, alpha in signature
    )


def _stacks_match(
    seed: LayerStack, candidate: LayerStack, alpha_mae_tolerance: float
) -> bool:
    """Exact signature equality, or seed-anchored texture-ID + alpha MAE tolerance."""
    if alpha_mae_tolerance <= 0.0:
        return chunk_paint_signature(seed) == chunk_paint_signature(candidate)
    if tuple(layer.texture_id for layer in seed) != tuple(
        layer.texture_id for layer in candidate
    ):
        return False
    return alpha_mae(seed, candidate) <= alpha_mae_tolerance


def discover_native_swaths(
    paint: NativePaint,
    min_chunks: int = DEFAULT_MIN_CHUNKS,
    *,
    alpha_mae_tolerance: float = 0.0,
    skip_unpainted: bool = True,
) -> list[NativeSwath]:
    """Grow 4-connected blocks of native layer stacks over the 16x16 chunk grid.

    With the default ``alpha_mae_tolerance=0.0``, membership requires EXACT
    :func:`chunk_paint_signature` equality. With a positive tolerance, a chunk
    joins a block when its texture-ID sequence matches the SEED and its
    :func:`alpha_mae` against the SEED is within tolerance. This is
    seed-anchored, not transitive: two members can differ from each other by up
    to twice the tolerance, but each is compared only to the seed.

    ``skip_unpainted=True`` (the default) excludes stacks with no non-zero alpha
    byte, preventing a giant generic swath of empty chunks. Results are sorted
    deterministically by ``(-chunk_count, signature repr, row_min, col_min)``;
    a stable string repr is used because raw alpha bytes are not orderable.
    """
    if min_chunks < 1:
        raise ValueError("min_chunks must be >= 1")
    if alpha_mae_tolerance < 0.0:
        raise ValueError("alpha_mae_tolerance must be >= 0")

    visited: set[int] = set()
    swaths: list[NativeSwath] = []
    for start in range(CHUNK_COUNT):
        if start in visited:
            continue
        seed = paint.chunks[start]
        if skip_unpainted and not _is_painted(seed):
            continue
        visited.add(start)
        queue = deque([start])
        members: list[int] = []
        while queue:
            chunk = queue.popleft()
            members.append(chunk)
            row, col = divmod(chunk, CHUNKS_PER_TILE)
            for delta_row, delta_col in _NEIGHBOURS:
                next_row, next_col = row + delta_row, col + delta_col
                if not (0 <= next_row < CHUNKS_PER_TILE and 0 <= next_col < CHUNKS_PER_TILE):
                    continue
                neighbour = next_row * CHUNKS_PER_TILE + next_col
                if neighbour in visited:
                    continue
                neighbour_stack = paint.chunks[neighbour]
                if skip_unpainted and not _is_painted(neighbour_stack):
                    continue
                if _stacks_match(seed, neighbour_stack, alpha_mae_tolerance):
                    visited.add(neighbour)
                    queue.append(neighbour)
        if len(members) < min_chunks:
            continue
        rows, cols = zip(*(divmod(chunk, CHUNKS_PER_TILE) for chunk in members), strict=True)
        swaths.append(
            NativeSwath(
                signature=chunk_paint_signature(seed),
                members=tuple(sorted(members)),
                row_min=min(rows),
                col_min=min(cols),
                height=max(rows) - min(rows) + 1,
                width=max(cols) - min(cols) + 1,
            )
        )

    swaths.sort(
        key=lambda swath: (
            -swath.chunk_count,
            repr(swath.signature),
            swath.row_min,
            swath.col_min,
        )
    )
    return swaths


def build_donor_paint_index(paths: Iterable[Path | str]) -> DonorPaintIndex:
    """Load each donor PAINT1 dump once and index every chunk by lossless signature.

    Paths are sorted by ``str(path)`` for deterministic ordering. Malformed
    files are skipped with a warning on stderr rather than aborting the run.
    """
    ordered = sorted(paths, key=str)
    paints: list[NativePaint] = []
    entries: dict[tuple, list[tuple[int, int]]] = {}
    for path in ordered:
        try:
            paint = load_native_paint(path)
        except (ValueError, OSError) as exc:
            print(f"warning: skipping malformed donor paint {path}: {exc}", file=sys.stderr)
            continue
        paint_index = len(paints)
        paints.append(paint)
        for chunk_index, layer_stack in enumerate(paint.chunks):
            entries.setdefault(chunk_paint_signature(layer_stack), []).append(
                (paint_index, chunk_index)
            )
    return DonorPaintIndex(
        paints=tuple(paints),
        by_signature={key: tuple(value) for key, value in entries.items()},
    )


def _candidate_rank(candidate: NativeCandidate) -> tuple:
    """Deterministic rank: best score, largest block, least alpha error, then address."""
    return (
        -candidate.score,
        -candidate.matched_chunks,
        candidate.alpha_mae,
        candidate.donor_tile,
        candidate.offset_row,
        candidate.offset_col,
        candidate.donor_chunk,
    )


def query_native_swath(
    swath: NativeSwath,
    donor_paint_index: DonorPaintIndex,
    *,
    top: int = 8,
    min_score: float = 0.0,
    alpha_mae_tolerance: float = 0.0,
) -> list[NativeCandidate]:
    """Find donor blocks matching the swath at one constant chunk offset.

    There is no minimap gate, no zarr signal and no water special case: paint
    alone decides. Each donor chunk whose signature equals the swath's (or is
    within the documented seed-anchored tolerance) is an anchor. Every
    ``(donor anchor, dev member cell)`` pair defines a constant offset
    ``(dev_row - donor_row, dev_col - donor_col)``; the offset is accepted only
    when EVERY swath member maps in-bounds to a donor stack that matches the
    swath's seed stack. A partial match is never a placement.

    Scores are the mean of :func:`paint_score` over all matched member pairs.
    Candidates are deduplicated by ``(donor_tile, offset_row, offset_col)``
    keeping the best, then ranked by ``(-score, -matched_chunks, alpha_mae,
    donor_tile, offset_row, offset_col, donor_chunk)``. ``top <= 0`` returns all.
    """
    dev_cells = tuple(sorted(swath.member_cells))
    dev_reference = _stack_from_signature(swath.signature)

    if alpha_mae_tolerance <= 0.0:
        anchors = donor_paint_index.by_signature.get(swath.signature, ())
    else:
        anchors = tuple(
            (paint_index, chunk_index)
            for signature, locations in donor_paint_index.by_signature.items()
            if _stacks_match(dev_reference, _stack_from_signature(signature), alpha_mae_tolerance)
            for paint_index, chunk_index in locations
        )

    best: dict[tuple[str, int, int], NativeCandidate] = {}
    for paint_index, donor_chunk in anchors:
        donor_paint = donor_paint_index.paints[paint_index]
        donor_row, donor_col = divmod(donor_chunk, CHUNKS_PER_TILE)
        offsets = {
            (dev_row - donor_row, dev_col - donor_col) for dev_row, dev_col in dev_cells
        }
        for offset_row, offset_col in offsets:
            matched_stacks: list[LayerStack] = []
            for dev_row, dev_col in dev_cells:
                donor_row_at = dev_row - offset_row
                donor_col_at = dev_col - offset_col
                if not (0 <= donor_row_at < CHUNKS_PER_TILE and 0 <= donor_col_at < CHUNKS_PER_TILE):
                    break
                donor_stack = donor_paint.chunk_at(donor_row_at, donor_col_at)
                if not _stacks_match(dev_reference, donor_stack, alpha_mae_tolerance):
                    break
                matched_stacks.append(donor_stack)
            if len(matched_stacks) != swath.chunk_count:
                continue

            scored = [paint_score(dev_reference, stack) for stack in matched_stacks]
            score = sum(item[0] for item in scored) / len(scored)
            agreement = sum(item[1] for item in scored) / len(scored)
            mae = sum(item[2] for item in scored) / len(scored)
            if score < min_score:
                continue

            candidate = NativeCandidate(
                donor_tile=Path(donor_paint.source).name,
                donor_tile_x=donor_paint.tile_x,
                donor_tile_y=donor_paint.tile_y,
                donor_chunk=donor_chunk,
                offset_row=offset_row,
                offset_col=offset_col,
                matched_chunks=len(matched_stacks),
                texture_agreement=agreement,
                alpha_mae=mae,
                score=score,
            )
            key = (candidate.donor_tile, offset_row, offset_col)
            previous = best.get(key)
            if previous is None or _candidate_rank(candidate) < _candidate_rank(previous):
                best[key] = candidate

    ranked = sorted(best.values(), key=_candidate_rank)
    return ranked[:top] if top > 0 else ranked
