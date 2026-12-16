"""Alpha-mask-guided swath matcher (Spec 319 Amendment A2, first slice).

Alpha is the PRIMARY signal: the operator's "fractal brush patterns" are the
painted alpha masks, and the Spec 318 alpha paste atlas is the index. A *swath*
is a 4-connected block of chunks sharing one alpha signature; a candidate is a
donor block whose alpha key grid matches the swath at one constant chunk offset.
Height and minimap are cross-checks, never the driver.

This slice is discovery + ledger + contact sheet only. No writer changes.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from ..v316.correlate import _read_signal
from ..v316.pastes import alpha_key_grid as _pastes_alpha_key_grid
from ..v316.pastes import grow_blocks
from .chunkledger import load_dev_alpha

CHUNKS_PER_TILE = 16
PIXELS_PER_CHUNK = 16
MINIMAP_SIZE = 256
DEFAULT_MIN_CHUNKS = 4
DEFAULT_TOP_CANDIDATES = 8


@dataclass(frozen=True)
class Swath:
    """A contiguous multi-chunk block of one alpha signature."""

    key: str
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
class SwathCandidate:
    """One donor block matching a swath at a constant chunk offset."""

    build_id: str
    map: str
    tile_x: int
    tile_y: int
    block_id: str
    row_min: int
    col_min: int
    width: int
    height: int
    offset_row: int
    offset_col: int
    matched_chunks: int
    alpha_score: float
    rarity: float


def load_dev_alpha_grid(path: Path | str) -> np.ndarray:
    """Read a dev ``*_alpha.bin`` dump → (256, 256, 4) float32 little-endian grid.

    Delegates to the proven ``chunkledger.load_dev_alpha`` reader; Python never
    parses the ADT itself (the C# ``inspect adt alpha-dump`` verb owns that).
    """
    return load_dev_alpha(path)


def alpha_key_grid(grid: np.ndarray) -> list[str]:
    """Per-chunk alpha signature, reusing v316's quantisation verbatim.

    ``harvester.v316.pastes.chunk_alpha_signature`` is the single authority:
    16x16x4 sub-block, quantise 0.25, empty chunk (max < 0.05) → ``""``.
    """
    return _pastes_alpha_key_grid(grid)


def discover_swaths(
    key_grid: list[str] | tuple[str, ...],
    min_chunks: int = DEFAULT_MIN_CHUNKS,
    *,
    key_alias: Mapping[str, str] | None = None,
) -> list[Swath]:
    """Grow 4-connected blocks of chunks sharing one alpha key.

    Near-key tolerance: the signature is a sha256 prefix, so "near" cannot be
    read from the hash itself. Callers wanting a tolerance supply ``key_alias``,
    a mapping from equivalent signature keys to one canonical key (e.g. derived
    from a Hamming tolerance on the quantised 16x16x4 alpha block). The default
    (``None``) is exact signature equality — the same grouping the atlas uses.
    Empty keys (unpainted chunks) are never swaths.
    """
    if min_chunks < 1:
        raise ValueError("min_chunks must be >= 1")
    expected = CHUNKS_PER_TILE * CHUNKS_PER_TILE
    if len(key_grid) != expected:
        raise ValueError(f"key_grid must have {expected} entries, got {len(key_grid)}")
    keys = [key_alias.get(key, key) if key_alias else key for key in key_grid]
    swaths: list[Swath] = []
    for block in grow_blocks(keys, min_chunks):
        if not block["pattern_id"]:
            continue
        swaths.append(
            Swath(
                key=str(block["pattern_id"]),
                members=tuple(int(chunk) for chunk in block["chunks"]),
                row_min=int(block["row_min"]),
                col_min=int(block["col_min"]),
                height=int(block["height"]),
                width=int(block["width"]),
            )
        )
    swaths.sort(key=lambda swath: (-swath.chunk_count, swath.key, swath.row_min, swath.col_min))
    return swaths


@dataclass(frozen=True)
class _AtlasTables:
    blocks: tuple[dict[str, Any], ...]
    block_members: dict[str, frozenset[tuple[int, int]]]
    pattern_counts: dict[str, int]


@lru_cache(maxsize=8)
def _load_atlas_tables(atlas_dir: str) -> _AtlasTables:
    """Load the alpha atlas tables once per directory (deterministic, read-only)."""
    root = Path(atlas_dir)
    blocks = tuple(
        row
        for row in pq.read_table(root / "blocks.parquet").to_pylist()
        if row.get("signal", "alpha") == "alpha" and row.get("pattern_id")
    )
    members: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for row in pq.read_table(root / "instances.parquet").to_pylist():
        if row.get("signal", "alpha") != "alpha" or not row.get("pattern_id"):
            continue
        chunk = int(row["chunk"])
        members[str(row["block_id"])].add(divmod(chunk, CHUNKS_PER_TILE))
    patterns = {
        str(row["pattern_id"]): max(1, int(row["chunk_count"]))
        for row in pq.read_table(root / "patterns.parquet").to_pylist()
    }
    return _AtlasTables(blocks, {key: frozenset(value) for key, value in members.items()}, patterns)


def _candidate_rank(
    candidate: SwathCandidate,
) -> tuple[float, float, str, str, int, int, int, int]:
    """Rarity-weighted rank with a fully deterministic address tie-break."""
    return (
        -candidate.matched_chunks,
        -candidate.rarity,
        candidate.build_id,
        candidate.map,
        candidate.tile_x,
        candidate.tile_y,
        candidate.offset_row,
        candidate.offset_col,
    )


def query_swath(
    swath: Swath,
    atlas_dir: Path | str,
    *,
    top: int = DEFAULT_TOP_CANDIDATES,
) -> list[SwathCandidate]:
    """Find donor blocks whose alpha key grid matches the swath at a constant offset.

    A candidate must cover *every* swath chunk under one translation
    ``offset = (dev_row - donor_row, dev_col - donor_col)``; a partial match is
    not a placement. Candidates are ranked by matched chunks, then rarity
    (1 / atlas instance count — the generic default alpha is demoted), then
    donor address for deterministic tie-breaking.
    """
    tables = _load_atlas_tables(str(Path(atlas_dir).resolve()))
    dev_cells = swath.member_cells
    anchor_row, anchor_col = next(iter(dev_cells))
    rarity = 1.0 / tables.pattern_counts.get(swath.key, 1)
    best: dict[tuple[str, str, int, int, int, int], SwathCandidate] = {}
    for block in tables.blocks:
        if block["pattern_id"] != swath.key:
            continue
        donor_cells = tables.block_members.get(str(block["block_id"]))
        if not donor_cells:
            continue
        offsets = {(anchor_row - row, anchor_col - col) for row, col in donor_cells}
        for offset_row, offset_col in offsets:
            matched = sum(
                1
                for row, col in dev_cells
                if (row - offset_row, col - offset_col) in donor_cells
            )
            if matched != swath.chunk_count:
                continue
            build_id = str(block["build_id"])
            map_name = str(block["map"])
            tile_x, tile_y = int(block["tile_x"]), int(block["tile_y"])
            key = (build_id, map_name, tile_x, tile_y, offset_row, offset_col)
            candidate = SwathCandidate(
                build_id=build_id,
                map=map_name,
                tile_x=tile_x,
                tile_y=tile_y,
                block_id=str(block["block_id"]),
                row_min=int(block["row_min"]),
                col_min=int(block["col_min"]),
                width=int(block["width"]),
                height=int(block["height"]),
                offset_row=offset_row,
                offset_col=offset_col,
                matched_chunks=matched,
                alpha_score=matched / swath.chunk_count,
                rarity=rarity,
            )
            previous = best.get(key)
            if previous is None or _candidate_rank(candidate) < _candidate_rank(previous):
                best[key] = candidate
    ranked = sorted(best.values(), key=_candidate_rank)
    return ranked[:top] if top > 0 else ranked


def _as_minimap_array(tile: np.ndarray | Image.Image) -> np.ndarray:
    """Coerce a minimap tile to a 256x256x3 float array."""
    if isinstance(tile, Image.Image):
        array = np.asarray(tile.convert("RGB"), dtype=np.float32)
    else:
        array = np.asarray(tile, dtype=np.float32)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("minimap tile must be [H,W,3] or [H,W]")
    if array.shape[:2] != (MINIMAP_SIZE, MINIMAP_SIZE):
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
        array = np.asarray(image.resize((MINIMAP_SIZE, MINIMAP_SIZE)), dtype=np.float32)
    return array[..., :3]


def minimap_crop_corr(
    dev_tile: np.ndarray | Image.Image,
    donor_tile: np.ndarray | Image.Image,
    swath_rect: tuple[int, int, int, int],
    offset: tuple[int, int],
) -> float:
    """Correlate the swath's minimap crop against the donor's at the same rect.

    ``swath_rect`` is ``(row_min, col_min, height, width)`` in chunk units;
    ``offset`` is ``(dev_row - donor_row, dev_col - donor_col)`` so the donor
    crop is the same rect translated by ``-offset``. Returns a cosine
    similarity of mean-removed RGB vectors in [-1, 1]; 0.0 for a degenerate or
    out-of-bounds crop. This is the operator's "matches by eye" gate, never the
    driver of the match.
    """
    row_min, col_min, height, width = (int(value) for value in swath_rect)
    offset_row, offset_col = (int(value) for value in offset)
    dev_array = _as_minimap_array(dev_tile)
    donor_array = _as_minimap_array(donor_tile)
    r0, c0 = row_min * PIXELS_PER_CHUNK, col_min * PIXELS_PER_CHUNK
    r1 = r0 + height * PIXELS_PER_CHUNK
    c1 = c0 + width * PIXELS_PER_CHUNK
    dr0 = (row_min - offset_row) * PIXELS_PER_CHUNK
    dc0 = (col_min - offset_col) * PIXELS_PER_CHUNK
    dr1 = dr0 + height * PIXELS_PER_CHUNK
    dc1 = dc0 + width * PIXELS_PER_CHUNK
    bounds = (r0, c0, r1, c1, dr0, dc0, dr1, dc1)
    if min(bounds) < 0 or max(r1, c1, dr1, dc1) > MINIMAP_SIZE:
        return 0.0
    a = dev_array[r0:r1, c0:c1].reshape(-1)
    b = donor_array[dr0:dr1, dc0:dc1].reshape(-1)
    if a.size == 0 or a.size != b.size:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if norm_a <= 1e-6 or norm_b <= 1e-6:
        return 0.0
    return float(a @ b / (norm_a * norm_b))


def load_dev_minimap(minimap_dir: Path | str, tile_x: int, tile_y: int) -> np.ndarray | None:
    """Read ``development_<x>_<y>.png`` from the fixed dev minimap directory."""
    path = Path(minimap_dir) / f"development_{tile_x}_{tile_y}.png"
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


@lru_cache(maxsize=8)
def _build_to_rev(archive: str) -> dict[str, str]:
    """Map donor build ids to zarr revision ids from ``revisions/*/zarr.json``."""
    revisions = Path(archive) / "revisions"
    mapping: dict[str, str] = {}
    if not revisions.exists():
        return mapping
    for rev_dir in sorted(revisions.iterdir()):
        meta = rev_dir / "zarr.json"
        if not meta.exists():
            continue
        try:
            attributes = json.loads(meta.read_text(encoding="utf-8")).get("attributes", {})
        except (ValueError, OSError):
            continue
        mapping[str(attributes.get("build_id", rev_dir.name))] = rev_dir.name
    return mapping


def load_donor_minimap(
    donor_root: Path | str,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    *,
    archive: Path | str | None = None,
) -> np.ndarray | None:
    """Load a donor minimap: 0.5.3 zarr ``minimap_rgb`` or a 3.3.5 PNG tree."""
    if archive is not None and "0_5_3" in build_id:
        rev = _build_to_rev(str(Path(archive).resolve())).get(build_id)
        if rev is not None:
            try:
                signal = _read_signal(Path(archive), rev, map_name, "minimap_rgb", tile_x, tile_y)
            except (IndexError, FileNotFoundError, OSError):
                signal = None
            if signal is not None:
                array = np.asarray(signal, dtype=np.float32)
                if array.ndim == 3 and array.shape[2] >= 3:
                    low, high = float(array.min()), float(array.max())
                    return (array[..., :3] - low) / max(high - low, 1e-6) * 255.0
    path = Path(donor_root) / map_name / f"{map_name}_{tile_x}_{tile_y}.png"
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def load_donor_alpha_grid(
    archive: Path | str,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> np.ndarray | None:
    """Read a donor tile's ``alpha_256`` grid from the zarr archive."""
    rev = _build_to_rev(str(Path(archive).resolve())).get(build_id)
    if rev is None:
        return None
    try:
        signal = _read_signal(Path(archive), rev, map_name, "alpha_256", tile_x, tile_y)
    except (IndexError, FileNotFoundError, OSError):
        return None
    return signal


def alpha_crop_rgb(grid: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Render a chunk rect of an alpha grid as a float RGB crop in [0, 1]."""
    row_min, col_min, height, width = rect
    crop = np.asarray(grid, dtype=np.float32)[
        row_min * PIXELS_PER_CHUNK : (row_min + height) * PIXELS_PER_CHUNK,
        col_min * PIXELS_PER_CHUNK : (col_min + width) * PIXELS_PER_CHUNK,
        :,
    ]
    rgb = crop[..., :3].copy()
    rgb += crop[..., 3:4] * 0.5
    return np.clip(rgb, 0, 1)
