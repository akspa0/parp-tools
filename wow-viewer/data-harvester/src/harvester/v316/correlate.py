"""Cross-map correlation (Spec 316 Phase 4, T018–T021).

Three persisted stages, one run id (research R7, contracts/correlation.md):

1. **Candidate generation** — per-tile WDL signature (17x17 outer + 16x16 inner,
   D4-canonicalized, quantized) and minimap descriptor (32x32 luma,
   D4-canonicalized) bucket joins.
2. **Chunk verification** — per-chunk MCVT comparison under all 8 D4 transforms
   with a least-squares Z-scale fit through the origin, joined with AreaID and
   MCNK flag evidence.
3. **Block aggregation** — contiguous chunk matches sharing exactly one
   ``(transform_id, z_scale)`` collapse into a ``PasteBlock``. A block that would
   mix transforms is split, never merged (315 A1).

The engine is deterministic and archive-only: it reads stored signals, never a
client archive.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .contracts import CHUNKS_PER_TILE, SCHEMA_VERSION, get_signal_spec
from .plainfile import PlainZarrArray

#: D4 transforms as ``(name, (a, b, c, d), (offset_r, offset_c))`` on a 17x17 grid.
D4_TRANSFORMS: tuple[tuple[str, tuple[int, int, int, int], tuple[int, int]], ...] = (
    ("identity", (1, 0, 0, 1), (0, 0)),
    ("rot90", (0, 1, -1, 0), (0, 16)),
    ("rot180", (-1, 0, 0, -1), (16, 16)),
    ("rot270", (0, -1, 1, 0), (16, 0)),
    ("flipx", (1, 0, 0, -1), (0, 16)),
    ("flipy", (-1, 0, 0, 1), (16, 0)),
    ("transpose", (0, 1, 1, 0), (0, 0)),
    ("antitranspose", (0, -1, -1, 0), (16, 16)),
)

#: Acceptance rule (contracts/correlation.md §3): |z-1| <= 0.5 or RMSE <= 0.5 yd.
Z_SCALE_TOLERANCE = 0.5
RMSE_TOLERANCE_YD = 0.5
#: Candidate thresholds.
WDL_DISTANCE_THRESHOLD = 0.15
MINIMAP_SIMILARITY_THRESHOLD = 0.85
#: A tile pair below this count is recorded ``weak``, not dropped.
MIN_CHUNK_MATCHES = 4
#: Minimum members for a PasteBlock.
MIN_BLOCK_MEMBERS = 2


@dataclass(frozen=True)
class TileSignals:
    build_id: str
    map: str
    tile_x: int
    tile_y: int
    mcvt: np.ndarray | None = None  # [256,145]
    wdl_outer: np.ndarray | None = None  # [17,17]
    wdl_inner: np.ndarray | None = None  # [16,16]
    mcnk_flags: np.ndarray | None = None  # [16,16]
    area_ids: np.ndarray | None = None  # [256]
    minimap: np.ndarray | None = None  # [256,256,3]

    @property
    def tile(self) -> str:
        return f"{self.tile_x}_{self.tile_y}"

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (self.build_id, self.map, self.tile_x, self.tile_y)


@dataclass
class CandidatePair:
    src: TileSignals
    dst: TileSignals
    candidate_source: str
    wdl_signature_distance: float
    minimap_similarity: float


@dataclass
class ChunkMatch:
    pair_id: str
    src_chunk: int
    dst_chunk: int
    transform_id: int
    transform_matrix: tuple[int, ...]
    z_scale: float
    z_scale_residual_yd: float
    n_anchors: int
    mcvt_rmse_yd: float
    area_id_match: bool
    mcnk_flags_agree: bool
    minimap_similarity: float
    status: str


@dataclass
class PasteBlock:
    block_id: str
    src_build: str
    src_map: str
    src_tile_span: str
    dst_build: str
    dst_map: str
    dst_tile_span: str
    transform_id: int
    z_scale: float
    member_chunks: int
    coverage_fraction: float
    evidence: dict[str, float]
    provenance_level: str
    members: list[ChunkMatch] = field(default_factory=list)


# -- geometry ---------------------------------------------------------------


def mcvt_to_grid(mcvt: np.ndarray) -> np.ndarray:
    """Reconstruct a chunk's 17x17 vertex grid from its 145 MCVT samples."""
    values = np.asarray(mcvt, dtype=np.float64).reshape(-1)
    if values.size != 145:
        raise ValueError(f"MCVT has {values.size} samples, expected 145")
    grid = np.zeros((17, 17), dtype=np.float64)
    for row in range(9):
        grid[row * 2, 0::2] = values[row * 17 : row * 17 + 9]
    for row in range(8):
        grid[row * 2 + 1, 1::2] = values[row * 17 + 9 : row * 17 + 17]
    for r in range(17):
        for c in range(17):
            if (r % 2) == (c % 2):
                continue
            neighbours = [
                grid[rr, cc]
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                if 0 <= rr < 17 and 0 <= cc < 17
            ]
            grid[r, c] = float(np.mean(neighbours))
    return grid


def apply_transform(grid: np.ndarray, transform_id: int) -> np.ndarray:
    """Apply one D4 transform to a square grid (17x17 or 16x16)."""
    _, (a, b, c, d), (off_r, off_c) = D4_TRANSFORMS[transform_id]
    size = grid.shape[0]
    scale = (size - 1) / 16.0
    scaled_r = round(off_r * scale)
    scaled_c = round(off_c * scale)
    out = np.empty_like(grid)
    for r in range(size):
        for col in range(size):
            rr = a * r + b * col + scaled_r
            cc = c * r + d * col + scaled_c
            out[rr, cc] = grid[r, col]
    return out


def fit_z_scale(src: np.ndarray, dst: np.ndarray) -> tuple[float, float, int]:
    """Least-squares slope through the origin plus RMSE."""
    s = np.asarray(src, dtype=np.float64).reshape(-1)
    d = np.asarray(dst, dtype=np.float64).reshape(-1)
    mask = np.isfinite(s) & np.isfinite(d)
    s, d = s[mask], d[mask]
    if s.size == 0:
        return 1.0, math.inf, 0
    denom = float(np.dot(s, s))
    if denom <= 0.0:
        return 1.0, math.inf, int(s.size)
    z = float(np.dot(s, d) / denom)
    residual = d - z * s
    rmse = float(np.sqrt(np.mean(residual * residual)))
    return z, rmse, int(s.size)


def verify_chunk_pair(
    src_grid: np.ndarray, dst_grid: np.ndarray
) -> tuple[int, float, float, int, str]:
    """Return ``(transform_id, z_scale, rmse, n_anchors, status)`` for one chunk pair."""
    if float(np.var(src_grid)) <= 1e-9:
        return 0, 1.0, math.inf, 0, "flat"
    best: tuple[float, int, float, int] | None = None
    close = 0
    for transform_id in range(len(D4_TRANSFORMS)):
        transformed = apply_transform(src_grid, transform_id)
        z, rmse, anchors = fit_z_scale(transformed, dst_grid)
        if best is None or rmse < best[0]:
            best = (rmse, transform_id, z, anchors)
        if rmse <= RMSE_TOLERANCE_YD:
            close += 1
    assert best is not None
    rmse, transform_id, z, anchors = best
    accepted = abs(z - 1.0) <= Z_SCALE_TOLERANCE or rmse <= RMSE_TOLERANCE_YD
    if not accepted:
        return transform_id, z, rmse, anchors, "absent"
    return transform_id, z, rmse, anchors, "ambiguous" if close > 1 else "unique"


# -- signatures -------------------------------------------------------------


def _quantize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-9:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(((values - low) / (high - low) * 255.0).round(), 0, 255).astype(np.uint8)


def _canonical_bytes(outer: np.ndarray, inner: np.ndarray) -> bytes:
    candidates = []
    for transform_id in range(len(D4_TRANSFORMS)):
        t_outer = apply_transform(outer, transform_id)
        t_inner = apply_transform(inner, transform_id)
        candidates.append(_quantize(t_outer).tobytes() + _quantize(t_inner).tobytes())
    return min(candidates)


def wdl_signature(outer: np.ndarray, inner: np.ndarray) -> bytes:
    """D4-canonicalized, quantized WDL signature."""
    return _canonical_bytes(
        np.asarray(outer, dtype=np.float64), np.asarray(inner, dtype=np.float64)
    )


def signature_distance(a: bytes, b: bytes) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    return float(np.mean(np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)))


def minimap_descriptor(rgb: np.ndarray) -> bytes:
    """32x32 luma descriptor, D4-canonicalized and quantized."""
    image = np.asarray(rgb, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("minimap must be [H,W,3]")
    luma = image[..., :3].mean(axis=2)
    size = luma.shape[0]
    block = max(1, size // 32)
    trimmed = luma[: block * 32, : block * 32]
    small = trimmed.reshape(32, block, 32, block).mean(axis=(1, 3))
    candidates = [
        _quantize(apply_transform(small, transform_id)).tobytes()
        for transform_id in range(len(D4_TRANSFORMS))
    ]
    return min(candidates)


def minimap_similarity(a: bytes, b: bytes) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    delta = np.abs(
        np.frombuffer(a, dtype=np.uint8).astype(np.int16)
        - np.frombuffer(b, dtype=np.uint8).astype(np.int16)
    )
    return float(1.0 - delta.mean() / 255.0)


# -- stage 1: candidates ----------------------------------------------------


def generate_candidates(
    tiles: Iterable[TileSignals],
    *,
    wdl_threshold: float = WDL_DISTANCE_THRESHOLD,
    minimap_threshold: float = MINIMAP_SIMILARITY_THRESHOLD,
) -> list[CandidatePair]:
    """Generate candidate tile pairs from WDL and minimap signatures."""
    tile_list = list(tiles)
    signatures: dict[tuple[str, str, int, int], bytes] = {}
    descriptors: dict[tuple[str, str, int, int], bytes] = {}
    for tile in tile_list:
        if tile.wdl_outer is not None and tile.wdl_inner is not None:
            signatures[tile.key] = wdl_signature(tile.wdl_outer, tile.wdl_inner)
        if tile.minimap is not None:
            descriptors[tile.key] = minimap_descriptor(tile.minimap)

    candidates: list[CandidatePair] = []
    for i, src in enumerate(tile_list):
        for dst in tile_list[i + 1 :]:
            if src.key == dst.key:
                continue
            if src.build_id == dst.build_id and src.map == dst.map:
                continue
            wdl_distance = 1.0
            if src.key in signatures and dst.key in signatures:
                wdl_distance = signature_distance(signatures[src.key], signatures[dst.key])
            minimap_score = 0.0
            if src.key in descriptors and dst.key in descriptors:
                minimap_score = minimap_similarity(descriptors[src.key], descriptors[dst.key])
            if minimap_score >= minimap_threshold:
                source = "minimap-hash"
            elif wdl_distance <= wdl_threshold:
                source = "wdl-hash"
            else:
                continue
            candidates.append(
                CandidatePair(
                    src=src,
                    dst=dst,
                    candidate_source=source,
                    wdl_signature_distance=wdl_distance,
                    minimap_similarity=minimap_score,
                )
            )
    return candidates


# -- stage 2: chunk verification -------------------------------------------


def _pair_id(src: TileSignals, dst: TileSignals, run_id: str) -> str:
    payload = f"{run_id}|{src.build_id}|{src.map}|{src.tile}|{dst.build_id}|{dst.map}|{dst.tile}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def verify_pair(
    candidate: CandidatePair, run_id: str, *, min_chunk_matches: int = MIN_CHUNK_MATCHES
) -> tuple[dict[str, Any], list[ChunkMatch]]:
    """Verify every chunk of a candidate pair under all 8 D4 transforms."""
    src, dst = candidate.src, candidate.dst
    pair_id = _pair_id(src, dst, run_id)
    matches: list[ChunkMatch] = []
    if src.mcvt is None or dst.mcvt is None:
        return (
            {
                "pair_id": pair_id,
                "src_build": src.build_id,
                "src_map": src.map,
                "src_tile": src.tile,
                "dst_build": dst.build_id,
                "dst_map": dst.map,
                "dst_tile": dst.tile,
                "candidate_source": candidate.candidate_source,
                "wdl_signature_distance": candidate.wdl_signature_distance,
                "minimap_similarity": candidate.minimap_similarity,
                "chunk_matches": 0,
                "best_transform_id": -1,
                "best_z_scale": 1.0,
                "status": "rejected",
            },
            matches,
        )

    for chunk in range(CHUNKS_PER_TILE):
        src_grid = mcvt_to_grid(src.mcvt[chunk])
        dst_grid = mcvt_to_grid(dst.mcvt[chunk])
        transform_id, z, rmse, anchors, status = verify_chunk_pair(src_grid, dst_grid)
        if status in ("absent", "flat"):
            continue
        area_match = bool(
            src.area_ids is not None
            and dst.area_ids is not None
            and int(src.area_ids[chunk]) == int(dst.area_ids[chunk])
        )
        flags_agree = bool(
            src.mcnk_flags is not None
            and dst.mcnk_flags is not None
            and int(src.mcnk_flags[chunk // 16, chunk % 16])
            == int(dst.mcnk_flags[chunk // 16, chunk % 16])
        )
        matches.append(
            ChunkMatch(
                pair_id=pair_id,
                src_chunk=chunk,
                dst_chunk=chunk,
                transform_id=transform_id,
                transform_matrix=D4_TRANSFORMS[transform_id][1]
                + D4_TRANSFORMS[transform_id][2],
                z_scale=z,
                z_scale_residual_yd=rmse,
                n_anchors=anchors,
                mcvt_rmse_yd=rmse,
                area_id_match=area_match,
                mcnk_flags_agree=flags_agree,
                minimap_similarity=candidate.minimap_similarity,
                status=status,
            )
        )

    if matches:
        transforms = [m.transform_id for m in matches]
        best_transform = max(set(transforms), key=transforms.count)
        best_z = float(np.median([m.z_scale for m in matches if m.transform_id == best_transform]))
    else:
        best_transform, best_z = -1, 1.0
    status = (
        "matched"
        if len(matches) >= min_chunk_matches
        else ("weak" if matches else "rejected")
    )
    pair_row = {
        "pair_id": pair_id,
        "src_build": src.build_id,
        "src_map": src.map,
        "src_tile": src.tile,
        "dst_build": dst.build_id,
        "dst_map": dst.map,
        "dst_tile": dst.tile,
        "candidate_source": candidate.candidate_source,
        "wdl_signature_distance": candidate.wdl_signature_distance,
        "minimap_similarity": candidate.minimap_similarity,
        "chunk_matches": len(matches),
        "best_transform_id": best_transform,
        "best_z_scale": best_z,
        "status": status,
    }
    return pair_row, matches


# -- stage 3: PasteBlock aggregation ---------------------------------------


def _connected_components(chunks: set[int]) -> list[set[int]]:
    remaining = set(chunks)
    components: list[set[int]] = []
    while remaining:
        seed = remaining.pop()
        component = {seed}
        stack = [seed]
        while stack:
            current = stack.pop()
            row, col = divmod(current, 16)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = row + dr, col + dc
                if not (0 <= nr < 16 and 0 <= nc < 16):
                    continue
                neighbour = nr * 16 + nc
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    component.add(neighbour)
                    stack.append(neighbour)
        components.append(component)
    return components


def aggregate_paste_blocks(
    matches: Iterable[ChunkMatch],
    *,
    min_members: int = MIN_BLOCK_MEMBERS,
) -> list[PasteBlock]:
    """Collapse contiguous matches sharing one transform and Z scale into blocks."""
    groups: dict[tuple[int, float], list[ChunkMatch]] = {}
    for match in matches:
        key = (match.transform_id, round(match.z_scale, 3))
        groups.setdefault(key, []).append(match)

    blocks: list[PasteBlock] = []
    for (transform_id, z_scale), group in groups.items():
        by_pair: dict[str, list[ChunkMatch]] = {}
        for match in group:
            by_pair.setdefault(match.pair_id, []).append(match)
        for pair_id, pair_matches in by_pair.items():
            chunks = {m.src_chunk for m in pair_matches}
            for component in _connected_components(chunks):
                if len(component) < min_members:
                    continue
                members = [m for m in pair_matches if m.src_chunk in component]
                rows = [divmod(c, 16)[0] for c in component]
                cols = [divmod(c, 16)[1] for c in component]
                bbox = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
                mean_rmse = float(np.mean([m.mcvt_rmse_yd for m in members]))
                area_rate = float(np.mean([m.area_id_match for m in members]))
                flag_rate = float(np.mean([m.mcnk_flags_agree for m in members]))
                minimap = float(np.mean([m.minimap_similarity for m in members]))
                provenance = (
                    "exact"
                    if mean_rmse <= 0.1 and area_rate >= 0.9
                    else ("strong" if mean_rmse <= RMSE_TOLERANCE_YD else "weak")
                )
                block_id = hashlib.sha256(
                    (
                        pair_id
                        + "|"
                        + ",".join(str(c) for c in sorted(component))
                        + f"|{transform_id}|{z_scale}"
                    ).encode("utf-8")
                ).hexdigest()[:32]
                blocks.append(
                    PasteBlock(
                        block_id=block_id,
                        src_build="",
                        src_map="",
                        src_tile_span="",
                        dst_build="",
                        dst_map="",
                        dst_tile_span="",
                        transform_id=transform_id,
                        z_scale=z_scale,
                        member_chunks=len(members),
                        coverage_fraction=len(members) / bbox,
                        evidence={
                            "mean_mcvt_rmse_yd": mean_rmse,
                            "area_id_agreement_rate": area_rate,
                            "flag_agreement_rate": flag_rate,
                            "minimap_similarity": minimap,
                        },
                        provenance_level=provenance,
                        members=members,
                    )
                )
    return blocks


# -- archive integration ----------------------------------------------------


def _read_signal(
    archive: Path, rev_id: str, map_name: str, kind: str, tile_x: int, tile_y: int
) -> np.ndarray | None:
    path = archive / "revisions" / rev_id / "signals" / map_name / kind
    if not path.exists():
        return None
    array = PlainZarrArray(path)
    spec = get_signal_spec(kind)
    try:
        if spec.is_chunk_level:
            return array.read_prefix((tile_y, tile_x))
        return array.read_prefix((tile_y, tile_x))
    except (IndexError, FileNotFoundError):
        return None


def _revision_build_id(archive: Path, rev_id: str) -> str:
    meta = archive / "revisions" / rev_id / "zarr.json"
    if not meta.exists():
        return rev_id
    with meta.open("r", encoding="utf-8") as handle:
        return str(json.load(handle).get("attributes", {}).get("build_id", rev_id))


def load_tile_signals(
    archive: Path | str, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> TileSignals:
    root = Path(archive)
    build_id = _revision_build_id(root, rev_id)
    mcvt = _read_signal(root, rev_id, map_name, "mcvt", tile_x, tile_y)
    wdl_outer = _read_signal(root, rev_id, map_name, "wdl_outer_17", tile_x, tile_y)
    wdl_inner = _read_signal(root, rev_id, map_name, "wdl_inner_16", tile_x, tile_y)
    flags = _read_signal(root, rev_id, map_name, "mcnk_flags_16", tile_x, tile_y)
    minimap = _read_signal(root, rev_id, map_name, "minimap_rgb", tile_x, tile_y)
    area_ids = _load_area_ids(root, rev_id, map_name, tile_x, tile_y)
    return TileSignals(
        build_id=build_id,
        map=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        mcvt=mcvt,
        wdl_outer=wdl_outer,
        wdl_inner=wdl_inner,
        mcnk_flags=flags,
        area_ids=area_ids,
        minimap=minimap,
    )


def _load_area_ids(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> np.ndarray | None:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        return None
    rows = pq.read_table(catalog).to_pylist()
    ids = np.full(CHUNKS_PER_TILE, -1, dtype=np.int32)
    found = False
    for row in rows:
        if (
            row["rev_id"] == rev_id
            and row["map"] == map_name
            and int(row["tile_x"]) == tile_x
            and int(row["tile_y"]) == tile_y
            and int(row["chunk"]) >= 0
            and bool(row["present"])
        ):
            ids[int(row["chunk"])] = int(row.get("area_id", -1))
            found = True
    return ids if found else None


def _tiles_in_revision(archive: Path, rev_id: str, maps: set[str] | None) -> list[tuple[str, int, int]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        return []
    # Project only the tile-key columns and push the rev_id/present filter into the scan.
    # The catalog is 424 MB / 21.6 M rows, so the old read_table().to_pylist() scan was
    # minutes per call and dominated every paste-atlas build.
    table = pq.read_table(
        catalog,
        columns=["rev_id", "map", "tile_x", "tile_y", "present"],
        filters=[("rev_id", "=", rev_id), ("present", "=", True)],
    )
    if table.num_rows == 0:
        return []
    if maps is not None:
        table = table.filter(pc.is_in(table["map"], value_set=pa.array(sorted(maps))))
        if table.num_rows == 0:
            return []
    grouped = (
        table.select(["map", "tile_x", "tile_y"])
        .group_by(["map", "tile_x", "tile_y"])
        .aggregate([])
    )
    return sorted(
        (row["map"], int(row["tile_x"]), int(row["tile_y"])) for row in grouped.to_pylist()
    )


def run_correlation(
    archive: Path | str,
    rev_ids: list[str],
    *,
    maps: set[str] | None = None,
    out_dir: Path | str | None = None,
    min_chunk_matches: int = MIN_CHUNK_MATCHES,
    limit_pairs: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the three-stage correlation and persist the result."""
    root = Path(archive)
    started = time.monotonic()
    run_id = hashlib.sha256(
        ("|".join(sorted(rev_ids)) + "|" + ",".join(sorted(maps or []))).encode("utf-8")
    ).hexdigest()[:16]
    tiles: list[TileSignals] = []
    for rev_id in rev_ids:
        for map_name, tile_x, tile_y in _tiles_in_revision(root, rev_id, maps):
            tiles.append(load_tile_signals(root, rev_id, map_name, tile_x, tile_y))

    candidates = generate_candidates(tiles)
    if limit_pairs is not None:
        candidates = candidates[:limit_pairs]

    pair_rows: list[dict[str, Any]] = []
    all_matches: list[ChunkMatch] = []
    for candidate in candidates:
        pair_row, matches = verify_pair(
            candidate, run_id, min_chunk_matches=min_chunk_matches
        )
        pair_rows.append(pair_row)
        all_matches.extend(matches)

    blocks = aggregate_paste_blocks(all_matches)
    pair_lookup = {row["pair_id"]: row for row in pair_rows}
    for block in blocks:
        if not block.members:
            continue
        pair = pair_lookup.get(block.members[0].pair_id)
        if pair is None:
            continue
        block.src_build = pair["src_build"]
        block.src_map = pair["src_map"]
        block.src_tile_span = pair["src_tile"]
        block.dst_build = pair["dst_build"]
        block.dst_map = pair["dst_map"]
        block.dst_tile_span = pair["dst_tile"]

    summary = {
        "corr_run_id": run_id,
        "rev_ids": rev_ids,
        "maps": sorted(maps) if maps else "all",
        "tiles": len(tiles),
        "candidates": len(candidates),
        "pairs": len(pair_rows),
        "chunk_matches": len(all_matches),
        "blocks": len(blocks),
        "candidate_sources": {
            source: sum(1 for c in candidates if c.candidate_source == source)
            for source in ("wdl-hash", "minimap-hash", "embedding")
        },
        "acceptance_rule": {
            "z_scale_tolerance": Z_SCALE_TOLERANCE,
            "rmse_tolerance_yd": RMSE_TOLERANCE_YD,
            "min_chunk_matches": min_chunk_matches,
        },
        "wall_clock_s": round(time.monotonic() - started, 3),
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    target = Path(out_dir) if out_dir is not None else root / "correlations" / run_id
    target.mkdir(parents=True, exist_ok=True)
    _write_pairs(target / "pairs.parquet", pair_rows)
    _write_chunk_matches(target / "chunk-matches.parquet", all_matches)
    _write_blocks(target / "blocks.parquet", blocks)
    (target / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write_pairs(path: Path, rows: list[dict[str, Any]]) -> None:
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("src_build", pa.string()),
            ("src_map", pa.string()),
            ("src_tile", pa.string()),
            ("dst_build", pa.string()),
            ("dst_map", pa.string()),
            ("dst_tile", pa.string()),
            ("candidate_source", pa.string()),
            ("wdl_signature_distance", pa.float64()),
            ("minimap_similarity", pa.float64()),
            ("chunk_matches", pa.int32()),
            ("best_transform_id", pa.int32()),
            ("best_z_scale", pa.float64()),
            ("status", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def _write_chunk_matches(path: Path, matches: list[ChunkMatch]) -> None:
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("src_chunk", pa.int32()),
            ("dst_chunk", pa.int32()),
            ("transform_id", pa.int32()),
            ("transform_matrix", pa.list_(pa.int8())),
            ("z_scale", pa.float64()),
            ("z_scale_residual_yd", pa.float64()),
            ("n_anchors", pa.int32()),
            ("mcvt_rmse_yd", pa.float64()),
            ("area_id_match", pa.bool_()),
            ("mcnk_flags_agree", pa.bool_()),
            ("minimap_similarity", pa.float64()),
            ("status", pa.string()),
        ]
    )
    rows = [
        {
            "pair_id": m.pair_id,
            "src_chunk": m.src_chunk,
            "dst_chunk": m.dst_chunk,
            "transform_id": m.transform_id,
            "transform_matrix": list(m.transform_matrix),
            "z_scale": m.z_scale,
            "z_scale_residual_yd": m.z_scale_residual_yd,
            "n_anchors": m.n_anchors,
            "mcvt_rmse_yd": m.mcvt_rmse_yd,
            "area_id_match": m.area_id_match,
            "mcnk_flags_agree": m.mcnk_flags_agree,
            "minimap_similarity": m.minimap_similarity,
            "status": m.status,
        }
        for m in matches
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def _write_blocks(path: Path, blocks: list[PasteBlock]) -> None:
    schema = pa.schema(
        [
            ("block_id", pa.string()),
            ("src_build", pa.string()),
            ("src_map", pa.string()),
            ("src_tile_span", pa.string()),
            ("dst_build", pa.string()),
            ("dst_map", pa.string()),
            ("dst_tile_span", pa.string()),
            ("transform_id", pa.int32()),
            ("z_scale", pa.float64()),
            ("member_chunks", pa.int32()),
            ("coverage_fraction", pa.float64()),
            (
                "evidence",
                pa.struct(
                    [
                        ("mean_mcvt_rmse_yd", pa.float64()),
                        ("area_id_agreement_rate", pa.float64()),
                        ("flag_agreement_rate", pa.float64()),
                        ("minimap_similarity", pa.float64()),
                    ]
                ),
            ),
            ("provenance_level", pa.string()),
        ]
    )
    rows = [
        {
            "block_id": b.block_id,
            "src_build": b.src_build,
            "src_map": b.src_map,
            "src_tile_span": b.src_tile_span,
            "dst_build": b.dst_build,
            "dst_map": b.dst_map,
            "dst_tile_span": b.dst_tile_span,
            "transform_id": b.transform_id,
            "z_scale": b.z_scale,
            "member_chunks": b.member_chunks,
            "coverage_fraction": b.coverage_fraction,
            "evidence": b.evidence,
            "provenance_level": b.provenance_level,
        }
        for b in blocks
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def query_blocks(
    archive: Path | str,
    corr_run: str,
    *,
    dst_map: str | None = None,
    src_map: str | None = None,
    min_coverage: float = 0.0,
    provenance: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Query persisted PasteBlocks (contracts/correlation.md §8)."""
    root = Path(archive) / "correlations" / corr_run
    blocks_path = root / "blocks.parquet"
    if not blocks_path.exists():
        raise FileNotFoundError(f"no blocks.parquet under {root}")
    rows = pq.read_table(blocks_path).to_pylist()
    result = []
    for row in rows:
        if dst_map is not None and row["dst_map"] != dst_map:
            continue
        if src_map is not None and row["src_map"] != src_map:
            continue
        if float(row["coverage_fraction"]) < min_coverage:
            continue
        if provenance is not None and row["provenance_level"] not in provenance:
            continue
        result.append(row)
    return result
