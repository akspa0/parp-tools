"""Paint-region matching (Spec 319 Amendment A6).

The A2-A5 matchers scored whole-canvas MAE over mostly-zero canvases, so they
matched **absence** (shared zeros), not presence. This module matches the
*painted region* -- a 4-connected component of painted chunks -- and scores only
over the painted footprint.

The unit is the painted region. The descriptor is masked, layer-agnostic and
native-resolution. The index is the whole corpus (coarse from the zarr
``alpha_256`` signal, fine from native 64x64 paint). The similarity is masked
MAE / masked correlation / mask IoU / density ratio. Height/normal/minimap/WDL
are corroboration, not hard gates.

Only PAINT1 dumps and the zarr ``alpha_256`` signal are read; ADT parsing stays
in the C# tooling.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harvester.v316.plainfile import PlainZarrArray
from harvester.v319.native_swaths import (
    ALPHA_BYTES,
    ALPHA_SIZE,
    CHUNK_COUNT,
    CHUNKS_PER_TILE,
    LayerStack,
    NativePaint,
    load_native_paint,
)

DEFAULT_MIN_GRADED_FRACTION = 0.01
DEFAULT_PAINT_THRESHOLD = 0.02
DEFAULT_MIN_REGION_CHUNKS = 1
DEFAULT_DESCRIPTOR_GRID = 8
DEFAULT_TOP_K = 32
DEFAULT_MIN_CONSENSUS = 2
DEFAULT_MIN_MASK_IOU = 0.5
DEFAULT_MIN_MASKED_CORR = 0.7
DEFAULT_MAX_MASKED_MAE = 0.25
DEFAULT_DENSITY_RATIO = (0.5, 2.0)
PAINT_REGION_SIGNAL_SOURCE = "native-paint1-painted-region-masked"

_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class PaintRegion:
    """One 4-connected component of painted chunks in a tile."""

    tile_x: int
    tile_y: int
    members: tuple[int, ...]
    row_min: int
    col_min: int
    height: int
    width: int
    field: np.ndarray  # (h*64, w*64) float32 in [0, 1], max over layers 1..
    mask: np.ndarray  # (h*64, w*64) bool, field > threshold
    density: float
    mass: float
    layer_count: int

    @property
    def chunk_count(self) -> int:
        return len(self.members)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """``(row_min, col_min, height, width)`` in chunk units."""
        return (self.row_min, self.col_min, self.height, self.width)


@dataclass(frozen=True)
class DonorCoarseIndex:
    """Per-chunk descriptors for the whole corpus, from zarr ``alpha_256``."""

    descriptors: np.ndarray  # (N, grid*grid) float32, L2-normalized
    build_ids: tuple[str, ...]
    map_names: tuple[str, ...]
    build_index: np.ndarray  # (N,) int16
    map_index: np.ndarray  # (N,) int16
    tile_x: np.ndarray  # (N,) int16
    tile_y: np.ndarray  # (N,) int16
    chunk: np.ndarray  # (N,) int16
    densities: np.ndarray  # (N,) float32
    grid: int

    def __len__(self) -> int:
        return int(self.descriptors.shape[0])

    def address(self, row: int) -> tuple[str, str, int, int, int]:
        return (
            self.build_ids[int(self.build_index[row])],
            self.map_names[int(self.map_index[row])],
            int(self.tile_x[row]),
            int(self.tile_y[row]),
            int(self.chunk[row]),
        )


@dataclass(frozen=True)
class PaintRegionCandidate:
    """One donor region matching a dev painted region at a constant chunk offset."""

    dev_tile_x: int
    dev_tile_y: int
    dev_row_min: int
    dev_col_min: int
    dev_height: int
    dev_width: int
    dev_chunk_count: int
    donor_build: str
    donor_map: str
    donor_tile_x: int
    donor_tile_y: int
    offset_row: int
    offset_col: int
    consensus_chunks: int
    masked_mae: float
    masked_corr: float
    mask_iou: float
    density_ratio: float
    score: float
    donor_source: str = "alpha_256"
    same_coordinate: bool = False

    @property
    def is_same_coordinate(self) -> bool:
        """True when the donor tile is the dev tile's own coordinate at zero offset.

        The development map is a collage of shipping tiles; a donor at the same
        tile coordinate with no offset is the strongest provenance signal. It
        outranks a lookalike at a different coordinate (e.g. dev 2_0 -> Azeroth
        2_0 rather than Azeroth 31_49).
        """
        return (
            self.donor_tile_x == self.dev_tile_x
            and self.donor_tile_y == self.dev_tile_y
            and self.offset_row == 0
            and self.offset_col == 0
        )


# -- region discovery --------------------------------------------------------


def chunk_paint_field(stack: LayerStack) -> np.ndarray:
    """``(64, 64)`` float32 max alpha over layers 1.. (layer 0 is the base)."""
    field = np.zeros((ALPHA_SIZE, ALPHA_SIZE), dtype=np.float32)
    for layer in stack[1:]:
        array = np.frombuffer(layer.alpha, dtype=np.uint8).reshape(ALPHA_SIZE, ALPHA_SIZE)
        field = np.maximum(field, array.astype(np.float32) / 255.0)
    return field


def chunk_is_painted(
    stack: LayerStack, min_graded_fraction: float = DEFAULT_MIN_GRADED_FRACTION
) -> bool:
    """A chunk is painted when any layer has graded alpha above the threshold.

    Graded alpha (``0 < v < 255``) is the fractal brush edge; the generic
    all-0/all-255 blanket has no graded bytes and is excluded.
    """
    threshold = min_graded_fraction * ALPHA_BYTES
    for layer in stack[1:]:
        array = np.frombuffer(layer.alpha, dtype=np.uint8)
        graded = int(np.count_nonzero((array > 0) & (array < 255)))
        if graded >= threshold:
            return True
    return False


def painted_chunk_mask(
    paint: NativePaint, min_graded_fraction: float = DEFAULT_MIN_GRADED_FRACTION
) -> np.ndarray:
    """``(16, 16)`` bool: chunk has graded paint above the threshold."""
    mask = np.zeros((CHUNKS_PER_TILE, CHUNKS_PER_TILE), dtype=bool)
    for row in range(CHUNKS_PER_TILE):
        for col in range(CHUNKS_PER_TILE):
            mask[row, col] = chunk_is_painted(paint.chunk_at(row, col), min_graded_fraction)
    return mask


def _components(mask: np.ndarray) -> list[list[int]]:
    """4-connected components of a ``(16, 16)`` bool mask, as chunk indices."""
    seen = np.zeros_like(mask, dtype=bool)
    components: list[list[int]] = []
    for row in range(CHUNKS_PER_TILE):
        for col in range(CHUNKS_PER_TILE):
            if not mask[row, col] or seen[row, col]:
                continue
            queue = deque([(row, col)])
            seen[row, col] = True
            members: list[int] = []
            while queue:
                current_row, current_col = queue.popleft()
                members.append(current_row * CHUNKS_PER_TILE + current_col)
                for delta_row, delta_col in _NEIGHBOURS:
                    next_row, next_col = current_row + delta_row, current_col + delta_col
                    if (
                        0 <= next_row < CHUNKS_PER_TILE
                        and 0 <= next_col < CHUNKS_PER_TILE
                        and mask[next_row, next_col]
                        and not seen[next_row, next_col]
                    ):
                        seen[next_row, next_col] = True
                        queue.append((next_row, next_col))
            members.sort()
            components.append(members)
    return components


def assemble_region_field(
    paint: NativePaint,
    members: Iterable[int],
    row_min: int,
    col_min: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Assemble the native ``(h*64, w*64)`` paint field for a region."""
    field = np.zeros((height * ALPHA_SIZE, width * ALPHA_SIZE), dtype=np.float32)
    for chunk in members:
        row, col = divmod(chunk, CHUNKS_PER_TILE)
        chunk_field = chunk_paint_field(paint.chunk_at(row, col))
        row0 = (row - row_min) * ALPHA_SIZE
        col0 = (col - col_min) * ALPHA_SIZE
        field[row0 : row0 + ALPHA_SIZE, col0 : col0 + ALPHA_SIZE] = chunk_field
    return field


def discover_paint_regions(
    paint: NativePaint,
    min_graded_fraction: float = DEFAULT_MIN_GRADED_FRACTION,
    min_region_chunks: int = DEFAULT_MIN_REGION_CHUNKS,
    paint_threshold: float = DEFAULT_PAINT_THRESHOLD,
) -> list[PaintRegion]:
    """Discover 4-connected painted regions with native paint field + mask.

    Results are sorted deterministically by ``(-chunk_count, row_min, col_min)``.
    """
    if min_region_chunks < 1:
        raise ValueError("min_region_chunks must be >= 1")
    if not 0.0 <= paint_threshold <= 1.0:
        raise ValueError(f"paint_threshold must be in 0..1, got {paint_threshold}")

    mask = painted_chunk_mask(paint, min_graded_fraction)
    regions: list[PaintRegion] = []
    for members in _components(mask):
        if len(members) < min_region_chunks:
            continue
        rows = [chunk // CHUNKS_PER_TILE for chunk in members]
        cols = [chunk % CHUNKS_PER_TILE for chunk in members]
        row_min, col_min = min(rows), min(cols)
        height = max(rows) - row_min + 1
        width = max(cols) - col_min + 1
        field = assemble_region_field(paint, members, row_min, col_min, height, width)
        region_mask = field > paint_threshold
        density = float(region_mask.mean()) if region_mask.size else 0.0
        layer_count = max(len(paint.chunk_at(*divmod(chunk, CHUNKS_PER_TILE))) for chunk in members)
        regions.append(
            PaintRegion(
                tile_x=paint.tile_x,
                tile_y=paint.tile_y,
                members=tuple(members),
                row_min=row_min,
                col_min=col_min,
                height=height,
                width=width,
                field=field,
                mask=region_mask,
                density=density,
                mass=float(field.sum()),
                layer_count=layer_count,
            )
        )
    regions.sort(key=lambda region: (-region.chunk_count, region.row_min, region.col_min))
    return regions


# -- descriptor --------------------------------------------------------------


def resize_field(field: np.ndarray, grid: int = DEFAULT_DESCRIPTOR_GRID) -> np.ndarray:
    """Block-mean resize a ``(h*64, w*64)`` field to ``(grid, grid)``."""
    height, width = field.shape
    if height % grid != 0 or width % grid != 0:
        raise ValueError(f"field shape {field.shape} not divisible by grid {grid}")
    return field.reshape(grid, height // grid, grid, width // grid).mean(axis=(1, 3))


def normalize_descriptor(
    field: np.ndarray, mask: np.ndarray, grid: int = DEFAULT_DESCRIPTOR_GRID
) -> np.ndarray:
    """Masked, z-scored, L2-normalized descriptor: only painted blocks contribute."""
    field_grid = resize_field(field, grid)
    mask_grid = resize_field(mask.astype(np.float32), grid)
    painted = mask_grid > 0.5
    if not painted.any():
        return np.zeros(grid * grid, dtype=np.float32)
    values = field_grid[painted]
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-6:
        return np.zeros(grid * grid, dtype=np.float32)
    descriptor = (field_grid - mean) / std
    descriptor = descriptor * mask_grid
    norm = float(np.linalg.norm(descriptor))
    if norm < 1e-6:
        return np.zeros(grid * grid, dtype=np.float32)
    return (descriptor / norm).astype(np.float32).reshape(-1)


def chunk_descriptor_from_paint(
    stack: LayerStack,
    grid: int = DEFAULT_DESCRIPTOR_GRID,
    threshold: float = DEFAULT_PAINT_THRESHOLD,
) -> np.ndarray:
    """Descriptor for one dev chunk from its native 64x64 paint."""
    field = chunk_paint_field(stack)
    return normalize_descriptor(field, field > threshold, grid)


def chunk_descriptor_from_alpha256(
    block: np.ndarray,
    grid: int = DEFAULT_DESCRIPTOR_GRID,
    threshold: float = DEFAULT_PAINT_THRESHOLD,
) -> np.ndarray:
    """Descriptor for one donor chunk from its ``(16, 16, 4)`` ``alpha_256`` block."""
    if block.ndim != 3 or block.shape[2] < 2:
        return np.zeros(grid * grid, dtype=np.float32)
    field = block[:, :, 1:].max(axis=2).astype(np.float32)
    return normalize_descriptor(field, field > threshold, grid)


# -- coarse index ------------------------------------------------------------


def _revision_build_map(archive: Path) -> dict[str, str]:
    """Map build id -> zarr revision directory name."""
    mapping: dict[str, str] = {}
    for rev_dir in sorted((archive / "revisions").glob("*")):
        meta = rev_dir / "zarr.json"
        if not meta.exists():
            continue
        import json

        with meta.open("r", encoding="utf-8") as handle:
            build_id = str(json.load(handle).get("attributes", {}).get("build_id", ""))
        if build_id:
            mapping[build_id] = rev_dir.name
    return mapping


def enumerate_alpha_tiles(
    archive: Path,
    builds: Iterable[str],
    maps: Iterable[str] | None = None,
) -> list[tuple[str, str, int, int]]:
    """Enumerate ``(build, map, tile_x, tile_y)`` with present ``alpha_256``."""
    import pyarrow.parquet as pq

    build_set = set(builds)
    map_set = set(maps) if maps is not None else None
    table = pq.read_table(
        archive / "catalog.parquet",
        columns=["build_id", "map", "tile_x", "tile_y", "kind", "present"],
        filters=[("kind", "=", "alpha_256"), ("present", "=", True)],
    )
    tiles: set[tuple[str, str, int, int]] = set()
    for row in table.to_pylist():
        build = str(row["build_id"])
        map_name = str(row["map"])
        if build not in build_set:
            continue
        if map_set is not None and map_name not in map_set:
            continue
        tiles.add((build, map_name, int(row["tile_x"]), int(row["tile_y"])))
    return sorted(tiles)


def build_donor_coarse_index(
    archive: Path,
    builds: Iterable[str],
    maps: Iterable[str] | None = None,
    grid: int = DEFAULT_DESCRIPTOR_GRID,
    threshold: float = DEFAULT_PAINT_THRESHOLD,
    min_density: float = 0.01,
) -> DonorCoarseIndex:
    """Build the per-chunk coarse index from the zarr ``alpha_256`` signal.

    Every painted donor chunk (density >= ``min_density``) contributes one
    L2-normalized descriptor. The index is deterministic: tiles are sorted by
    ``(build, map, tile_x, tile_y)`` and chunks by index.
    """
    build_ids = tuple(sorted(set(builds)))
    rev_by_build = _revision_build_map(archive)
    tiles = enumerate_alpha_tiles(archive, build_ids, maps)
    map_names = tuple(sorted({map_name for _, map_name, _, _ in tiles}))

    descriptors: list[np.ndarray] = []
    build_index: list[int] = []
    map_index: list[int] = []
    tile_xs: list[int] = []
    tile_ys: list[int] = []
    chunks: list[int] = []
    densities: list[float] = []

    build_lookup = {build: index for index, build in enumerate(build_ids)}
    map_lookup = {map_name: index for index, map_name in enumerate(map_names)}
    cache: dict[tuple[str, str], PlainZarrArray] = {}
    for build, map_name, tile_x, tile_y in tiles:
        rev_id = rev_by_build.get(build)
        if rev_id is None:
            continue
        key = (rev_id, map_name)
        if key not in cache:
            path = archive / "revisions" / rev_id / "signals" / map_name / "alpha_256"
            if not path.exists():
                continue
            cache[key] = PlainZarrArray(path)
        try:
            field = cache[key].read_prefix((tile_y, tile_x))
        except (IndexError, FileNotFoundError):
            continue
        for chunk in range(CHUNK_COUNT):
            row, col = divmod(chunk, CHUNKS_PER_TILE)
            block = field[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
            if block.shape[2] < 2:
                continue
            paint = block[:, :, 1:].max(axis=2).astype(np.float32)
            mask = paint > threshold
            density = float(mask.mean())
            if density < min_density:
                continue
            descriptor = normalize_descriptor(paint, mask, grid)
            if not descriptor.any():
                continue
            descriptors.append(descriptor)
            build_index.append(build_lookup[build])
            map_index.append(map_lookup[map_name])
            tile_xs.append(tile_x)
            tile_ys.append(tile_y)
            chunks.append(chunk)
            densities.append(density)

    if descriptors:
        matrix = np.stack(descriptors).astype(np.float32)
    else:
        matrix = np.zeros((0, grid * grid), dtype=np.float32)
    return DonorCoarseIndex(
        descriptors=matrix,
        build_ids=build_ids,
        map_names=map_names,
        build_index=np.asarray(build_index, dtype=np.int16),
        map_index=np.asarray(map_index, dtype=np.int16),
        tile_x=np.asarray(tile_xs, dtype=np.int16),
        tile_y=np.asarray(tile_ys, dtype=np.int16),
        chunk=np.asarray(chunks, dtype=np.int16),
        densities=np.asarray(densities, dtype=np.float32),
        grid=grid,
    )


def query_coarse_index(
    descriptor: np.ndarray, index: DonorCoarseIndex, top_k: int = DEFAULT_TOP_K
) -> list[tuple[int, float]]:
    """Return the top-k ``(row, cosine_similarity)`` for a descriptor."""
    if len(index) == 0:
        return []
    scores = index.descriptors @ descriptor.astype(np.float32)
    if top_k <= 0 or top_k >= len(scores):
        order = np.argsort(-scores)
    else:
        order = np.argpartition(-scores, top_k)[:top_k]
        order = order[np.argsort(-scores[order])]
    return [(int(row), float(scores[row])) for row in order]


# -- masked similarity -------------------------------------------------------


def masked_similarity(
    dev_field: np.ndarray,
    dev_mask: np.ndarray,
    donor_field: np.ndarray,
    donor_mask: np.ndarray,
) -> dict[str, float]:
    """Masked MAE, masked correlation, mask IoU and density ratio.

    Every measure is computed over the union of the two painted footprints, so
    shared zeros outside the paint never dominate the score.
    """
    union = dev_mask | donor_mask
    if not union.any():
        return {"masked_mae": 1.0, "masked_corr": 0.0, "mask_iou": 0.0, "density_ratio": 0.0}
    left = dev_field[union].astype(np.float64)
    right = donor_field[union].astype(np.float64)
    masked_mae = float(np.abs(left - right).mean())
    if left.std() < 1e-6 or right.std() < 1e-6:
        masked_corr = 0.0
    else:
        masked_corr = float(np.corrcoef(left, right)[0, 1])
    intersection = int(np.count_nonzero(dev_mask & donor_mask))
    union_count = int(np.count_nonzero(union))
    mask_iou = intersection / union_count if union_count else 0.0
    dev_density = float(dev_mask.mean())
    donor_density = float(donor_mask.mean())
    density_ratio = donor_density / dev_density if dev_density > 0 else 0.0
    return {
        "masked_mae": masked_mae,
        "masked_corr": masked_corr,
        "mask_iou": mask_iou,
        "density_ratio": density_ratio,
    }


def _candidate_score(masked_corr: float, mask_iou: float, masked_mae: float, density_ratio: float) -> float:
    density_score = 1.0 - min(abs(density_ratio - 1.0), 1.0)
    return float(0.4 * masked_corr + 0.3 * mask_iou + 0.2 * (1.0 - masked_mae) + 0.1 * density_score)


# -- region matching ---------------------------------------------------------


def donor_region_field(
    archive: Path,
    rev_by_build: dict[str, str],
    build: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    region: PaintRegion,
    offset_row: int,
    offset_col: int,
    threshold: float,
    cache: dict[tuple[str, str, int, int], np.ndarray | None] | None = None,
    donor_paint_dir: Path | None = None,
    native_cache: dict[tuple[str, int, int], NativePaint | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Assemble the donor region's field at the offset.

    When ``donor_paint_dir`` holds a PAINT1 dump for the donor tile, the native
    64x64 paint is used and ``donor_source`` is ``"native"``. Otherwise the
    zarr ``alpha_256`` signal is upsampled 4x and ``donor_source`` is
    ``"alpha_256"``.
    """
    height, width = region.height, region.width
    field = np.zeros((height * ALPHA_SIZE, width * ALPHA_SIZE), dtype=np.float32)
    if donor_paint_dir is not None:
        paint_path = donor_paint_dir / f"{map_name}_{tile_x}_{tile_y}_paint.bin"
        if paint_path.exists():
            if native_cache is None:
                native_cache = {}
            native_key = (map_name, tile_x, tile_y)
            if native_key not in native_cache:
                try:
                    native_cache[native_key] = load_native_paint(paint_path)
                except (ValueError, OSError):
                    native_cache[native_key] = None
            donor_paint = native_cache[native_key]
            if donor_paint is not None:
                for chunk in region.members:
                    row, col = divmod(chunk, CHUNKS_PER_TILE)
                    donor_row = row - offset_row
                    donor_col = col - offset_col
                    if not (0 <= donor_row < CHUNKS_PER_TILE and 0 <= donor_col < CHUNKS_PER_TILE):
                        continue
                    chunk_field = chunk_paint_field(donor_paint.chunk_at(donor_row, donor_col))
                    row0 = (row - region.row_min) * ALPHA_SIZE
                    col0 = (col - region.col_min) * ALPHA_SIZE
                    field[row0 : row0 + ALPHA_SIZE, col0 : col0 + ALPHA_SIZE] = chunk_field
                return field, field > threshold, "native"
    if cache is None:
        cache = {}
    key = (build, map_name, tile_x, tile_y)
    if key not in cache:
        rev_id = rev_by_build.get(build)
        if rev_id is None:
            cache[key] = None
        else:
            path = archive / "revisions" / rev_id / "signals" / map_name / "alpha_256"
            if not path.exists():
                cache[key] = None
            else:
                try:
                    cache[key] = PlainZarrArray(path).read_prefix((tile_y, tile_x))
                except (IndexError, FileNotFoundError):
                    cache[key] = None
    alpha = cache[key]
    if alpha is None:
        return field, field > threshold, "alpha_256"
    for chunk in region.members:
        row, col = divmod(chunk, CHUNKS_PER_TILE)
        donor_row = row - offset_row
        donor_col = col - offset_col
        if not (0 <= donor_row < CHUNKS_PER_TILE and 0 <= donor_col < CHUNKS_PER_TILE):
            continue
        block = alpha[donor_row * 16 : (donor_row + 1) * 16, donor_col * 16 : (donor_col + 1) * 16, :]
        if block.shape[2] < 2:
            continue
        paint = block[:, :, 1:].max(axis=2).astype(np.float32)
        upsampled = np.repeat(np.repeat(paint, 4, axis=0), 4, axis=1)
        row0 = (row - region.row_min) * ALPHA_SIZE
        col0 = (col - region.col_min) * ALPHA_SIZE
        field[row0 : row0 + ALPHA_SIZE, col0 : col0 + ALPHA_SIZE] = upsampled
    return field, field > threshold, "alpha_256"


def match_region(
    region: PaintRegion,
    paint: NativePaint,
    index: DonorCoarseIndex,
    archive: Path,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_consensus: int = DEFAULT_MIN_CONSENSUS,
    min_mask_iou: float = DEFAULT_MIN_MASK_IOU,
    min_masked_corr: float = DEFAULT_MIN_MASKED_CORR,
    max_masked_mae: float = DEFAULT_MAX_MASKED_MAE,
    density_ratio_bounds: tuple[float, float] = DEFAULT_DENSITY_RATIO,
    threshold: float = DEFAULT_PAINT_THRESHOLD,
    top: int = 8,
    donor_paint_dir: Path | None = None,
) -> list[PaintRegionCandidate]:
    """Match one dev painted region against the whole-corpus coarse index.

    Per-chunk descriptors are queried against the coarse index; candidates are
    aggregated by ``(donor build, map, tile, offset)`` and a region match needs
    at least ``min_consensus`` chunks agreeing on the same donor tile + offset.
    The shortlist is then verified with the masked similarity over the painted
    footprint.
    """
    if min_consensus < 1:
        raise ValueError("min_consensus must be >= 1")
    if len(index) == 0:
        return []

    # 1. Per-chunk coarse query -> offset votes.
    votes: dict[tuple[str, str, int, int, int, int], int] = {}
    for chunk in region.members:
        row, col = divmod(chunk, CHUNKS_PER_TILE)
        descriptor = chunk_descriptor_from_paint(paint.chunk_at(row, col), index.grid, threshold)
        if not descriptor.any():
            continue
        for row_index, _score in query_coarse_index(descriptor, index, top_k):
            build, map_name, donor_tile_x, donor_tile_y, donor_chunk = index.address(row_index)
            donor_row, donor_col = divmod(donor_chunk, CHUNKS_PER_TILE)
            offset_row = row - donor_row
            offset_col = col - donor_col
            key = (build, map_name, donor_tile_x, donor_tile_y, offset_row, offset_col)
            votes[key] = votes.get(key, 0) + 1

    # 2. Keep aggregates with enough consensus, verify with masked similarity.
    rev_by_build = _revision_build_map(archive)
    cache: dict[tuple[str, str, int, int], np.ndarray | None] = {}
    native_cache: dict[tuple[str, int, int], NativePaint | None] = {}
    candidates: list[PaintRegionCandidate] = []
    for (build, map_name, donor_tile_x, donor_tile_y, offset_row, offset_col), consensus in votes.items():
        if consensus < min_consensus:
            continue
        donor_field, donor_mask, donor_source = donor_region_field(
            archive,
            rev_by_build,
            build,
            map_name,
            donor_tile_x,
            donor_tile_y,
            region,
            offset_row,
            offset_col,
            threshold,
            cache,
            donor_paint_dir=donor_paint_dir,
            native_cache=native_cache,
        )
        if not donor_mask.any():
            continue
        metrics = masked_similarity(region.field, region.mask, donor_field, donor_mask)
        if metrics["mask_iou"] < min_mask_iou:
            continue
        if metrics["masked_corr"] < min_masked_corr:
            continue
        if metrics["masked_mae"] > max_masked_mae:
            continue
        low, high = density_ratio_bounds
        if not (low <= metrics["density_ratio"] <= high):
            continue
        score = _candidate_score(
            metrics["masked_corr"], metrics["mask_iou"], metrics["masked_mae"], metrics["density_ratio"]
        )
        candidates.append(
            PaintRegionCandidate(
                dev_tile_x=region.tile_x,
                dev_tile_y=region.tile_y,
                dev_row_min=region.row_min,
                dev_col_min=region.col_min,
                dev_height=region.height,
                dev_width=region.width,
                dev_chunk_count=region.chunk_count,
                donor_build=build,
                donor_map=map_name,
                donor_tile_x=donor_tile_x,
                donor_tile_y=donor_tile_y,
                offset_row=offset_row,
                offset_col=offset_col,
                consensus_chunks=consensus,
                masked_mae=metrics["masked_mae"],
                masked_corr=metrics["masked_corr"],
                mask_iou=metrics["mask_iou"],
                density_ratio=metrics["density_ratio"],
                score=score,
                donor_source=donor_source,
                same_coordinate=(
                    donor_tile_x == region.tile_x
                    and donor_tile_y == region.tile_y
                    and offset_row == 0
                    and offset_col == 0
                ),
            )
        )
    candidates.sort(
        key=lambda candidate: (
            -int(candidate.is_same_coordinate),
            -candidate.score,
            -candidate.consensus_chunks,
            candidate.masked_mae,
            candidate.donor_build,
            candidate.donor_map,
            candidate.donor_tile_x,
            candidate.donor_tile_y,
            candidate.offset_row,
            candidate.offset_col,
        )
    )
    return candidates[:top] if top > 0 else candidates
