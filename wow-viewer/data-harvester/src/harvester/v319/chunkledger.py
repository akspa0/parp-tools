"""Chunk ledger (Spec 319 Phase A / US1).

For every development chunk and every evidence channel (``mcvt``, ``alpha``,
``mcnr``) this module answers one question: which corpus chunk carries the same
signal, and how well? A ledger row is either scored (donor identity + finite
score) or carries exactly one named rejection reason — never both, never
neither (data-model.md ``ChunkLedgerRow``).

Signatures come from the Spec 316 zarr signals only; Python never parses ADT
binaries. The exact-hash prefilter reuses the cross-era paste atlas built by
``harvester.v316.pastes``; the scored shortlist ranks the prefilter's
candidates per channel with mean-removed MAE similarity (research R2).

Atlas schema note: the merged cross-era atlas under ``<archive>/pastes/`` may
predate the ``signal``/``alpha_sha256`` columns (mcvt-only patterns). The
loader accepts both schemas; a channel whose index is missing simply finds no
exact hits and falls back to the seeds shortlist or ``below_gate``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..v316.contracts import CHUNKS_PER_TILE
from ..v316.correlate import _read_signal
from ..v316.pastes import (
    ALPHA_EMPTY_THRESHOLD,
    ALPHA_QUANT,
    MCVT_QUANT,
    RECORDS_PER_CHUNK,
    _chunk_arrays_from_dense,
)
from ..v316.plainfile import PlainZarrArray

#: Evidence channels, in ledger emission order.
CHANNELS = ("mcvt", "alpha", "mcnr")

#: Mean error that halves the channel score: ``score = 1 / (1 + mae / scale)``.
MCVT_MAE_SCALE_YD = 2.0
MCNR_MAE_SCALE = 16.0
ALPHA_MAE_SCALE = 1.0

#: 145 normals x 3 int8 bytes; the 448-byte zarr payload has 13 trailing pad bytes.
MCNR_NORMAL_BYTES = RECORDS_PER_CHUNK * 3

#: Deterministic cap on the scored shortlist per chunk/channel.
SHORTLIST_CAP = 24

REJECTION_REASONS = frozenset({"degenerate", "below_gate"})
ABSENT_SIGNAL_PREFIX = "absent_signal:"

LEDGER_SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("chunk_x", pa.int32()),
        ("chunk_y", pa.int32()),
        ("channel", pa.string()),
        ("donor_rev", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("donor_chunk_x", pa.int32()),
        ("donor_chunk_y", pa.int32()),
        ("score", pa.float32()),
        ("exact", pa.bool_()),
        ("rejected_reason", pa.string()),
    ]
)


# -- signatures --------------------------------------------------------------


def mcvt_signature(mcvt: np.ndarray, chunk: int) -> str:
    """Full sha256 of one chunk's quantised 145 heights (atlas ``mcvt_sha256``)."""
    heights = np.asarray(mcvt, dtype=np.float64).reshape(CHUNKS_PER_TILE, RECORDS_PER_CHUNK)
    quant = np.round(heights[chunk] * MCVT_QUANT).astype(np.int32)
    return hashlib.sha256(quant.tobytes()).hexdigest()


def canonical_mcnr(mcnr: np.ndarray, chunk: int) -> np.ndarray:
    """One chunk's normals as a canonical (145, 3) int8 array.

    Accepts the raw 448-byte chunkgrid payload (uint8, 13 pad bytes) or the
    dense-derived (256, 145, 3) int8 array from ``_chunk_arrays_from_dense``.
    """
    array = np.asarray(mcnr)
    if array.shape == (CHUNKS_PER_TILE, MCNR_NORMAL_BYTES + 13):
        raw = array[chunk][:MCNR_NORMAL_BYTES]
        return np.frombuffer(raw, dtype=np.int8).reshape(RECORDS_PER_CHUNK, 3)
    if array.shape == (CHUNKS_PER_TILE, RECORDS_PER_CHUNK, 3):
        return array[chunk].astype(np.int8)
    raise ValueError(f"mcnr must be (256, 448) or (256, 145, 3), got {array.shape}")


def mcnr_signature(mcnr: np.ndarray, chunk: int) -> str:
    """Full sha256 of one chunk's canonical 435 normal bytes."""
    return hashlib.sha256(canonical_mcnr(mcnr, chunk).tobytes()).hexdigest()


def alpha_signature(alpha: np.ndarray, chunk: int) -> str:
    """Full sha256 of one chunk's quantised 16x16x4 alpha block.

    Extends :func:`harvester.v316.pastes.chunk_alpha_signature` (its 16-char
    prefix) to the full digest so it can be compared against an atlas
    ``alpha_sha256`` column directly.
    """
    field = np.asarray(alpha, dtype=np.float32)
    if field.shape != (256, 256, 4):
        raise ValueError(f"alpha_256 must have shape (256, 256, 4), got {field.shape}")
    row, col = divmod(chunk, 16)
    block = field[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
    if float(block.max()) < ALPHA_EMPTY_THRESHOLD:
        return ""
    quant = np.round(block * ALPHA_QUANT).astype(np.uint8)
    return hashlib.sha256(quant.tobytes()).hexdigest()


def alpha_block(alpha: np.ndarray, chunk: int) -> np.ndarray:
    """One chunk's quantised uint8 16x16x4 alpha block."""
    field = np.asarray(alpha, dtype=np.float32)
    row, col = divmod(chunk, 16)
    block = field[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
    return np.round(block * ALPHA_QUANT).astype(np.uint8)


# -- degeneracy --------------------------------------------------------------


def mcvt_is_degenerate(mcvt: np.ndarray, chunk: int) -> bool:
    """A flat chunk carries no shape information (research R2)."""
    heights = np.asarray(mcvt, dtype=np.float64).reshape(CHUNKS_PER_TILE, RECORDS_PER_CHUNK)
    return float(np.ptp(heights[chunk])) <= 1e-6


def mcnr_is_degenerate(mcnr: np.ndarray, chunk: int) -> bool:
    """A chunk with one repeated normal (e.g. all-up 0,0,127) carries no information."""
    normals = canonical_mcnr(mcnr, chunk)
    return bool(np.ptp(normals) == 0 or np.unique(normals, axis=0).shape[0] == 1)


def alpha_is_degenerate(alpha: np.ndarray, chunk: int) -> bool:
    """An unpainted chunk (no alpha above the empty threshold) is degenerate."""
    return alpha_signature(alpha, chunk) == ""


DEGENERATE_CHECKS = {
    "mcvt": mcvt_is_degenerate,
    "alpha": alpha_is_degenerate,
    "mcnr": mcnr_is_degenerate,
}

SIGNATURE_CHECKS = {
    "mcvt": mcvt_signature,
    "alpha": alpha_signature,
    "mcnr": mcnr_signature,
}


# -- dev-side signal reads ---------------------------------------------------


@dataclass(frozen=True)
class DevTileSignals:
    """One development tile's per-channel arrays (None when the kind is absent)."""

    mcvt: np.ndarray | None
    mcnr: np.ndarray | None
    alpha: np.ndarray | None


def read_dev_tile(dev_signals: Path, tile_x: int, tile_y: int) -> DevTileSignals:
    """Read one dev tile's ``mcvt``/``mcnr``/``alpha_256`` from a signals dir."""
    kinds = {"mcvt": "mcvt", "mcnr": "mcnr", "alpha": "alpha_256"}
    arrays: dict[str, np.ndarray | None] = {}
    for channel, kind in kinds.items():
        path = dev_signals / kind
        if not path.exists():
            arrays[channel] = None
            continue
        try:
            arrays[channel] = PlainZarrArray(path).read_prefix((tile_y, tile_x))
        except IndexError:
            arrays[channel] = None
    return DevTileSignals(**arrays)


def dev_tiles(dev_signals: Path) -> list[tuple[int, int]]:
    """Enumerate development tiles via the ``present_mcvt`` presence grid."""
    present = dev_signals / "present_mcvt"
    if not present.exists():
        raise FileNotFoundError(f"no present_mcvt grid under {dev_signals}")
    array = PlainZarrArray(present)
    tiles: list[tuple[int, int]] = []
    for tile_y in range(array.shape[0]):
        for tile_x in range(array.shape[1]):
            coords = array.chunk_coords((tile_y, tile_x, 0))
            if array.chunk_path(coords).exists():
                tiles.append((tile_x, tile_y))
    return sorted(tiles)


# -- dump-based dev source (T003a) --------------------------------------------
#
# Operator directive: dev terrain is NOT harvested into zarr. The C#
# ``inspect adt chunk-dump`` / ``adt alpha-dump`` verbs write compact float32
# binaries that Python reads directly (C# owns ADT parsing; Python never
# parses ADT binaries).

#: Per-chunk dump record: base height + 145 MCVT relative heights, float32 LE.
CHUNKDUMP_FLOATS_PER_CHUNK = RECORDS_PER_CHUNK + 1

CHUNKDUMP_SUFFIX = "_chunkdump.bin"
ALPHA_DUMP_SUFFIX = "_alpha.bin"


def load_dev_chunkdump(path: Path | str) -> np.ndarray:
    """Read one ``<stem>_chunkdump.bin`` → (256, 146) float32 ``[base, mcvt[145]]``.

    Chunks the C# dumper found without an MCVT payload are 146 zeros.
    """
    data = Path(path).read_bytes()
    expected = CHUNKS_PER_TILE * CHUNKDUMP_FLOATS_PER_CHUNK * 4
    if len(data) != expected:
        raise ValueError(f"chunkdump {path} must be {expected} bytes, got {len(data)}")
    return np.frombuffer(data, dtype="<f4").reshape(CHUNKS_PER_TILE, CHUNKDUMP_FLOATS_PER_CHUNK)


def load_dev_alpha(path: Path | str) -> np.ndarray:
    """Read one ``adt alpha-dump`` ``<stem>_alpha.bin`` → (256, 256, 4) float32."""
    data = Path(path).read_bytes()
    expected = 256 * 256 * 4 * 4
    if len(data) != expected:
        raise ValueError(f"alpha dump {path} must be {expected} bytes, got {len(data)}")
    return np.frombuffer(data, dtype="<f4").reshape(256, 256, 4)


def dev_dump_tiles(chunkdump_dir: Path | str) -> list[tuple[int, int]]:
    """Enumerate dev tiles from ``<map>_<x>_<y>_chunkdump.bin`` stems."""
    tiles: list[tuple[int, int]] = []
    for path in sorted(Path(chunkdump_dir).glob(f"*{CHUNKDUMP_SUFFIX}")):
        stem = path.name[: -len(CHUNKDUMP_SUFFIX)]
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        try:
            tiles.append((int(parts[-2]), int(parts[-1])))
        except ValueError:
            continue
    return sorted(tiles)


def _dump_path(directory: Path | str, tile_x: int, tile_y: int, suffix: str) -> Path | None:
    """The one ``*_<x>_<y><suffix>`` dump under ``directory``, if present."""
    matches = sorted(Path(directory).glob(f"*_{tile_x}_{tile_y}{suffix}"))
    return matches[0] if matches else None


def _alpha_dump_path(alpha_dir: Path | str, tile_x: int, tile_y: int) -> Path | None:
    """The tile's alpha dump; dir-mode dumps are named ``<map>_<x>_<y>_tex0_alpha.bin``
    (the MCAL lives in the Cataclysm ``_tex0`` split), single-file dumps omit it."""
    for pattern in (
        f"*_{tile_x}_{tile_y}_tex0{ALPHA_DUMP_SUFFIX}",
        f"*_{tile_x}_{tile_y}{ALPHA_DUMP_SUFFIX}",
    ):
        matches = sorted(Path(alpha_dir).glob(pattern))
        if matches:
            return matches[0]
    return None


def read_dev_tile_dumps(
    chunkdump_dir: Path | str,
    alpha_dir: Path | str | None,
    tile_x: int,
    tile_y: int,
) -> tuple[DevTileSignals, np.ndarray]:
    """One dev tile's signals from the ADT dumps, plus its (256,) base heights.

    ``mcvt`` is the (256, 145) relative-height sample, ``alpha`` the
    (256, 256, 4) grid or None when the tile has no ``_tex0`` alpha dump;
    ``mcnr`` is always None (the dumps carry no normals).
    """
    dump_path = _dump_path(chunkdump_dir, tile_x, tile_y, CHUNKDUMP_SUFFIX)
    if dump_path is None:
        raise FileNotFoundError(f"no chunkdump for tile {tile_x}_{tile_y} under {chunkdump_dir}")
    dump = load_dev_chunkdump(dump_path)
    alpha: np.ndarray | None = None
    if alpha_dir is not None:
        alpha_path = _alpha_dump_path(alpha_dir, tile_x, tile_y)
        if alpha_path is not None:
            alpha = load_dev_alpha(alpha_path)
    signals = DevTileSignals(mcvt=np.ascontiguousarray(dump[:, 1:]), mcnr=None, alpha=alpha)
    return signals, np.ascontiguousarray(dump[:, 0])


def mcvt_dump_is_degenerate(mcvt: np.ndarray, chunk: int, base: np.ndarray) -> bool:
    """A blank dev chunk: all-zero MCVT *and* zero base height (T003a dump rule).

    Unlike :func:`mcvt_is_degenerate` (zarr path, ptp check) a chunk that is
    flat at a non-zero elevation keeps its absolute-Z information and is scored.
    """
    heights = np.asarray(mcvt, dtype=np.float64).reshape(CHUNKS_PER_TILE, RECORDS_PER_CHUNK)
    return bool(np.all(heights[chunk] == 0.0) and float(np.asarray(base)[chunk]) == 0.0)


# -- donor-side signal reads -------------------------------------------------


@dataclass(frozen=True, order=True)
class DonorAddress:
    """A corpus chunk address; ``rev`` is a zarr revision id or a build id."""

    rev: str
    map: str
    tile_x: int
    tile_y: int
    chunk: int


@dataclass(frozen=True)
class DonorTileSignals:
    mcvt: np.ndarray | None
    mcnr: np.ndarray | None  # canonical (256, 145, 3) int8
    alpha: np.ndarray | None


class DonorReader:
    """Reads donor tile signals from the Spec 316 archive, with caching."""

    def __init__(self, archive: Path) -> None:
        self.archive = Path(archive)
        self._rev_by_build: dict[str, str] = {}
        for rev_dir in sorted((self.archive / "revisions").glob("*")):
            meta = rev_dir / "zarr.json"
            if not meta.exists():
                continue
            with meta.open("r", encoding="utf-8") as handle:
                build_id = str(json.load(handle).get("attributes", {}).get("build_id", ""))
            if build_id:
                self._rev_by_build[build_id] = rev_dir.name
        self._cache: dict[tuple[str, str, int, int], DonorTileSignals] = {}

    def resolve_rev(self, rev: str) -> str | None:
        """Map a build id or revision id to a zarr revision directory name."""
        if (self.archive / "revisions" / rev).exists():
            return rev
        return self._rev_by_build.get(rev)

    def tile(self, rev: str, map_name: str, tile_x: int, tile_y: int) -> DonorTileSignals | None:
        rev_id = self.resolve_rev(rev)
        if rev_id is None:
            return None
        key = (rev_id, map_name, tile_x, tile_y)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        mcvt = _read_signal(self.archive, rev_id, map_name, "mcvt", tile_x, tile_y)
        mcnr_raw = _read_signal(self.archive, rev_id, map_name, "mcnr", tile_x, tile_y)
        alpha = _read_signal(self.archive, rev_id, map_name, "alpha_256", tile_x, tile_y)
        if mcvt is None:
            height = _read_signal(self.archive, rev_id, map_name, "height_257", tile_x, tile_y)
            if height is not None:
                normal = _read_signal(self.archive, rev_id, map_name, "normal_xyz", tile_x, tile_y)
                mcvt, mcnr_dense = _chunk_arrays_from_dense(height, normal)
                if mcnr_raw is None:
                    mcnr_raw = mcnr_dense
        mcnr = (
            np.stack([canonical_mcnr(mcnr_raw, c) for c in range(CHUNKS_PER_TILE)])
            if mcnr_raw is not None
            else None
        )
        signals = DonorTileSignals(mcvt=mcvt, mcnr=mcnr, alpha=alpha)
        self._cache[key] = signals
        return signals


# -- atlas -------------------------------------------------------------------


@dataclass(frozen=True)
class PasteAtlas:
    """Exact-hash indexes over the cross-era paste atlas (research R1)."""

    by_mcvt: dict[str, list[str]]
    by_mcnr: dict[str, list[str]]
    by_alpha: dict[str, list[str]]
    instances: dict[str, list[DonorAddress]]


def load_atlas(atlas_dir: Path) -> PasteAtlas:
    """Load patterns + instances, tolerating the mcvt-only legacy schema."""
    patterns = pq.read_table(atlas_dir / "patterns.parquet").to_pylist()
    by_mcvt: dict[str, list[str]] = defaultdict(list)
    by_mcnr: dict[str, list[str]] = defaultdict(list)
    by_alpha: dict[str, list[str]] = defaultdict(list)
    for row in patterns:
        pattern_id = str(row["pattern_id"])
        if row.get("mcvt_sha256"):
            by_mcvt[str(row["mcvt_sha256"])].append(pattern_id)
        if row.get("mcnr_sha256"):
            by_mcnr[str(row["mcnr_sha256"])].append(pattern_id)
        if row.get("alpha_sha256"):
            by_alpha[str(row["alpha_sha256"])].append(pattern_id)
    instances: dict[str, list[DonorAddress]] = defaultdict(list)
    for row in pq.read_table(atlas_dir / "instances.parquet").to_pylist():
        instances[str(row["pattern_id"])].append(
            DonorAddress(
                rev=str(row["build_id"]),
                map=str(row["map"]),
                tile_x=int(row["tile_x"]),
                tile_y=int(row["tile_y"]),
                chunk=int(row["chunk"]),
            )
        )
    return PasteAtlas(
        by_mcvt=dict(by_mcvt),
        by_mcnr=dict(by_mcnr),
        by_alpha=dict(by_alpha),
        instances=dict(instances),
    )


# -- seeds (contracts/seeds.md, research R5) ----------------------------------


@dataclass(frozen=True)
class SeedRegion:
    """One human-verified region: dev tiles + donor map + constant offset."""

    name: str
    source: str
    dev_tiles: frozenset[tuple[int, int]]
    donor_rev: str
    donor_map: str
    offset_dx: int
    offset_dy: int
    weight: float


def load_seeds(path: Path | None) -> list[SeedRegion]:
    """Load a seeds.json per contracts/seeds.md; empty when ``path`` is None."""
    if path is None:
        return []
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    regions: list[SeedRegion] = []
    for raw in payload.get("regions", []):
        tiles_raw = raw["dev_tiles"]
        if isinstance(tiles_raw, dict):
            tiles = {
                (x, y)
                for x in range(int(tiles_raw["x_min"]), int(tiles_raw["x_max"]) + 1)
                for y in range(int(tiles_raw["y_min"]), int(tiles_raw["y_max"]) + 1)
            }
        else:
            tiles = {(int(x), int(y)) for x, y in tiles_raw}
        offset = raw.get("offset", {})
        regions.append(
            SeedRegion(
                name=str(raw["name"]),
                source=str(raw.get("source", "unknown")),
                dev_tiles=frozenset(tiles),
                donor_rev=str(raw["donor_rev"]),
                donor_map=str(raw["donor_map"]),
                offset_dx=int(offset.get("dx", 0)),
                offset_dy=int(offset.get("dy", 0)),
                weight=float(raw.get("weight", 1.0)),
            )
        )
    return regions


def seed_addresses(regions: list[SeedRegion], tile_x: int, tile_y: int, chunk: int) -> list[DonorAddress]:
    """Donor chunks proposed by the seeds for one dev chunk (same chunk index)."""
    addresses = [
        DonorAddress(
            rev=region.donor_rev,
            map=region.donor_map,
            tile_x=tile_x + region.offset_dx,
            tile_y=tile_y + region.offset_dy,
            chunk=chunk,
        )
        for region in regions
        if (tile_x, tile_y) in region.dev_tiles
    ]
    return sorted(set(addresses))


# -- ledger rows --------------------------------------------------------------


@dataclass(frozen=True)
class LedgerRow:
    """One dev chunk's verdict on one evidence channel (data-model.md)."""

    tile_x: int
    tile_y: int
    chunk_x: int
    chunk_y: int
    channel: str
    donor_rev: str | None
    donor_map: str | None
    donor_tile_x: int | None
    donor_tile_y: int | None
    donor_chunk_x: int | None
    donor_chunk_y: int | None
    score: float | None
    exact: bool
    rejected_reason: str | None

    def validate(self) -> None:
        """A row is scored or rejected — never both, never neither."""
        scored = self.score is not None
        rejected = self.rejected_reason is not None
        if scored == rejected:
            raise ValueError(f"row must be scored or rejected, got both={scored}")
        if scored and not math.isfinite(self.score):
            raise ValueError(f"score must be finite, got {self.score}")
        if rejected:
            reason = str(self.rejected_reason)
            if reason in REJECTION_REASONS:
                return
            if reason.startswith(ABSENT_SIGNAL_PREFIX) and reason[len(ABSENT_SIGNAL_PREFIX) :]:
                return
            raise ValueError(f"unknown rejection reason {reason!r}")
        if not self.exact and self.donor_rev is None:
            raise ValueError("scored row requires a donor identity")


def validate_ledger_rows(rows: list[LedgerRow]) -> None:
    """Validate every row's scored-or-rejected invariant (T006)."""
    for row in rows:
        row.validate()


def _rejected(row: LedgerRow, reason: str) -> LedgerRow:
    return LedgerRow(
        tile_x=row.tile_x,
        tile_y=row.tile_y,
        chunk_x=row.chunk_x,
        chunk_y=row.chunk_y,
        channel=row.channel,
        donor_rev=None,
        donor_map=None,
        donor_tile_x=None,
        donor_tile_y=None,
        donor_chunk_x=None,
        donor_chunk_y=None,
        score=None,
        exact=False,
        rejected_reason=reason,
    )


# -- scoring -----------------------------------------------------------------


def _mae_score(mae: float, scale: float) -> float:
    return 1.0 / (1.0 + mae / scale)


def score_candidate(
    channel: str,
    dev: DevTileSignals,
    chunk: int,
    donor: DonorTileSignals,
    donor_chunk: int,
) -> float | None:
    """Per-channel MAE similarity of one dev/donor chunk pair (research R2)."""
    if channel == "mcvt":
        if dev.mcvt is None or donor.mcvt is None:
            return None
        a = np.asarray(dev.mcvt, dtype=np.float64).reshape(CHUNKS_PER_TILE, RECORDS_PER_CHUNK)[chunk]
        b = np.asarray(donor.mcvt, dtype=np.float64).reshape(CHUNKS_PER_TILE, RECORDS_PER_CHUNK)[
            donor_chunk
        ]
        a = a - a.mean()
        b = b - b.mean()
        return _mae_score(float(np.mean(np.abs(a - b))), MCVT_MAE_SCALE_YD)
    if channel == "mcnr":
        if dev.mcnr is None or donor.mcnr is None:
            return None
        a = canonical_mcnr(dev.mcnr, chunk).astype(np.float64)
        b = donor.mcnr[donor_chunk].astype(np.float64)
        return _mae_score(float(np.mean(np.abs(a - b))), MCNR_MAE_SCALE)
    if channel == "alpha":
        if dev.alpha is None or donor.alpha is None:
            return None
        a = alpha_block(dev.alpha, chunk).astype(np.float64)
        b = alpha_block(donor.alpha, donor_chunk).astype(np.float64)
        return _mae_score(float(np.mean(np.abs(a - b))), ALPHA_MAE_SCALE)
    raise ValueError(f"unknown channel {channel!r}")


# -- atlas query (T005) -------------------------------------------------------


def query_chunk_channel(
    atlas: PasteAtlas,
    reader: DonorReader,
    dev: DevTileSignals,
    tile_x: int,
    tile_y: int,
    chunk: int,
    channel: str,
    *,
    min_score: float,
    seeds: list[SeedRegion] | None = None,
    shortlist_cap: int = SHORTLIST_CAP,
    dev_base: np.ndarray | None = None,
) -> LedgerRow:
    """Query one dev chunk on one channel; return a scored or rejected row.

    ``dev_base`` (the (256,) base heights from a T003a chunkdump) switches the
    mcvt degeneracy check to the dump rule: all-zero MCVT *and* zero base.
    """
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    base = LedgerRow(
        tile_x=tile_x,
        tile_y=tile_y,
        chunk_x=chunk % 16,
        chunk_y=chunk // 16,
        channel=channel,
        donor_rev=None,
        donor_map=None,
        donor_tile_x=None,
        donor_tile_y=None,
        donor_chunk_x=None,
        donor_chunk_y=None,
        score=None,
        exact=False,
        rejected_reason=None,
    )
    dev_array = {"mcvt": dev.mcvt, "alpha": dev.alpha, "mcnr": dev.mcnr}[channel]
    if dev_array is None:
        return _rejected(base, f"{ABSENT_SIGNAL_PREFIX}{channel}")
    if channel == "mcvt" and dev_base is not None:
        is_degenerate = mcvt_dump_is_degenerate(dev_array, chunk, dev_base)
    else:
        is_degenerate = DEGENERATE_CHECKS[channel](dev_array, chunk)
    if is_degenerate:
        return _rejected(base, "degenerate")

    dev_sig = SIGNATURE_CHECKS[channel](dev_array, chunk)
    index = {"mcvt": atlas.by_mcvt, "alpha": atlas.by_alpha, "mcnr": atlas.by_mcnr}[channel]
    exact_hits = index.get(dev_sig, [])
    exact = bool(exact_hits)

    # Shortlist: the channel's own exact hits, then cross-channel exact hits
    # (a donor that matches the paint but not the sculpt gets a real score),
    # then the seeds' prior addresses when the prefilter found nothing (R5).
    exact_addresses: set[DonorAddress] = set()
    candidates: set[DonorAddress] = set()
    for pattern_id in exact_hits:
        exact_addresses.update(atlas.instances.get(pattern_id, []))
    candidates.update(exact_addresses)
    for other in CHANNELS:
        if other == channel:
            continue
        other_array = {"mcvt": dev.mcvt, "alpha": dev.alpha, "mcnr": dev.mcnr}[other]
        if other_array is None or DEGENERATE_CHECKS[other](other_array, chunk):
            continue  # a degenerate signature carries no information and never votes
        for pattern_id in index.get(SIGNATURE_CHECKS[other](other_array, chunk), []):
            candidates.update(atlas.instances.get(pattern_id, []))
    if not candidates and seeds is not None:
        candidates.update(seed_addresses(seeds, tile_x, tile_y, chunk))
    if not candidates:
        return _rejected(base, "below_gate")

    ranked = sorted(candidates)[:shortlist_cap]
    scored: list[tuple[float, DonorAddress]] = []
    for address in ranked:
        donor = reader.tile(address.rev, address.map, address.tile_x, address.tile_y)
        if donor is None:
            continue
        if address.chunk not in range(CHUNKS_PER_TILE):
            continue
        value = score_candidate(channel, dev, chunk, donor, address.chunk)
        if value is None:
            continue
        if address in exact_addresses:
            # Identity by construction: the channel's own quantised signature
            # matched, so the raw MAE can only add float noise.
            value = 1.0
        scored.append((value, address))
    if not scored:
        return _rejected(base, "below_gate")
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, best = scored[0]
    if best_score < min_score:
        return _rejected(base, "below_gate")
    return LedgerRow(
        tile_x=tile_x,
        tile_y=tile_y,
        chunk_x=chunk % 16,
        chunk_y=chunk // 16,
        channel=channel,
        donor_rev=best.rev,
        donor_map=best.map,
        donor_tile_x=best.tile_x,
        donor_tile_y=best.tile_y,
        donor_chunk_x=best.chunk % 16,
        donor_chunk_y=best.chunk // 16,
        score=best_score,
        exact=exact,
        rejected_reason=None,
    )


# -- ledger build -------------------------------------------------------------


def build_ledger(
    archive: Path | str,
    dev_signals: Path | str | None,
    out: Path | str,
    *,
    seeds_path: Path | str | None = None,
    min_score: float = 0.5,
    tiles: list[tuple[int, int]] | None = None,
    atlas_dir: Path | str | None = None,
    shortlist_cap: int = SHORTLIST_CAP,
    dev_chunkdump_dir: Path | str | None = None,
    dev_alpha_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build the per-chunk ledger over the development signals (US1).

    Dev source: either the Spec 316 zarr ``dev_signals`` dir or the T003a ADT
    dumps (``dev_chunkdump_dir`` + optional ``dev_alpha_dir``) — never both.
    """
    root = Path(archive)
    use_dumps = dev_chunkdump_dir is not None
    if not use_dumps and dev_signals is None:
        raise ValueError("either dev_signals or dev_chunkdump_dir is required")
    atlas = load_atlas(Path(atlas_dir) if atlas_dir is not None else root / "pastes")
    reader = DonorReader(root)
    seeds = load_seeds(Path(seeds_path) if seeds_path is not None else None)
    if tiles is not None:
        tile_list = sorted(tiles)
    elif use_dumps:
        tile_list = dev_dump_tiles(dev_chunkdump_dir)
    else:
        tile_list = dev_tiles(Path(dev_signals))

    rows: list[LedgerRow] = []
    for tile_x, tile_y in tile_list:
        if use_dumps:
            dev, dev_base = read_dev_tile_dumps(dev_chunkdump_dir, dev_alpha_dir, tile_x, tile_y)
        else:
            dev = read_dev_tile(Path(dev_signals), tile_x, tile_y)
            dev_base = None
        for chunk in range(CHUNKS_PER_TILE):
            for channel in CHANNELS:
                rows.append(
                    query_chunk_channel(
                        atlas,
                        reader,
                        dev,
                        tile_x,
                        tile_y,
                        chunk,
                        channel,
                        min_score=min_score,
                        seeds=seeds,
                        shortlist_cap=shortlist_cap,
                        dev_base=dev_base,
                    )
                )
    validate_ledger_rows(rows)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist([row.__dict__ for row in rows], schema=LEDGER_SCHEMA),
        out_path,
    )

    rejected: dict[str, int] = defaultdict(int)
    scored = 0
    exact_hits = 0
    per_channel: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row.rejected_reason is not None:
            rejected[row.rejected_reason] += 1
            per_channel[row.channel]["rejected"] += 1
        else:
            scored += 1
            exact_hits += int(row.exact)
            per_channel[row.channel]["scored"] += 1
    return {
        "tiles": len(tile_list),
        "rows": len(rows),
        "dev_source": "dumps" if use_dumps else "zarr",
        "scored": scored,
        "exact_hits": exact_hits,
        "rejected": dict(sorted(rejected.items())),
        "per_channel": {channel: dict(sorted(per_channel[channel].items())) for channel in CHANNELS},
        "min_score": min_score,
    }
